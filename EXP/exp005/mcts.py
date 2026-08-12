"""AlphaZero 式の MCTS（PUCT、ランダムプレイアウトなし）。

1シミュレーション = ネットワーク呼び出し1回。木を降りて未展開の葉に着いたら、
そこでネットを1回呼んで事前確率 P と価値 v を得て、v を経路に沿って戻す。

    選択:  argmax_a  Q(s,a) + c_puct * P(s,a) * sqrt(ΣN(s)) / (1 + N(s,a))
    評価:  p, v = net(葉の局面)          ← プレイアウトの代わり
    伝播:  N += 1, W += v, Q = W/N       ← 相手番をまたぐたびに v の符号を反転

■ 二人零和での符号
1手指すごとに手番が変わるので、経路を戻るときに1手ぶんごとに符号を反転する。
パスも1手（手番が変わる）と数える。着手の直後に相手が打てずパスになる場合は
2手ぶん進むので符号は元に戻る。この手数を辺ごとに持たせている。

■ 終局
終端ノードはネットを呼ばず、厳密な勝敗（+1/0/-1）を返す。探索が終盤で
「必勝・必敗」を厳密に見つけられるのは、ここでルール由来の事実が入るため。

■ バッチ化
複数の対局を同時に進め、各対局が1シミュレーションぶん降りたところで葉を集め、
ネットの呼び出しを1回にまとめる（CPUでは呼び出し回数が律速のため）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

import _bootstrap  # noqa: F401
from features import encode, outcome_for
from net import masked_logits
from tools.othello import PASS, Board

#: PUCT の探索係数
DEFAULT_C_PUCT = 1.5
#: ルートに混ぜるディリクレノイズ
DEFAULT_DIRICHLET_ALPHA = 0.5
DEFAULT_DIRICHLET_EPS = 0.25


def advance(board: Board, move: int) -> tuple[Board, int]:
    """着手し、次に打てない側がいれば自動でパスまで進める。

    戻り値は (局面, 進んだ手数)。手数は符号の反転回数に使う。
    """
    nxt = board.play(move)
    plies = 1
    if not nxt.has_moves and not nxt.is_terminal:
        nxt = nxt.play(PASS)
        plies += 1
    return nxt, plies


@dataclass
class Node:
    """探索木のノード。合法手ごとに配列で統計を持つ。"""

    board: Board
    legal: list[int] = field(default_factory=list)
    prior: np.ndarray | None = None          # (n_legal,)
    visits: np.ndarray | None = None         # (n_legal,) N
    values: np.ndarray | None = None         # (n_legal,) W
    children: list["Node | None"] = field(default_factory=list)
    plies: list[int] = field(default_factory=list)   # 辺ごとの手数(1 or 2)
    expanded: bool = False
    total_visits: int = 0

    @property
    def terminal(self) -> bool:
        return self.board.is_terminal

    def expand(self, priors: np.ndarray) -> None:
        """合法手を張り、事前確率を入れる。"""
        self.legal = self.board.legal_moves()
        n = len(self.legal)
        self.prior = priors
        self.visits = np.zeros(n, dtype=np.float32)
        self.values = np.zeros(n, dtype=np.float32)
        self.children = [None] * n
        self.plies = [0] * n
        self.expanded = True

    def q_values(self) -> np.ndarray:
        """未訪問は0（＝互角）として扱う。"""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.visits > 0, self.values / np.maximum(self.visits, 1), 0.0)

    def select_child(self, c_puct: float) -> int:
        """PUCT で子を選ぶ。戻り値は legal 内のインデックス。"""
        u = c_puct * self.prior * np.sqrt(max(self.total_visits, 1)) / (1.0 + self.visits)
        return int(np.argmax(self.q_values() + u))

    def policy(self, temperature: float = 1.0) -> np.ndarray:
        """訪問回数から着手分布を作る（legal の並び）。"""
        if self.visits is None or self.visits.sum() == 0:
            return np.ones(len(self.legal), dtype=np.float32) / max(len(self.legal), 1)
        if temperature <= 1e-6:
            out = np.zeros_like(self.visits)
            out[int(np.argmax(self.visits))] = 1.0
            return out
        scaled = self.visits ** (1.0 / temperature)
        return (scaled / scaled.sum()).astype(np.float32)

    def full_policy(self, temperature: float = 1.0) -> np.ndarray:
        """(N*N,) に展開した着手分布（学習ターゲット用）。"""
        out = np.zeros(self.board.n_squares, dtype=np.float32)
        out[self.legal] = self.policy(temperature)
        return out

    def root_value(self) -> float:
        """ルートの評価（訪問回数で重み付けした Q）。"""
        if self.visits is None or self.visits.sum() == 0:
            return 0.0
        return float((self.q_values() * self.visits).sum() / self.visits.sum())


def add_dirichlet_noise(
    node: Node,
    rng: np.random.Generator,
    alpha: float = DEFAULT_DIRICHLET_ALPHA,
    eps: float = DEFAULT_DIRICHLET_EPS,
) -> None:
    """ルートの事前確率にノイズを混ぜる（探索の多様性を保つための必須部品）。"""
    if not node.expanded or len(node.legal) == 0:
        return
    noise = rng.dirichlet([alpha] * len(node.legal)).astype(np.float32)
    node.prior = (1 - eps) * node.prior + eps * noise


@torch.no_grad()
def evaluate_boards(
    net: torch.nn.Module, boards: list[Board], device: torch.device | str = "cpu"
) -> tuple[list[np.ndarray], np.ndarray]:
    """局面のリストをまとめて評価し、(合法手ごとの事前確率, 価値) を返す。"""
    net.eval()
    encoded = [encode(b) for b in boards]
    obs = torch.as_tensor(np.stack([e[0] for e in encoded]), device=device)
    masks = torch.as_tensor(np.stack([e[1] for e in encoded]), device=device)
    logits, values = net(obs)
    probs = torch.softmax(masked_logits(logits, masks), dim=-1).cpu().numpy()
    priors = [probs[i][boards[i].legal_moves()] for i in range(len(boards))]
    # 数値誤差で合計が0にならないよう正規化
    priors = [p / p.sum() if p.sum() > 0 else np.ones_like(p) / len(p) for p in priors]
    return priors, values.cpu().numpy()


def _descend(root: Node, c_puct: float) -> tuple[Node, list[tuple[Node, int]]]:
    """未展開の葉（または終端）まで降りる。経路を返す。"""
    node = root
    path: list[tuple[Node, int]] = []
    while node.expanded and not node.terminal:
        index = node.select_child(c_puct)
        path.append((node, index))
        child = node.children[index]
        if child is None:
            board, plies = advance(node.board, node.legal[index])
            child = Node(board=board)
            node.children[index] = child
            node.plies[index] = plies
            return child, path
        node = child
    return node, path


def _backup(path: list[tuple[Node, int]], value: float) -> None:
    """葉の価値を経路に沿って戻す。手数ぶんだけ符号を反転する。"""
    for node, index in reversed(path):
        value = value if node.plies[index] % 2 == 0 else -value
        node.visits[index] += 1
        node.values[index] += value
        node.total_visits += 1


def run_batched_mcts(
    net: torch.nn.Module,
    roots: list[Node],
    *,
    simulations: int = 32,
    c_puct: float = DEFAULT_C_PUCT,
    device: torch.device | str = "cpu",
    rng: np.random.Generator | None = None,
    add_noise: bool = True,
    dirichlet_alpha: float = DEFAULT_DIRICHLET_ALPHA,
    dirichlet_eps: float = DEFAULT_DIRICHLET_EPS,
) -> int:
    """複数のルートを同時に探索する。戻り値はネットワーク呼び出し回数。

    各ルートが1シミュレーションずつ進み、集まった葉をまとめて評価する。
    """
    rng = rng or np.random.default_rng()
    calls = 0

    # ルートの展開（未展開のものだけまとめて評価）
    pending = [r for r in roots if not r.expanded and not r.terminal]
    if pending:
        priors, _ = evaluate_boards(net, [r.board for r in pending], device)
        calls += 1
        for node, prior in zip(pending, priors):
            node.expand(prior)
            if add_noise:
                add_dirichlet_noise(node, rng, dirichlet_alpha, dirichlet_eps)

    for _ in range(simulations):
        leaves: list[Node] = []
        paths: list[list[tuple[Node, int]]] = []
        for root in roots:
            if root.terminal:
                continue
            leaf, path = _descend(root, c_puct)
            if leaf.terminal:
                # 終端は厳密な勝敗。ネットは呼ばない
                _backup(path, outcome_for(leaf.board.player, leaf.board.winner()))
                continue
            leaves.append(leaf)
            paths.append(path)

        if not leaves:
            # 木を掘り尽くして全部が終端に着いた場合。ここで打ち切ると訪問回数が
            # 偏る前に止まってしまい、最善手を取り違える。終端のバックアップだけで
            # シミュレーションを続ける。
            if all(root.terminal for root in roots):
                break
            continue
        priors, values = evaluate_boards(net, [leaf.board for leaf in leaves], device)
        calls += 1
        for leaf, path, prior, value in zip(leaves, paths, priors, values):
            leaf.expand(prior)
            _backup(path, float(value))

    return calls


def search(
    net: torch.nn.Module,
    board: Board,
    *,
    simulations: int = 32,
    **kwargs,
) -> Node:
    """1局面だけ探索する（評価や単発利用向け）。"""
    root = Node(board=board)
    run_batched_mcts(net, [root], simulations=simulations, **kwargs)
    return root
