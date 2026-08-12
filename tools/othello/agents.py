"""ベースラインとなるエージェント群。

強化学習エージェントの対戦相手 / 評価基準として使う。
おおよその強さ: random < greedy < positional < minimax(depth>=2)
"""

from __future__ import annotations

import random
from functools import lru_cache

from .board import (
    BLACK,
    DEFAULT_SIZE,
    PASS,
    WHITE,
    Board,
    bits_to_squares,
    parse_square,
    square_name,
)


class BaseAgent:
    """エージェントの基底クラス。select() を実装すればよい。"""

    name = "agent"

    def select(self, board: Board) -> int:  # pragma: no cover - 抽象メソッド
        raise NotImplementedError

    def reset(self) -> None:
        """対局開始時に呼ばれる(状態を持つエージェント用)。"""

    def __repr__(self) -> str:  # pragma: no cover - 表示用
        return f"<{type(self).__name__} {self.name}>"


class RandomAgent(BaseAgent):
    """合法手から一様ランダムに選ぶ。最弱のベースライン。"""

    def __init__(self, seed: int | None = None, name: str = "random") -> None:
        self.rng = random.Random(seed)
        self.name = name

    def select(self, board: Board) -> int:
        return self.rng.choice(board.legal_moves())


class GreedyAgent(BaseAgent):
    """その手で最も多く裏返せる手を選ぶ。オセロでは意外と弱い。"""

    def __init__(self, seed: int | None = None, name: str = "greedy") -> None:
        self.rng = random.Random(seed)
        self.name = name

    def select(self, board: Board) -> int:
        moves = board.legal_moves()
        best = -1
        best_moves: list[int] = []
        for move in moves:
            gain = len(board.flips(move))
            if gain > best:
                best, best_moves = gain, [move]
            elif gain == best:
                best_moves.append(move)
        return self.rng.choice(best_moves)


# --------------------------------------------------------------------------
# 位置評価
# --------------------------------------------------------------------------


@lru_cache(maxsize=None)
def positional_weights(size: int = DEFAULT_SIZE) -> tuple[int, ...]:
    """マスごとの価値。隅が高く、隅の隣(X打ち/C打ち)は大きく負。

    8x8では定番の重みテーブルとほぼ同じ値になる。
    """
    weights = []
    last = size - 1
    for row in range(size):
        for col in range(size):
            # 各辺からの距離(0が端)
            dr = min(row, last - row)
            dc = min(col, last - col)
            near = (dr, dc)
            if near == (0, 0):
                value = 120           # 隅
            elif near == (1, 1):
                value = -40           # X打ち(隅の斜め隣)
            elif 0 in near and 1 in near:
                value = -20           # C打ち(隅の縦横隣)
            elif 0 in near:
                value = 15 if 2 in near else 10   # 辺
            elif 1 in near:
                value = -5            # 辺の1つ内側
            else:
                value = 3             # 中央付近
            weights.append(value)
    return tuple(weights)


def positional_score(board: Board, player: int) -> int:
    """player 視点の位置評価値。"""
    weights = positional_weights(board.size)
    own_bits = board.black if player == BLACK else board.white
    opp_bits = board.white if player == BLACK else board.black
    score = sum(weights[sq] for sq in bits_to_squares(own_bits))
    score -= sum(weights[sq] for sq in bits_to_squares(opp_bits))
    return score


class PositionalAgent(BaseAgent):
    """1手先の位置評価が最も高くなる手を選ぶ(探索なし)。"""

    def __init__(self, seed: int | None = None, name: str = "positional") -> None:
        self.rng = random.Random(seed)
        self.name = name

    def select(self, board: Board) -> int:
        player = board.player
        best = None
        best_moves: list[int] = []
        for move in board.legal_moves():
            value = positional_score(board.play(move), player)
            if best is None or value > best:
                best, best_moves = value, [move]
            elif value == best:
                best_moves.append(move)
        return self.rng.choice(best_moves)


# --------------------------------------------------------------------------
# アルファベータ探索
# --------------------------------------------------------------------------

_WIN_SCORE = 1_000_000


def evaluate(board: Board, player: int) -> float:
    """player 視点の静的評価: 位置 + 着手可能数(終盤は石数)。"""
    if board.is_terminal:
        return _WIN_SCORE * board.result_for(player)

    own, opp = board.own_opp
    own_moves = board.legal_mask.bit_count()
    opp_moves = _opponent_mobility(board)
    mobility = own_moves - opp_moves
    if board.player != player:
        mobility = -mobility

    empties = board.n_squares - board.n_discs
    if empties <= 12:
        # 終盤は石数を重視する
        return positional_score(board, player) * 0.2 + board.disc_diff(player) * 10
    return positional_score(board, player) + mobility * 8


def _opponent_mobility(board: Board) -> int:
    from .board import _legal_mask

    own, opp = board.own_opp
    return _legal_mask(opp, own, board.size).bit_count()


class MinimaxAgent(BaseAgent):
    """アルファベータ探索。depth を上げると強くなるが遅くなる。

    GPUなしのPCでも depth=3〜4 なら1手あたり数十ms程度で動く。
    """

    def __init__(
        self,
        depth: int = 3,
        seed: int | None = None,
        name: str | None = None,
    ) -> None:
        self.depth = depth
        self.rng = random.Random(seed)
        self.name = name or f"minimax{depth}"

    def select(self, board: Board) -> int:
        player = board.player
        best_value = -float("inf")
        best_moves: list[int] = []
        alpha = -float("inf")
        for move in self._ordered_moves(board):
            value = self._search(
                board.play(move), self.depth - 1, alpha, float("inf"), player
            )
            if value > best_value:
                best_value, best_moves = value, [move]
                alpha = max(alpha, value)
            elif value == best_value:
                best_moves.append(move)
        return self.rng.choice(best_moves)

    def _ordered_moves(self, board: Board) -> list[int]:
        """枝刈りが効きやすいよう、位置評価の高い手から並べる。"""
        weights = positional_weights(board.size)
        return sorted(board.legal_moves(), key=lambda sq: -weights[sq])

    def _search(
        self, board: Board, depth: int, alpha: float, beta: float, player: int
    ) -> float:
        if board.is_terminal:
            return _WIN_SCORE * board.result_for(player)
        if depth <= 0:
            return evaluate(board, player)

        if not board.has_moves:  # パス。手番だけ変えて探索を続ける
            return self._search(board.play(PASS), depth, alpha, beta, player)

        maximizing = board.player == player
        if maximizing:
            value = -float("inf")
            for move in self._ordered_moves(board):
                value = max(
                    value, self._search(board.play(move), depth - 1, alpha, beta, player)
                )
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value

        value = float("inf")
        for move in self._ordered_moves(board):
            value = min(
                value, self._search(board.play(move), depth - 1, alpha, beta, player)
            )
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value


class AlphaBetaAgent(BaseAgent):
    """高速アルファベータ探索のエージェント（ベンチマーク用）。

    ビットボードを直接扱い、置換表・反復深化・着手の並べ替え・終盤完全読みを
    入れてある。`MinimaxAgent` より深く読めるので、強い相手の物差しに使う。

        depth            中盤の読みの深さ
        endgame_empties  空きマスがこの数以下になったら最後まで完全読みする
    """

    def __init__(
        self,
        depth: int = 6,
        endgame_empties: int = 10,
        seed: int | None = None,
        name: str | None = None,
        reuse_table: bool = True,
    ) -> None:
        self.depth = depth
        self.endgame_empties = endgame_empties
        self.rng = random.Random(seed)
        self.name = name or f"ab{depth}"
        self.reuse_table = reuse_table
        self._tt: dict = {}
        self.last_stats = None

    def reset(self) -> None:
        self._tt.clear()

    def select(self, board: Board) -> int:
        from .search import search

        own, opp = board.own_opp
        tt = self._tt if self.reuse_table else {}
        if len(tt) > 400_000:      # 置換表が肥大化したら捨てる
            tt.clear()
        move, _, stats = search(
            own,
            opp,
            depth=self.depth,
            size=board.size,
            endgame_empties=self.endgame_empties,
            tt=tt,
        )
        self.last_stats = stats
        if move == PASS:           # 呼ばれる時点で合法手はあるはずだが保険
            return self.rng.choice(board.legal_moves())
        return move


class HumanAgent(BaseAgent):
    """標準入力から着手を受け取る(ターミナルで自分が対局する用)。"""

    name = "human"

    def select(self, board: Board) -> int:
        legal = board.legal_moves()
        hint = " ".join(square_name(sq, board.size) for sq in legal)
        while True:
            try:
                text = input(f"着手を入力 [{hint}] > ")
            except (EOFError, KeyboardInterrupt):
                print()
                raise SystemExit(0)
            try:
                move = parse_square(text, board.size)
            except ValueError as exc:
                print(f"  {exc}")
                continue
            if move not in legal:
                print("  そこには打てません")
                continue
            return move


class RandomOpeningAgent(BaseAgent):
    """序盤 k 手だけランダムに打ってから、中身のエージェントに任せるラッパ。

    **決定的なエージェントどうしを対戦させるときは必須**。両者が決定的だと、
    何局やっても先手番・後手番の2局しか違う棋譜が生まれず、勝率が 0% / 50% /
    100% に張り付いて意味のない数字になる。序盤をランダム化すると局面が
    ばらけるので、はじめて勝率として読める。

        play_match(RandomOpeningAgent(a, seed=1), RandomOpeningAgent(b, seed=2), games=200)
    """

    def __init__(
        self,
        agent,
        plies: int = 6,
        seed: int | None = None,
        name: str | None = None,
    ) -> None:
        self.agent = agent
        self.plies = plies
        self.rng = random.Random(seed)
        self.name = name or getattr(agent, "name", "agent")

    def reset(self) -> None:
        if hasattr(self.agent, "reset"):
            self.agent.reset()

    def select(self, board: Board) -> int:
        if board.move_number >= self.plies:
            return self.agent.select(board)
        return self.rng.choice(board.legal_moves())


class FunctionAgent(BaseAgent):
    """関数を包んでエージェントにする。学習中のポリシーを差し込むのに使う。

        agent = FunctionAgent(lambda b: my_policy(b), name="ppo-step1000")
    """

    def __init__(self, fn, name: str = "fn") -> None:
        self.fn = fn
        self.name = name

    def select(self, board: Board) -> int:
        return self.fn(board)


#: CLI から名前で作るためのレジストリ
AGENT_FACTORIES = {
    "random": lambda seed=None, **kw: RandomAgent(seed=seed),
    "greedy": lambda seed=None, **kw: GreedyAgent(seed=seed),
    "positional": lambda seed=None, **kw: PositionalAgent(seed=seed),
    "minimax1": lambda seed=None, **kw: MinimaxAgent(depth=1, seed=seed),
    "minimax2": lambda seed=None, **kw: MinimaxAgent(depth=2, seed=seed),
    "minimax3": lambda seed=None, **kw: MinimaxAgent(depth=3, seed=seed),
    "minimax4": lambda seed=None, **kw: MinimaxAgent(depth=4, seed=seed),
    # 高速アルファベータ（強いベンチマーク）
    "ab4": lambda seed=None, **kw: AlphaBetaAgent(depth=4, seed=seed),
    "ab6": lambda seed=None, **kw: AlphaBetaAgent(depth=6, seed=seed),
    "ab8": lambda seed=None, **kw: AlphaBetaAgent(depth=8, seed=seed),
    "ab10": lambda seed=None, **kw: AlphaBetaAgent(depth=10, seed=seed),
    "human": lambda seed=None, **kw: HumanAgent(),
}


def make_agent(spec: str, seed: int | None = None) -> BaseAgent:
    """"random" のような名前からエージェントを作る。"""
    key = spec.strip().lower()
    if key not in AGENT_FACTORIES:
        available = ", ".join(sorted(AGENT_FACTORIES))
        raise ValueError(f"未知のエージェント: {spec!r} (利用可能: {available})")
    return AGENT_FACTORIES[key](seed=seed)
