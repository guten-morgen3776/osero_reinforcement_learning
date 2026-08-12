"""自己対戦 + 過去スナップショットとの対戦で経験を集める。

exp001 との違いはここだけ。1イテレーションの対局を2種類に分ける:

    (a) 自己対戦        いまの方策どうし。両プレイヤーぶんを学習データにする
    (b) プール対戦      いまの方策 vs 過去のスナップショット

(b) で重要なのは、**学習側が打った手だけを学習データに入れる**こと。PPOは
オンポリシー(いまの方策が選んだ行動しか使えない)なので、相手の手は「環境の
一部」として扱う。相手が固定されているぶん、学習側から見ると相手の応手は
環境の遷移そのものになり、この扱いで理屈が合う。

副次的な効果として、記録されたステップは学習側の手だけになるため、GAEの符号は
反転しない(episode_advantages が players を見て自動的にそう扱う)。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch

import _bootstrap  # noqa: F401
from features import DEFAULT_HISTORY, HistoryTracker
from net import masked_distribution
from tools.othello import BLACK, DRAW, PASS, WHITE, Board, GameRecord


from features import encode  # noqa: F401  (互換のため再エクスポート)


def outcome_for(player: int, winner: int) -> float:
    """player 視点の勝敗報酬 (+1 / 0 / -1)。"""
    if winner == DRAW:
        return 0.0
    return 1.0 if winner == player else -1.0


@dataclass
class Episode:
    """1対局のうち、学習側が打った手ぶんの経験。"""

    obs: np.ndarray          # (T, K, 4, N, N) float32  K=履歴の長さ
    actions: np.ndarray      # (T,) int64
    masks: np.ndarray        # (T, N*N) bool
    logps: np.ndarray        # (T,) float32
    values: np.ndarray       # (T,) float32
    players: np.ndarray      # (T,) int8   その手を打ったプレイヤー
    winner: int
    moves: list[int] = field(default_factory=list)   # 棋譜(相手の手・パス込み)
    black_discs: int = 0
    white_discs: int = 0
    opponent: str = "self"   # "self" または スナップショット名
    learner_color: int = 0   # プール対戦での学習側の色 (自己対戦は0)

    def __len__(self) -> int:
        return len(self.actions)

    @property
    def learner_result(self) -> float:
        """学習側から見た勝敗 (+1/0/-1)。自己対戦では常に0(どちらも自分)。"""
        if self.opponent == "self":
            return 0.0
        return outcome_for(self.learner_color, self.winner)

    def to_record(self, size: int, black_name: str, white_name: str) -> GameRecord:
        return GameRecord(
            moves=list(self.moves),
            size=size,
            black_name=black_name,
            white_name=white_name,
            black_discs=self.black_discs,
            white_discs=self.white_discs,
            result=self.winner,
        )


@dataclass
class Snapshot:
    """過去の方策(重みを固定して対戦相手にする)。"""

    net: torch.nn.Module
    name: str
    iteration: int


class SnapshotPool:
    """過去スナップショットのプール(FIFO)。"""

    def __init__(self, capacity: int = 5) -> None:
        self.capacity = capacity
        self.snapshots: list[Snapshot] = []

    def add(self, net: torch.nn.Module, iteration: int, *, factory) -> Snapshot:
        """いまの重みをコピーして追加する。factory は新しいネットを作る関数。"""
        clone = factory()
        clone.load_state_dict({k: v.detach().clone() for k, v in net.state_dict().items()})
        clone.eval()
        for param in clone.parameters():
            param.requires_grad_(False)
        snapshot = Snapshot(net=clone, name=f"iter{iteration:04d}", iteration=iteration)
        self.snapshots.append(snapshot)
        if len(self.snapshots) > self.capacity:
            self.snapshots.pop(0)
        return snapshot

    def sample(self, rng: random.Random) -> Snapshot | None:
        return rng.choice(self.snapshots) if self.snapshots else None

    def __len__(self) -> int:
        return len(self.snapshots)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<SnapshotPool {[s.name for s in self.snapshots]}>"


class _Runner:
    """進行中の1対局。opponent=None なら自己対戦。"""

    def __init__(
        self,
        board: Board,
        opponent: Snapshot | None,
        learner_color: int,
        history: int = DEFAULT_HISTORY,
    ) -> None:
        self.tracker = HistoryTracker(board, history=history)
        self.opponent = opponent
        self.learner_color = learner_color
        self.obs: list[np.ndarray] = []
        self.actions: list[int] = []
        self.masks: list[np.ndarray] = []
        self.logps: list[float] = []
        self.values: list[float] = []
        self.players: list[int] = []
        self.moves: list[int] = []

    @property
    def board(self) -> Board:
        return self.tracker.board

    def play(self, move: int) -> None:
        self.tracker.push(move)
        self.moves.append(move)

    @property
    def learner_to_move(self) -> bool:
        return self.opponent is None or self.board.player == self.learner_color

    def record(self, obs, mask, action, logp, value) -> None:
        self.obs.append(obs)
        self.masks.append(mask)
        self.actions.append(action)
        self.logps.append(logp)
        self.values.append(value)
        self.players.append(self.board.player)

    def finish(self) -> Episode:
        black_discs, white_discs = self.board.counts
        return Episode(
            obs=np.asarray(self.obs, dtype=np.float32)
            if self.obs
            else np.zeros((0, 1, 4, self.board.size, self.board.size), dtype=np.float32),
            actions=np.asarray(self.actions, dtype=np.int64),
            masks=np.asarray(self.masks, dtype=bool),
            logps=np.asarray(self.logps, dtype=np.float32),
            values=np.asarray(self.values, dtype=np.float32),
            players=np.asarray(self.players, dtype=np.int8),
            winner=self.board.winner(),
            moves=list(self.moves),
            black_discs=black_discs,
            white_discs=white_discs,
            opponent="self" if self.opponent is None else self.opponent.name,
            learner_color=0 if self.opponent is None else self.learner_color,
        )


@torch.no_grad()
def run_selfplay(
    net: torch.nn.Module,
    n_games: int,
    *,
    pool: SnapshotPool | None = None,
    pool_ratio: float = 0.0,
    size: int = 8,
    device: torch.device | str = "cpu",
    temperature: float = 1.0,
    opponent_temperature: float = 1.0,
    history: int = DEFAULT_HISTORY,
    generator: torch.Generator | None = None,
    rng: random.Random | None = None,
) -> list[Episode]:
    """n_games 局を進めて経験を返す。

    pool_ratio の割合の対局を、プールから引いたスナップショットと戦わせる
    (プールが空なら全部自己対戦)。学習側の色は1局ごとに入れ替える。
    """
    net.eval()
    rng = rng or random.Random()

    runners: list[_Runner] = []
    pool_games = 0
    for i in range(n_games):
        opponent = pool.sample(rng) if (pool is not None and rng.random() < pool_ratio) else None
        if opponent is not None:
            pool_games += 1
        runners.append(
            _Runner(
                Board.initial(size),
                opponent,
                BLACK if pool_games % 2 == 1 else WHITE,
                history=history,
            )
        )

    pending = runners
    while pending:
        # 打てない側は自動でパス(棋譜には残す)。終局した対局は抜ける。
        active: list[_Runner] = []
        for runner in pending:
            if not runner.board.has_moves and not runner.board.is_terminal:
                runner.play(PASS)
            if not runner.board.is_terminal:
                active.append(runner)
        pending = active
        if not pending:
            break

        # 手番を持っているのが「学習側」か「どのスナップショットか」で束ねて、
        # ネットごとに1回だけ前向き計算する。
        groups: dict[str, tuple[torch.nn.Module, float, bool, list[_Runner]]] = {}
        for runner in pending:
            if runner.learner_to_move:
                groups.setdefault("__learner__", (net, temperature, True, []))[3].append(runner)
            else:
                key = runner.opponent.name
                groups.setdefault(
                    key, (runner.opponent.net, opponent_temperature, False, [])
                )[3].append(runner)

        for model, temp, is_learner, members in groups.values():
            encoded = [runner.tracker.observation() for runner in members]
            obs = torch.as_tensor(np.stack([e[0] for e in encoded]), device=device)
            masks = torch.as_tensor(np.stack([e[1] for e in encoded]), device=device)

            logits, values = model(obs)
            if temp != 1.0:
                logits = logits / max(temp, 1e-6)
            dist = masked_distribution(logits, masks)
            actions = _sample(dist, generator)
            logps = dist.log_prob(actions)

            actions_np = actions.cpu().numpy()
            logps_np = logps.cpu().numpy()
            values_np = values.cpu().numpy()

            for i, runner in enumerate(members):
                action = int(actions_np[i])
                if is_learner:   # 学習データに入れるのは学習側の手だけ
                    runner.record(
                        encoded[i][0], encoded[i][1], action, float(logps_np[i]), float(values_np[i])
                    )
                runner.play(action)

    return [runner.finish() for runner in runners]


def _sample(dist: torch.distributions.Categorical, generator: torch.Generator | None) -> torch.Tensor:
    if generator is None:
        return dist.sample()
    return torch.multinomial(dist.probs, 1, generator=generator).squeeze(-1)


def selfplay_stats(episodes: list[Episode]) -> dict[str, float]:
    self_games = [e for e in episodes if e.opponent == "self"]
    pool_games = [e for e in episodes if e.opponent != "self"]
    stats = {
        "games": len(episodes),
        "steps": int(sum(len(e) for e in episodes)),
        "mean_length": float(np.mean([len(e.moves) for e in episodes])) if episodes else 0.0,
        "pool_games": len(pool_games),
        "black_win_rate": float(np.mean([e.winner == BLACK for e in self_games]))
        if self_games
        else float("nan"),
        "draw_rate": float(np.mean([e.winner == DRAW for e in episodes])) if episodes else 0.0,
    }
    if pool_games:
        results = np.array([e.learner_result for e in pool_games])
        # 引き分けを0.5勝として数えた、プール相手の勝率
        stats["vs_pool"] = float(np.mean((results + 1) / 2))
    return stats
