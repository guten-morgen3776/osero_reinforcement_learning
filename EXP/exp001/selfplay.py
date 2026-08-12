"""自己対戦でPPO用の経験を集める。

同じネットワークが黒番も白番も指す。盤面は常に手番側視点なので、
1手ぶんのデータは「その手番のプレイヤーから見た経験」としてそのまま使える。

複数対局を同時に進めて、ネットワークの前向き計算をまとめて1回にしている
(CPUでは1局ずつ回すより数倍速い)。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

import _bootstrap  # noqa: F401  (tools を import できるようにする)
from net import masked_distribution
from tools.othello import BLACK, DRAW, PASS, Board, GameRecord


def encode(board: Board) -> tuple[np.ndarray, np.ndarray]:
    """局面を (観測(3,N,N)float32, 合法手マスク(N*N,)bool) に変換する。"""
    obs = board.to_planes()
    mask = np.zeros(board.n_squares, dtype=bool)
    legal = board.legal_mask
    while legal:
        low = legal & -legal
        mask[low.bit_length() - 1] = True
        legal ^= low
    return obs, mask


def outcome_for(player: int, winner: int) -> float:
    """player 視点の勝敗報酬 (+1 / 0 / -1)。"""
    if winner == DRAW:
        return 0.0
    return 1.0 if winner == player else -1.0


@dataclass
class Episode:
    """1対局ぶんの経験。パスは着手ではないのでステップに含めない。"""

    obs: np.ndarray          # (T, 3, N, N) float32
    actions: np.ndarray      # (T,) int64
    masks: np.ndarray        # (T, N*N) bool
    logps: np.ndarray        # (T,) float32
    values: np.ndarray       # (T,) float32
    players: np.ndarray      # (T,) int8   その手を打ったプレイヤー
    winner: int
    moves: list[int] = field(default_factory=list)   # 棋譜(パス込み)
    black_discs: int = 0
    white_discs: int = 0

    def __len__(self) -> int:
        return len(self.actions)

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


class _Runner:
    """進行中の1対局。"""

    def __init__(self, board: Board) -> None:
        self.board = board
        self.obs: list[np.ndarray] = []
        self.actions: list[int] = []
        self.masks: list[np.ndarray] = []
        self.logps: list[float] = []
        self.values: list[float] = []
        self.players: list[int] = []
        self.moves: list[int] = []

    def record(self, obs, mask, action, logp, value) -> None:
        self.obs.append(obs)
        self.masks.append(mask)
        self.actions.append(action)
        self.logps.append(logp)
        self.values.append(value)
        self.players.append(self.board.player)
        self.moves.append(action)

    def finish(self) -> Episode:
        black_discs, white_discs = self.board.counts
        return Episode(
            obs=np.asarray(self.obs, dtype=np.float32),
            actions=np.asarray(self.actions, dtype=np.int64),
            masks=np.asarray(self.masks, dtype=bool),
            logps=np.asarray(self.logps, dtype=np.float32),
            values=np.asarray(self.values, dtype=np.float32),
            players=np.asarray(self.players, dtype=np.int8),
            winner=self.board.winner(),
            moves=list(self.moves),
            black_discs=black_discs,
            white_discs=white_discs,
        )


@torch.no_grad()
def run_selfplay(
    net: torch.nn.Module,
    n_games: int,
    *,
    size: int = 8,
    device: torch.device | str = "cpu",
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> list[Episode]:
    """n_games 局を自己対戦させて経験を返す。"""
    net.eval()
    runners = [_Runner(Board.initial(size)) for _ in range(n_games)]
    pending = runners

    while pending:
        # 打てない側は自動でパス(棋譜には残す)。終局した対局は抜ける。
        active: list[_Runner] = []
        for runner in pending:
            if not runner.board.has_moves and not runner.board.is_terminal:
                runner.board = runner.board.play(PASS)
                runner.moves.append(PASS)
            if not runner.board.is_terminal:
                active.append(runner)
        pending = active
        if not pending:
            break

        encoded = [encode(runner.board) for runner in pending]
        obs = torch.as_tensor(np.stack([e[0] for e in encoded]), device=device)
        masks = torch.as_tensor(np.stack([e[1] for e in encoded]), device=device)

        logits, values = net(obs)
        if temperature != 1.0:
            logits = logits / max(temperature, 1e-6)
        dist = masked_distribution(logits, masks)
        actions = dist.sample() if generator is None else _sample(dist, generator)
        logps = dist.log_prob(actions)

        actions_np = actions.cpu().numpy()
        logps_np = logps.cpu().numpy()
        values_np = values.cpu().numpy()

        for i, runner in enumerate(pending):
            runner.record(
                encoded[i][0], encoded[i][1], int(actions_np[i]), float(logps_np[i]), float(values_np[i])
            )
            runner.board = runner.board.play(int(actions_np[i]))

    return [runner.finish() for runner in runners]


def _sample(dist: torch.distributions.Categorical, generator: torch.Generator) -> torch.Tensor:
    """再現性のために generator を使ってサンプリングする。"""
    probs = dist.probs
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def selfplay_stats(episodes: list[Episode]) -> dict[str, float]:
    lengths = [len(e) for e in episodes]
    winners = [e.winner for e in episodes]
    return {
        "games": len(episodes),
        "steps": int(sum(lengths)),
        "mean_length": float(np.mean(lengths)) if lengths else 0.0,
        "black_win_rate": float(np.mean([w == BLACK for w in winners])) if winners else 0.0,
        "draw_rate": float(np.mean([w == DRAW for w in winners])) if winners else 0.0,
        "mean_disc_diff": float(np.mean([abs(e.black_discs - e.white_discs) for e in episodes]))
        if episodes
        else 0.0,
    }
