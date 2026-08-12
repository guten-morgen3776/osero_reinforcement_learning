"""MCTS で手を選びながら自己対戦し、学習データを作る。

記録するのは局面ごとに3つ組:

    (観測 s, 探索後の訪問回数分布 π, 最終結果 z)

PPO と違い、両プレイヤーぶんをそのまま貯めればよい（アドバンテージも
重要度比も出てこない）。z はその局面の手番プレイヤーから見た勝敗。

温度: 序盤 `temperature_moves` 手までは τ=1 でサンプリング（棋譜の多様性）、
以降は τ→0 で最良手を選ぶ。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

import _bootstrap  # noqa: F401
from features import encode, outcome_for
from mcts import Node, advance, run_batched_mcts
from tools.othello import BLACK, DRAW, PASS, Board, GameRecord


@dataclass
class Sample:
    """1局面ぶんの学習データ。"""

    obs: np.ndarray      # (3, N, N) float32
    policy: np.ndarray   # (N*N,) float32  訪問回数分布
    mask: np.ndarray     # (N*N,) bool
    player: int
    value: float = 0.0   # 対局終了後に埋める（その手番から見た勝敗）


@dataclass
class Episode:
    samples: list[Sample] = field(default_factory=list)
    moves: list[int] = field(default_factory=list)
    winner: int = DRAW
    black_discs: int = 0
    white_discs: int = 0
    root_values: list[float] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.samples)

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
    def __init__(self, board: Board) -> None:
        self.root = Node(board=board)
        self.episode = Episode()

    @property
    def board(self) -> Board:
        return self.root.board

    @property
    def done(self) -> bool:
        return self.board.is_terminal


def run_selfplay(
    net: torch.nn.Module,
    n_games: int,
    *,
    size: int = 8,
    simulations: int = 32,
    c_puct: float = 1.5,
    temperature_moves: int = 15,
    device: torch.device | str = "cpu",
    rng: np.random.Generator | None = None,
    add_noise: bool = True,
    reuse_tree: bool = True,
) -> tuple[list[Episode], int]:
    """n_games 局を自己対戦させて (エピソード, ネット呼び出し回数) を返す。

    全対局を同時に進め、各手のMCTSも同期して回すので、ネットワークの呼び出しは
    まとめて1回になる（CPUでは呼び出し回数が律速）。
    """
    rng = rng or np.random.default_rng()
    runners = [_Runner(Board.initial(size)) for _ in range(n_games)]
    calls = 0
    move_number = 0

    while True:
        active = [r for r in runners if not r.done]
        if not active:
            break

        calls += run_batched_mcts(
            net,
            [r.root for r in active],
            simulations=simulations,
            c_puct=c_puct,
            device=device,
            rng=rng,
            add_noise=add_noise,
        )

        temperature = 1.0 if move_number < temperature_moves else 0.0
        for runner in active:
            root = runner.root
            obs, mask = encode(root.board)
            policy = root.full_policy(temperature=1.0)   # 学習ターゲットは常に τ=1
            runner.episode.samples.append(
                Sample(obs=obs, policy=policy, mask=mask, player=root.board.player)
            )
            runner.episode.root_values.append(root.root_value())

            # 実際に指す手は温度に従って選ぶ
            probs = root.policy(temperature=temperature)
            index = int(rng.choice(len(probs), p=probs))
            move = root.legal[index]
            runner.episode.moves.append(move)

            # 次の局面へ。探索で作った部分木をそのまま使い回す
            child = root.children[index]
            if child is None or not reuse_tree:
                board, plies = advance(root.board, move)
                child = Node(board=board)
            else:
                plies = root.plies[index]
            if plies == 2:
                runner.episode.moves.append(PASS)   # 相手が打てずパスになった
            runner.root = child

        move_number += 1

    # 勝敗を各サンプルに配る
    episodes = []
    for runner in runners:
        board = runner.board
        episode = runner.episode
        episode.winner = board.winner()
        episode.black_discs, episode.white_discs = board.counts
        for sample in episode.samples:
            sample.value = outcome_for(sample.player, episode.winner)
        episodes.append(episode)
    return episodes, calls


def selfplay_stats(episodes: list[Episode]) -> dict[str, float]:
    lengths = [len(e.moves) for e in episodes]
    winners = [e.winner for e in episodes]
    policies = np.concatenate([[s.policy for s in e.samples] for e in episodes]) if episodes else None

    stats = {
        "games": len(episodes),
        "steps": int(sum(len(e) for e in episodes)),
        "mean_length": float(np.mean(lengths)) if lengths else 0.0,
        "black_win_rate": float(np.mean([w == BLACK for w in winners])) if winners else 0.0,
        "draw_rate": float(np.mean([w == DRAW for w in winners])) if winners else 0.0,
    }
    if policies is not None and len(policies):
        # 探索が出した分布のエントロピー（尖りすぎ＝探索が効いていない兆候）
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -np.sum(np.where(policies > 0, policies * np.log(policies), 0.0), axis=1)
        stats["search_entropy"] = float(ent.mean())
    root_values = [v for e in episodes for v in e.root_values]
    if root_values:
        stats["mean_root_value"] = float(np.mean(root_values))
    return stats
