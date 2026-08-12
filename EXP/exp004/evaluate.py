"""学習中のネットワークをベンチマーク(ヒューリスティック)と対戦させて評価する。

ヒューリスティックはあくまで物差しで、学習には使わない。
"""

from __future__ import annotations

import numpy as np
import torch

import _bootstrap  # noqa: F401
from features import DEFAULT_HISTORY, HistoryTracker
from net import masked_logits
from tools.othello import Board, GameRecord, MatchResult, make_agent, play_match

#: 評価に使うベンチマーク(弱い順)
BENCHMARKS = ["random", "greedy", "positional", "minimax2"]


class NetAgent:
    """ネットワークを tools.othello のエージェントとして使うためのラッパ。

    temperature=0 なら確率最大の手(決定的)、>0 ならサンプリング。
    """

    def __init__(
        self,
        net: torch.nn.Module,
        *,
        device: torch.device | str = "cpu",
        temperature: float = 0.0,
        name: str = "ppo",
        seed: int | None = None,
        history: int = DEFAULT_HISTORY,
    ) -> None:
        self.net = net
        self.device = device
        self.temperature = temperature
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.history = history
        self.tracker: HistoryTracker | None = None

    def reset(self) -> None:
        """対局開始時に呼ばれる(tools.othello.play_game が呼ぶ)。"""
        self.tracker = None

    def _observe(self, board: Board) -> tuple[np.ndarray, np.ndarray]:
        """自分の手番で見た局面から履歴を組み立てる。

        相手の手番の局面は直接見えないが、直前の自分の局面から1手で
        たどれるので復元できる(HistoryTracker.sync)。
        """
        if self.tracker is None or board.n_discs < self.tracker.board.n_discs:
            self.tracker = HistoryTracker(Board.initial(board.size), history=self.history)
        self.tracker.sync(board)
        return self.tracker.observation()

    @torch.no_grad()
    def select(self, board: Board) -> int:
        self.net.eval()
        obs, mask = self._observe(board)
        obs_t = torch.as_tensor(obs[None], device=self.device)
        mask_t = torch.as_tensor(mask[None], device=self.device)
        logits, _ = self.net(obs_t)
        logits = masked_logits(logits, mask_t)[0]

        if self.temperature <= 0:
            action = int(torch.argmax(logits).item())
        else:
            probs = torch.softmax(logits / self.temperature, dim=-1).cpu().numpy()
            probs = probs / probs.sum()
            action = int(self.rng.choice(len(probs), p=probs))

        self.tracker.push(action)   # 自分の手は分かっているので履歴を進めておく
        return action

    @torch.no_grad()
    def value_of(self, board: Board) -> float:
        """手番側から見た予想勝敗。学習の様子を見るための補助。"""
        self.net.eval()
        obs, _ = HistoryTracker(board, history=self.history).observation()
        _, value = self.net(torch.as_tensor(obs[None], device=self.device))
        return float(value.item())


def evaluate(
    net: torch.nn.Module,
    *,
    games: int = 40,
    size: int = 8,
    device: torch.device | str = "cpu",
    benchmarks: list[str] | None = None,
    temperature: float = 0.0,
    seed: int = 0,
    history: int = DEFAULT_HISTORY,
    keep_records: bool = False,
) -> tuple[dict[str, float], dict[str, list[GameRecord]]]:
    """各ベンチマークとの勝率(引き分けは0.5勝)を返す。"""
    agent = NetAgent(net, device=device, temperature=temperature, seed=seed, history=history)
    win_rates: dict[str, float] = {}
    records: dict[str, list[GameRecord]] = {}
    for i, name in enumerate(benchmarks or BENCHMARKS):
        result: MatchResult = play_match(
            agent,
            make_agent(name, seed=seed + i),
            games=games,
            size=size,
            swap_colors=True,
            keep_records=keep_records,
        )
        win_rates[name] = result.win_rate
        if keep_records:
            records[name] = result.records
    return win_rates, records
