"""学習中のネットワークをベンチマーク(ヒューリスティック)と対戦させて評価する。

ヒューリスティックはあくまで物差しで、学習には使わない。
"""

from __future__ import annotations

import numpy as np
import torch

import _bootstrap  # noqa: F401
from net import masked_logits
from selfplay import encode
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
    ) -> None:
        self.net = net
        self.device = device
        self.temperature = temperature
        self.name = name
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def select(self, board: Board) -> int:
        self.net.eval()
        obs, mask = encode(board)
        obs_t = torch.as_tensor(obs[None], device=self.device)
        mask_t = torch.as_tensor(mask[None], device=self.device)
        logits, _ = self.net(obs_t)
        logits = masked_logits(logits, mask_t)[0]

        if self.temperature <= 0:
            return int(torch.argmax(logits).item())
        probs = torch.softmax(logits / self.temperature, dim=-1).cpu().numpy()
        probs = probs / probs.sum()
        return int(self.rng.choice(len(probs), p=probs))

    @torch.no_grad()
    def value_of(self, board: Board) -> float:
        """手番側から見た予想勝敗。学習の様子を見るための補助。"""
        self.net.eval()
        obs, _ = encode(board)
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
    keep_records: bool = False,
) -> tuple[dict[str, float], dict[str, list[GameRecord]]]:
    """各ベンチマークとの勝率(引き分けは0.5勝)を返す。"""
    agent = NetAgent(net, device=device, temperature=temperature, seed=seed)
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
