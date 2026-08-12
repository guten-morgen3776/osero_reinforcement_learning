"""評価。ベンチマークとの対戦と、AlphaZero特有の「ラチェット指標」。

ラチェット指標 = MCTS(p,v) と p 単体（探索なし）を戦わせた勝率。
    0.65〜0.80 → 教師(探索)が生徒(方策)より先行している = 学習の伸びしろあり
    0.50 に近い → 探索が方策を改善できていない = ラチェットが止まっている
"""

from __future__ import annotations

import numpy as np
import torch

import _bootstrap  # noqa: F401
from features import encode
from mcts import DEFAULT_C_PUCT, Node, run_batched_mcts
from net import masked_logits
from tools.othello import Board, GameRecord, RandomOpeningAgent, make_agent, play_match

BENCHMARKS = ["random", "greedy", "positional", "minimax2"]


class PolicyAgent:
    """探索なし。方策ヘッドだけで指す（蒸留がどれだけ進んだかを見る用）。"""

    def __init__(
        self,
        net: torch.nn.Module,
        *,
        device: torch.device | str = "cpu",
        temperature: float = 0.0,
        name: str = "policy",
        seed: int | None = None,
    ) -> None:
        self.net = net
        self.device = device
        self.temperature = temperature
        self.name = name
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    @torch.no_grad()
    def select(self, board: Board) -> int:
        self.net.eval()
        obs, mask = encode(board)
        logits, _ = self.net(torch.as_tensor(obs[None], device=self.device))
        logits = masked_logits(logits, torch.as_tensor(mask[None], device=self.device))[0]
        if self.temperature <= 0:
            return int(torch.argmax(logits).item())
        probs = torch.softmax(logits / self.temperature, dim=-1).cpu().numpy()
        return int(self.rng.choice(len(probs), p=probs / probs.sum()))

    @torch.no_grad()
    def value_of(self, board: Board) -> float:
        self.net.eval()
        obs, _ = encode(board)
        _, value = self.net(torch.as_tensor(obs[None], device=self.device))
        return float(value.item())


class MCTSAgent:
    """MCTS で指す（本番の指し手）。"""

    def __init__(
        self,
        net: torch.nn.Module,
        *,
        simulations: int = 32,
        c_puct: float = DEFAULT_C_PUCT,
        device: torch.device | str = "cpu",
        temperature: float = 0.0,
        add_noise: bool = False,
        name: str | None = None,
        seed: int | None = None,
    ) -> None:
        self.net = net
        self.simulations = simulations
        self.c_puct = c_puct
        self.device = device
        self.temperature = temperature
        self.add_noise = add_noise
        self.name = name or f"mcts{simulations}"
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def select(self, board: Board) -> int:
        root = Node(board=board)
        run_batched_mcts(
            self.net,
            [root],
            simulations=self.simulations,
            c_puct=self.c_puct,
            device=self.device,
            rng=self.rng,
            add_noise=self.add_noise,
        )
        probs = root.policy(temperature=self.temperature)
        if self.temperature <= 0:
            return root.legal[int(np.argmax(probs))]
        return root.legal[int(self.rng.choice(len(probs), p=probs))]


def evaluate(
    net: torch.nn.Module,
    *,
    games: int = 40,
    size: int = 8,
    device: torch.device | str = "cpu",
    benchmarks: list[str] | None = None,
    simulations: int = 0,
    seed: int = 0,
    opening_plies: int = 6,
    keep_records: bool = False,
) -> tuple[dict[str, float], dict[str, list[GameRecord]]]:
    """ベンチマークとの勝率。simulations>0 なら探索ありで測る。

    opening_plies > 0 なら序盤をランダム化する。**決定的な相手(ab4 など)を
    測るときは必須**。こちらの方策も argmax で決定的なので、そのまま対戦させると
    先手番・後手番の2局しか違う棋譜が生まれず、勝率が 0/50/100% に張り付く。
    """
    agent = (
        MCTSAgent(net, simulations=simulations, device=device, seed=seed)
        if simulations > 0
        else PolicyAgent(net, device=device, seed=seed)
    )
    win_rates: dict[str, float] = {}
    records: dict[str, list[GameRecord]] = {}
    for i, name in enumerate(benchmarks or BENCHMARKS):
        opponent = make_agent(name, seed=seed + i)
        left, right = agent, opponent
        if opening_plies > 0:
            left = RandomOpeningAgent(agent, plies=opening_plies, seed=seed + i)
            right = RandomOpeningAgent(opponent, plies=opening_plies, seed=seed + i + 977)
        result = play_match(
            left,
            right,
            games=games,
            size=size,
            swap_colors=True,
            keep_records=keep_records,
        )
        win_rates[name] = result.win_rate
        if keep_records:
            records[name] = result.records
    return win_rates, records


def search_gain(
    net: torch.nn.Module,
    *,
    games: int = 20,
    simulations: int = 32,
    size: int = 8,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> float:
    """ラチェット指標: MCTS 対 方策のみ の勝率（MCTS視点）。"""
    result = play_match(
        MCTSAgent(net, simulations=simulations, device=device, seed=seed, name="mcts"),
        PolicyAgent(net, device=device, seed=seed + 1, temperature=0.25, name="policy"),
        games=games,
        size=size,
        swap_colors=True,
        keep_records=False,
    )
    return result.win_rate
