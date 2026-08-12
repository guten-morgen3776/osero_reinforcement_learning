"""リプレイバッファ（直近の自己対戦データを貯めて、そこから学習する）。

AlphaZero式ではオンポリシー制約が無い（重要度比が出てこない）ので、
過去の対局データを何度でも学習に使える。PPO との大きな違いのひとつ。

盤面の8対称によるデータ拡張もここで行う。**交差エントロピーと回帰なので
重要度比の爆発が起きず、安全に使える**（exp003 が PPO で踏んだ問題は起きない）。
"""

from __future__ import annotations

from collections import deque

import numpy as np

import _bootstrap  # noqa: F401
from selfplay import Episode
from symmetry import symmetries


class ReplayBuffer:
    """(観測, 訪問回数分布, 勝敗, 合法手マスク) を貯める固定長バッファ。"""

    def __init__(self, capacity: int = 100_000, size: int = 8, augment: bool = True) -> None:
        self.capacity = capacity
        self.size = size
        self.augment = augment
        self.obs: deque[np.ndarray] = deque(maxlen=capacity)
        self.policies: deque[np.ndarray] = deque(maxlen=capacity)
        self.values: deque[float] = deque(maxlen=capacity)
        self.masks: deque[np.ndarray] = deque(maxlen=capacity)
        self.total_added = 0

    def add_episodes(self, episodes: list[Episode]) -> int:
        added = 0
        for episode in episodes:
            for sample in episode.samples:
                self.obs.append(sample.obs)
                self.policies.append(sample.policy)
                self.values.append(sample.value)
                self.masks.append(sample.mask)
                added += 1
        self.total_added += added
        return added

    def __len__(self) -> int:
        return len(self.obs)

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """ミニバッチを取り出す。augment=True なら1件ごとにランダムな対称変換をかける。"""
        n = len(self)
        if n == 0:
            raise ValueError("バッファが空です")
        idx = rng.integers(0, n, size=min(batch_size, n))

        obs = np.stack([self.obs[i] for i in idx])
        policies = np.stack([self.policies[i] for i in idx])
        masks = np.stack([self.masks[i] for i in idx])
        values = np.asarray([self.values[i] for i in idx], dtype=np.float32)

        if self.augment:
            ops = symmetries(self.size)
            choice = rng.integers(0, len(ops), size=len(idx))
            for row, op_index in enumerate(choice):
                if op_index == 0:
                    continue
                gather, _ = ops[op_index]
                obs[row] = obs[row].reshape(obs.shape[1], -1)[:, gather].reshape(obs.shape[1:])
                policies[row] = policies[row][gather]
                masks[row] = masks[row][gather]

        return obs, policies, values, masks

    def stats(self) -> dict[str, float]:
        return {
            "buffer_size": len(self),
            "buffer_total_added": self.total_added,
            "buffer_mean_value": float(np.mean(self.values)) if len(self) else 0.0,
        }
