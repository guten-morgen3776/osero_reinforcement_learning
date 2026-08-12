"""方策と価値を1つのネットワークで出す、小さめのCNN。

入力は Board.to_planes() の (3, N, N):
    plane 0: 手番側の石 / plane 1: 相手の石 / plane 2: 手番側の合法手
出力は
    logits: (B, N*N)  各マスに打つ確率のロジット(非合法手はマスクして使う)
    value : (B,)      手番側から見た予想勝敗 (tanh なので -1..+1)

盤面は常に手番側視点なので、黒番/白番でネットを分ける必要はない。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_SIZE = 8
IN_PLANES = 3


class PolicyValueNet(nn.Module):
    def __init__(
        self,
        size: int = DEFAULT_SIZE,
        channels: int = 32,
        blocks: int = 2,
        value_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.size = size
        self.n_actions = size * size

        layers: list[nn.Module] = [
            nn.Conv2d(IN_PLANES, channels, 3, padding=1),
            nn.ReLU(inplace=True),
        ]
        for _ in range(blocks):
            layers += [nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True)]
        self.body = nn.Sequential(*layers)

        # 方策ヘッド: 1x1 convでチャンネルを絞ってから全結合
        self.policy_conv = nn.Conv2d(channels, 2, 1)
        self.policy_fc = nn.Linear(2 * self.n_actions, self.n_actions)

        # 価値ヘッド
        self.value_conv = nn.Conv2d(channels, 1, 1)
        self.value_fc1 = nn.Linear(self.n_actions, value_hidden)
        self.value_fc2 = nn.Linear(value_hidden, 1)

        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)

        p = F.relu(self.policy_conv(h)).flatten(1)
        logits = self.policy_fc(p)

        v = F.relu(self.value_conv(h)).flatten(1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v)).squeeze(-1)

        return logits, value

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(module.weight, gain=1.0)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """非合法手のロジットを潰す。mask は True が合法手。"""
    return logits.masked_fill(~mask, torch.finfo(logits.dtype).min)


def masked_distribution(logits: torch.Tensor, mask: torch.Tensor) -> torch.distributions.Categorical:
    return torch.distributions.Categorical(logits=masked_logits(logits, mask))
