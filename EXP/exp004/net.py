"""軽量TCN（時間方向の因果的膨張畳み込み）で方策と価値を出すネットワーク。

入力は (B, K, 4, N, N) の履歴つき観測（features.py を参照）。

    1) フレームエンコーダ（全時刻で重み共有の2D畳み込み）
         各時刻の盤面を特徴マップに変換する
    2) TCN（時間方向）
         Conv3d の kernel=(2,1,1) を dilation=1,2,4 と積む。各マスについて
         「そのマスが時間とともにどう変わったか」を見る。因果パディング
         （左＝過去側だけ埋める）なので未来を覗かない。
         受容野 = 1 + Σ(kernel-1)*dilation → ブロック3つで8手ぶん
    3) 最新時刻の特徴だけを取り出して空間畳み込み → 方策/価値ヘッド

exp002 の PolicyValueNet と同じ出力インターフェース:
    logits: (B, N*N)   value: (B,)  （tanh なので -1..+1、手番側視点）

パラメータ数は exp002 と同程度に収まるようにしてある（既定で約4万）。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_SIZE = 8
IN_PLANES = 4


class TemporalBlock(nn.Module):
    """時間方向の因果的膨張畳み込み + 残差接続。"""

    def __init__(self, channels: int, kernel: int = 2, dilation: int = 1) -> None:
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv3d(channels, channels, (kernel, 1, 1), dilation=(dilation, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, K, N, N)。F.pad の順は (W左,W右, H左,H右, K左,K右)
        y = F.pad(x, (0, 0, 0, 0, self.pad, 0))   # 過去側だけ埋める = 因果的
        return x + F.relu(self.conv(y))

    @property
    def receptive_field(self) -> int:
        return self.pad


class TCNPolicyValueNet(nn.Module):
    def __init__(
        self,
        size: int = DEFAULT_SIZE,
        history: int = 8,
        frame_channels: int = 24,
        tcn_blocks: int = 3,
        tcn_kernel: int = 2,
        channels: int = 32,
        blocks: int = 1,
        value_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.size = size
        self.history = history
        self.n_actions = size * size

        # 1) 各時刻の盤面を符号化（時刻間で重み共有）
        self.frame_encoder = nn.Sequential(
            nn.Conv2d(IN_PLANES, frame_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )

        # 2) 時間方向のTCN
        self.temporal = nn.ModuleList(
            [
                TemporalBlock(frame_channels, tcn_kernel, dilation=2**i)
                for i in range(tcn_blocks)
            ]
        )

        # 3) 最新時刻の特徴を空間的にまとめる
        layers: list[nn.Module] = [
            nn.Conv2d(frame_channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
        ]
        for _ in range(blocks):
            layers += [nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True)]
        self.spatial = nn.Sequential(*layers)

        self.policy_conv = nn.Conv2d(channels, 2, 1)
        self.policy_fc = nn.Linear(2 * self.n_actions, self.n_actions)

        self.value_conv = nn.Conv2d(channels, 1, 1)
        self.value_fc1 = nn.Linear(self.n_actions, value_hidden)
        self.value_fc2 = nn.Linear(value_hidden, 1)

        self.apply(_init_weights)

    @property
    def receptive_field(self) -> int:
        """TCNが遡れる手数。"""
        return 1 + sum(block.receptive_field for block in self.temporal)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.dim() == 4:            # (B, P, N, N) が来たら履歴1として扱う
            x = x.unsqueeze(1)
        batch, steps, planes, size, _ = x.shape

        h = self.frame_encoder(x.reshape(batch * steps, planes, size, size))
        h = h.reshape(batch, steps, -1, size, size).permute(0, 2, 1, 3, 4)   # (B,C,K,N,N)

        for block in self.temporal:
            h = block(h)

        h = h[:, :, -1]             # 最新時刻だけ使う (B,C,N,N)
        h = self.spatial(h)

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
    if isinstance(module, (nn.Conv2d, nn.Conv3d, nn.Linear)):
        nn.init.orthogonal_(module.weight, gain=1.0)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """非合法手のロジットを潰す。mask は True が合法手。"""
    return logits.masked_fill(~mask, torch.finfo(logits.dtype).min)


def masked_distribution(logits: torch.Tensor, mask: torch.Tensor) -> torch.distributions.Categorical:
    return torch.distributions.Categorical(logits=masked_logits(logits, mask))
