"""残差ブロックを積んだ方策+価値ネットワーク（AlphaZero標準形の縮小版）。

exp007 までは 3x3畳み込み3層（3.2万パラメータ）だったが、2つ問題があった。

    1. **受容野が 7x7 で盤面(8x8)全体に届いていない**
       オセロは一手が盤全体に波及するのに、1回の前向き計算で全域を統合できない
    2. **ヘッドが極端に細い**
       方策ヘッドは特徴を2チャンネル(=128次元)に絞ってから64マスに写していた。
       「方策のみが弱い」「top1_agree が 0.69〜0.75 で頭打ち」の原因の候補

そこで残差ブロックで深くし（受容野を全域に）、ヘッドを厚くする。

    入力 (3,8,8)
      stem      Conv3x3(3→C) + BN + ReLU
      残差×B    [Conv3x3(C→C)+BN+ReLU + Conv3x3(C→C)+BN + skip + ReLU]
      方策ヘッド  Conv1x1(C→pc) + BN + ReLU + Linear(pc*N→N)
      価値ヘッド  Conv1x1(C→vc) + BN + ReLU + Linear(vc*N→h) + ReLU + Linear(h→1) + tanh

既定(C=96, B=5)で約90万パラメータ、受容野 23x23。

■ 速度について
このサイズはCPUだと重すぎる（自己対戦が7倍遅くなる）が、**MPS(Apple GPU)では
壁時計が1.3倍にしか増えない**。MCTS自己対戦はPython側の木の管理と呼び出し
レイテンシで律速していて、ネットのFLOPsが支配的でないため。`--device mps` 前提。

■ BatchNorm の扱い
自己対戦・評価では `net.eval()`（移動平均を使う）、学習では `net.train()` が
呼ばれている必要がある。mcts.evaluate_boards と learn.Learner でそうしている。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_SIZE = 8
IN_PLANES = 3


class ResidualBlock(nn.Module):
    """Conv-BN-ReLU-Conv-BN + スキップ接続。深くしても学習が壊れないようにする。"""

    def __init__(self, channels: int, batch_norm: bool = True) -> None:
        super().__init__()
        bias = not batch_norm
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=bias)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=bias)
        self.norm1 = nn.BatchNorm2d(channels) if batch_norm else nn.Identity()
        self.norm2 = nn.BatchNorm2d(channels) if batch_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.norm1(self.conv1(x)))
        return F.relu(x + self.norm2(self.conv2(h)))


class PolicyValueNet(nn.Module):
    def __init__(
        self,
        size: int = DEFAULT_SIZE,
        channels: int = 96,
        blocks: int = 5,
        policy_channels: int = 8,
        value_channels: int = 4,
        value_hidden: int = 128,
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        self.size = size
        self.blocks = blocks
        self.n_actions = size * size
        bias = not batch_norm

        self.stem = nn.Sequential(
            nn.Conv2d(IN_PLANES, channels, 3, padding=1, bias=bias),
            nn.BatchNorm2d(channels) if batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*[ResidualBlock(channels, batch_norm) for _ in range(blocks)])

        self.policy_conv = nn.Conv2d(channels, policy_channels, 1, bias=bias)
        self.policy_norm = nn.BatchNorm2d(policy_channels) if batch_norm else nn.Identity()
        self.policy_fc = nn.Linear(policy_channels * self.n_actions, self.n_actions)

        self.value_conv = nn.Conv2d(channels, value_channels, 1, bias=bias)
        self.value_norm = nn.BatchNorm2d(value_channels) if batch_norm else nn.Identity()
        self.value_fc1 = nn.Linear(value_channels * self.n_actions, value_hidden)
        self.value_fc2 = nn.Linear(value_hidden, 1)

        self.apply(_init_weights)

    @property
    def receptive_field(self) -> int:
        """1回の前向き計算で見える範囲（3x3畳み込み1層につき +2）。"""
        return 1 + 2 * (1 + 2 * self.blocks)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.tower(self.stem(x))

        p = F.relu(self.policy_norm(self.policy_conv(h))).flatten(1)
        logits = self.policy_fc(p)

        v = F.relu(self.value_norm(self.value_conv(h))).flatten(1)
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
