"""AlphaZero の学習則。

    loss = -Σ π(a) log p(a|s)   ← 方策: 探索の訪問回数分布への交差エントロピー
         + (v(s) - z)^2          ← 価値: 実際の勝敗への回帰
         + L2正則化(weight decay)

PPO と違い、アドバンテージも重要度比もクリッピングも無い。単なる教師あり学習
なので、リプレイバッファからの再利用も対称データ拡張も安全に使える。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import _bootstrap  # noqa: F401
from net import masked_logits
from replay import ReplayBuffer


class Learner:
    def __init__(
        self,
        net: nn.Module,
        *,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        value_coef: float = 1.0,
        batch_size: int = 256,
        steps_per_iter: int = 32,
        max_grad_norm: float = 1.0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.net = net
        self.optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
        self.value_coef = value_coef
        self.batch_size = batch_size
        self.steps_per_iter = steps_per_iter
        self.max_grad_norm = max_grad_norm
        self.device = device

    def loss_on(
        self,
        obs: torch.Tensor,
        target_policy: torch.Tensor,
        target_value: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        logits, value = self.net(obs)
        log_probs = F.log_softmax(masked_logits(logits, mask), dim=-1)

        # 非合法手には確率0が入っているので、そのまま内積でよい
        policy_loss = -(target_policy * log_probs).sum(dim=-1).mean()
        value_loss = F.mse_loss(value, target_value)
        loss = policy_loss + self.value_coef * value_loss

        with torch.no_grad():
            probs = log_probs.exp()
            entropy = -(probs * log_probs).sum(dim=-1).mean().item()
            # 探索の分布そのもののエントロピー（ターゲット側）
            target_entropy = -(
                target_policy * torch.log(target_policy.clamp_min(1e-12))
            ).sum(dim=-1).mean().item()
            agree = (probs.argmax(dim=-1) == target_policy.argmax(dim=-1)).float().mean().item()

        return loss, {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy,
            "target_entropy": target_entropy,
            "top1_agree": agree,   # NNの最善手が探索の最善手と一致した率
        }

    def update(self, buffer: ReplayBuffer, rng: np.random.Generator) -> dict[str, float]:
        """バッファからサンプリングして steps_per_iter 回だけ勾配を流す。"""
        self.net.train()
        totals: dict[str, float] = {}
        steps = 0

        for _ in range(self.steps_per_iter):
            obs_np, policy_np, value_np, mask_np = buffer.sample(self.batch_size, rng)
            obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
            target_policy = torch.as_tensor(policy_np, dtype=torch.float32, device=self.device)
            target_value = torch.as_tensor(value_np, dtype=torch.float32, device=self.device)
            mask = torch.as_tensor(mask_np, dtype=torch.bool, device=self.device)

            loss, stats = self.loss_on(obs, target_policy, target_value, mask)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
            self.optimizer.step()

            for key, value in stats.items():
                totals[key] = totals.get(key, 0.0) + value
            steps += 1

        return {key: value / max(steps, 1) for key, value in totals.items()} | {"train_steps": steps}


@torch.no_grad()
def value_diagnostics(
    net: nn.Module,
    buffer: ReplayBuffer,
    rng,
    samples: int = 2048,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """価値ヘッドが勝敗をどれだけ説明できているか（exp002 以降と同じ指標）。"""
    net.eval()
    obs_np, _, value_np, _ = buffer.sample(min(samples, len(buffer)), rng)
    obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
    _, predicted = net(obs)
    v = predicted.cpu().numpy()
    z = value_np
    var = float(np.var(z))
    return {
        "explained_variance": float(1.0 - np.var(z - v) / var) if var > 1e-9 else float("nan"),
        "value_sign_acc": float(np.mean(np.sign(v) == np.sign(z))),
    }
