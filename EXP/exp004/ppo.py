"""PPOの学習部分(アドバンテージ計算とパラメータ更新)。

■ 二人零和ゲームでのアドバンテージ
各ステップの観測も価値も「その手番のプレイヤー視点」で表現している。
そのため相手番をまたぐときは価値の符号が反転する:

    V_{手番t視点}(s_{t+1}) = sign_t * V(s_{t+1})
    sign_t = +1 (次のステップも同じプレイヤー=パスを挟んだ場合) / -1 (相手番)

これを踏まえてTD誤差とGAEを計算する:

    delta_t = gamma * sign_t * V(s_{t+1}) - V(s_t)          (途中の報酬は0)
    A_t     = delta_t + gamma * lambda * sign_t * A_{t+1}

最終ステップだけ報酬(勝敗)が入る:  delta_T = z_T - V(s_T)

lambda=1, gamma=1 のとき A_t + V(s_t) は「その手番から見た最終結果 z_t」に一致する
(= 中間報酬なしのモンテカルロ収益)。テストでこの一致を確認している。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from net import masked_distribution
from selfplay import Episode, outcome_for


def episode_advantages(
    values: np.ndarray,
    players: np.ndarray,
    winner: int,
    *,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """1対局ぶんの (advantages, returns) を返す。"""
    steps = len(values)
    advantages = np.zeros(steps, dtype=np.float32)
    running = 0.0
    for t in reversed(range(steps)):
        if t == steps - 1:
            # 終局。報酬は最後に打ったプレイヤーから見た勝敗、次状態の価値は0
            delta = outcome_for(int(players[t]), winner) - values[t]
            running = delta
        else:
            sign = 1.0 if players[t + 1] == players[t] else -1.0
            delta = gamma * sign * values[t + 1] - values[t]
            running = delta + gamma * gae_lambda * sign * running
        advantages[t] = running
    returns = advantages + values
    return advantages, returns.astype(np.float32)


def value_diagnostics(episodes: list[Episode]) -> dict[str, float]:
    """価値ヘッドが「最終結果」をどれだけ説明できているかを測る。

    ログしている value_loss は GAE(lambda<1) のブートストラップ目標に対する誤差
    なので小さく出やすい。実力を見るにはこちらを使う。
        explained_variance: 1.0で完璧、0で「常に平均を答える」と同等、負なら無意味
        value_sign_acc:     勝ち負けの符号を当てた率
    """
    values, outcomes = [], []
    for episode in episodes:
        if len(episode) == 0:
            continue
        values.append(episode.values)
        outcomes.append(
            np.array([outcome_for(int(p), episode.winner) for p in episode.players], dtype=np.float32)
        )
    if not values:
        return {"explained_variance": float("nan"), "value_sign_acc": float("nan")}

    v = np.concatenate(values)
    z = np.concatenate(outcomes)
    var = float(np.var(z))
    return {
        "explained_variance": float(1.0 - np.var(z - v) / var) if var > 1e-9 else float("nan"),
        "value_sign_acc": float(np.mean(np.sign(v) == np.sign(z))),
    }


@dataclass
class Batch:
    """PPO更新に渡す1イテレーションぶんのデータ。"""

    obs: torch.Tensor
    actions: torch.Tensor
    masks: torch.Tensor
    old_logps: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    old_values: torch.Tensor

    def __len__(self) -> int:
        return self.obs.shape[0]


def make_batch(
    episodes: list[Episode],
    *,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    device: torch.device | str = "cpu",
) -> Batch:
    advantages, returns = [], []
    for episode in episodes:
        adv, ret = episode_advantages(
            episode.values, episode.players, episode.winner, gamma=gamma, gae_lambda=gae_lambda
        )
        advantages.append(adv)
        returns.append(ret)

    to = lambda arr, dtype: torch.as_tensor(np.concatenate(arr), dtype=dtype, device=device)  # noqa: E731
    return Batch(
        obs=to([e.obs for e in episodes], torch.float32),
        actions=to([e.actions for e in episodes], torch.int64),
        masks=to([e.masks for e in episodes], torch.bool),
        old_logps=to([e.logps for e in episodes], torch.float32),
        advantages=to(advantages, torch.float32),
        returns=to(returns, torch.float32),
        old_values=to([e.values for e in episodes], torch.float32),
    )


class PPO:
    """PPO-clip による更新。"""

    def __init__(
        self,
        net: nn.Module,
        *,
        lr: float = 3e-4,
        clip_range: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        epochs: int = 4,
        minibatch_size: int = 256,
        target_kl: float | None = 0.03,
        normalize_advantage: bool = True,
        clip_value: bool = True,
    ) -> None:
        self.net = net
        self.optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        self.clip_range = clip_range
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.target_kl = target_kl
        self.normalize_advantage = normalize_advantage
        self.clip_value = clip_value

    def update(self, batch: Batch, generator: torch.Generator | None = None) -> dict[str, float]:
        self.net.train()
        n = len(batch)
        advantages = batch.advantages
        if self.normalize_advantage and n > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        stats = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "clip_fraction": 0.0,
        }
        updates = 0
        stopped_early = False

        for _ in range(self.epochs):
            order = torch.randperm(n, generator=generator, device=batch.obs.device)
            for start in range(0, n, self.minibatch_size):
                idx = order[start : start + self.minibatch_size]
                logits, values = self.net(batch.obs[idx])
                dist = masked_distribution(logits, batch.masks[idx])
                logps = dist.log_prob(batch.actions[idx])
                entropy = dist.entropy().mean()

                ratio = torch.exp(logps - batch.old_logps[idx])
                adv = advantages[idx]
                policy_loss = -torch.min(
                    ratio * adv,
                    torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range) * adv,
                ).mean()

                if self.clip_value:
                    clipped = batch.old_values[idx] + torch.clamp(
                        values - batch.old_values[idx], -self.clip_range, self.clip_range
                    )
                    value_loss = torch.max(
                        (values - batch.returns[idx]) ** 2, (clipped - batch.returns[idx]) ** 2
                    ).mean()
                else:
                    value_loss = ((values - batch.returns[idx]) ** 2).mean()

                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    log_ratio = logps - batch.old_logps[idx]
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()  # Schulman近似
                    clip_fraction = ((ratio - 1).abs() > self.clip_range).float().mean().item()

                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"] += value_loss.item()
                stats["entropy"] += entropy.item()
                stats["approx_kl"] += approx_kl
                stats["clip_fraction"] += clip_fraction
                updates += 1

            if self.target_kl is not None and updates and stats["approx_kl"] / updates > self.target_kl:
                stopped_early = True
                break

        for key in stats:
            stats[key] /= max(updates, 1)
        stats["updates"] = updates
        stats["early_stop"] = float(stopped_early)
        return stats
