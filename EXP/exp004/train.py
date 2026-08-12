"""exp004: 履歴つき観測 + 軽量TCN + 自己対戦 + スナップショットプール + PPO。

exp002 から変えたのはネットワークと観測だけ。1枚の盤面ではなく直近K手の
盤面を並べ、時間方向の因果的膨張畳み込み(TCN)で処理する。

    python EXP/exp004/train.py --iters 400 --games-per-iter 48 --history 8

報酬は勝敗のみ、ヒューリスティックは評価専用、プール設定もexp002のまま。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

import _bootstrap  # noqa: F401
from evaluate import BENCHMARKS, NetAgent, evaluate
from net import TCNPolicyValueNet
from ppo import PPO, make_batch, value_diagnostics
from selfplay import SnapshotPool, run_selfplay, selfplay_stats
from tools.othello import Board, write_html

HERE = Path(__file__).resolve().parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="オセロ自己対戦PPO + 履歴TCN (exp004)")
    p.add_argument("--run-name", default=None)
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--games-per-iter", type=int, default=48)
    p.add_argument("--size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    # スナップショットプール(exp002で追加した部分)
    p.add_argument("--pool-ratio", type=float, default=0.5, help="プール相手に回す対局の割合")
    p.add_argument("--pool-size", type=int, default=5, help="保持するスナップショット数(FIFO)")
    p.add_argument("--snapshot-every", type=int, default=10, help="何iterごとにスナップショットを取るか")
    p.add_argument("--opponent-temperature", type=float, default=1.0, help="スナップショット側の手の温度")
    # ネットワーク(exp004で変えた部分)
    p.add_argument("--history", type=int, default=8, help="観測に含める直近の局面数")
    p.add_argument("--frame-channels", type=int, default=24, help="フレームエンコーダのチャンネル数")
    p.add_argument("--tcn-blocks", type=int, default=3, help="時間方向のブロック数(受容野=1+Σ2^i)")
    p.add_argument("--tcn-kernel", type=int, default=2)
    p.add_argument("--channels", type=int, default=32, help="空間畳み込みのチャンネル数")
    p.add_argument("--blocks", type=int, default=1)
    # PPO
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--temperature", type=float, default=1.0)
    # 評価
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-games", type=int, default=60)
    p.add_argument("--benchmarks", nargs="*", default=BENCHMARKS)
    p.add_argument("--no-html", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    run_name = args.run_name or time.strftime("%Y%m%d-%H%M%S")
    run_dir = HERE / "runs" / run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "games").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    device = torch.device(args.device)
    make_net = lambda: TCNPolicyValueNet(  # noqa: E731
        size=args.size,
        history=args.history,
        frame_channels=args.frame_channels,
        tcn_blocks=args.tcn_blocks,
        tcn_kernel=args.tcn_kernel,
        channels=args.channels,
        blocks=args.blocks,
    ).to(device)
    net = make_net()
    ppo = PPO(
        net,
        lr=args.lr,
        clip_range=args.clip_range,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        max_grad_norm=args.max_grad_norm,
        epochs=args.epochs,
        minibatch_size=args.minibatch_size,
        target_kl=args.target_kl,
    )
    pool = SnapshotPool(capacity=args.pool_size)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)

    print(f"run: {run_dir}")
    print(f"device: {device} / パラメータ数: {net.n_params:,}")
    print(f"観測: 直近{args.history}手 / TCNの受容野: {net.receptive_field}手")
    print(
        f"プール: 最大{args.pool_size}個 / {args.snapshot_every}iterごとに追加 / "
        f"対局の{args.pool_ratio:.0%}をプール相手に\n"
    )

    log_fields = [
        "iteration", "games", "steps", "total_games", "elapsed_sec",
        "mean_length", "black_win_rate", "draw_rate", "pool_games", "vs_pool", "pool_size",
        "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
        "explained_variance", "value_sign_acc", "start_value",
        *[f"vs_{name}" for name in args.benchmarks],
    ]
    log_file = (run_dir / "log.csv").open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(log_file, fieldnames=log_fields, extrasaction="ignore")
    writer.writeheader()

    started = time.perf_counter()
    total_games = 0
    best_score = -1.0

    for iteration in range(1, args.iters + 1):
        # スナップショットを取る(プールに過去の自分を貯める)
        if iteration == 1 or iteration % args.snapshot_every == 0:
            pool.add(net, iteration, factory=make_net)

        episodes = run_selfplay(
            net,
            args.games_per_iter,
            pool=pool,
            pool_ratio=args.pool_ratio,
            size=args.size,
            device=device,
            temperature=args.temperature,
            opponent_temperature=args.opponent_temperature,
            history=args.history,
            generator=generator,
            rng=rng,
        )
        total_games += len(episodes)

        batch = make_batch(episodes, gamma=args.gamma, gae_lambda=args.gae_lambda, device=device)
        update_stats = ppo.update(batch, generator=generator)

        row = {
            "iteration": iteration,
            "total_games": total_games,
            "elapsed_sec": round(time.perf_counter() - started, 1),
            "pool_size": len(pool),
            **selfplay_stats(episodes),
            **value_diagnostics(episodes),
            **update_stats,
        }

        do_eval = iteration % args.eval_every == 0 or iteration == args.iters
        if do_eval:
            win_rates, records = evaluate(
                net,
                games=args.eval_games,
                size=args.size,
                device=device,
                benchmarks=args.benchmarks,
                seed=args.seed + iteration,
                history=args.history,
                keep_records=not args.no_html,
            )
            row.update({f"vs_{k}": round(v, 4) for k, v in win_rates.items()})
            row["start_value"] = round(
                NetAgent(net, device=device, history=args.history).value_of(Board.initial(args.size)), 4
            )

            score = float(np.mean(list(win_rates.values())))
            save_checkpoint(run_dir / "checkpoints" / "latest.pt", net, args, iteration, win_rates)
            if score > best_score:
                best_score = score
                save_checkpoint(run_dir / "checkpoints" / "best.pt", net, args, iteration, win_rates)
            if not args.no_html:
                dump_games(run_dir, iteration, records, episodes, args)

        writer.writerow(row)
        log_file.flush()
        print(format_row(row, args.benchmarks, do_eval))

    log_file.close()
    print(f"\n完了: {time.perf_counter() - started:.1f}秒 / {total_games:,}局")
    print(f"レポート: python -m tools.rl_report {run_dir.relative_to(Path.cwd()) if run_dir.is_relative_to(Path.cwd()) else run_dir}")
    return 0


def format_row(row: dict, benchmarks: list[str], do_eval: bool) -> str:
    pool_part = f"vs_pool {row['vs_pool']:.2f}" if row.get("vs_pool") == row.get("vs_pool") and "vs_pool" in row else "vs_pool  --"
    base = (
        f"iter {row['iteration']:>4}  "
        f"{row['elapsed_sec']:>7.1f}s  "
        f"{pool_part}  "
        f"entropy {row['entropy']:.3f}  "
        f"KL {row['approx_kl']:+.4f}  "
        f"EV {row['explained_variance']:+.3f}"
    )
    if not do_eval:
        return base
    wins = "  ".join(f"vs {name} {row.get(f'vs_{name}', float('nan')):.0%}" for name in benchmarks)
    return f"{base}\n            評価: {wins}   初期局面の価値 {row.get('start_value')}"


def save_checkpoint(path: Path, net, args, iteration: int, win_rates: dict) -> None:
    torch.save(
        {"model": net.state_dict(), "config": vars(args), "iteration": iteration, "win_rates": win_rates},
        path,
    )


def dump_games(run_dir: Path, iteration: int, records, episodes, args) -> None:
    selected = []
    for name in args.benchmarks:
        selected.extend(records.get(name, [])[:2])
    for episode in episodes[:3]:
        if episode.opponent == "self":
            selected.append(episode.to_record(args.size, "ppo(self)", "ppo(self)"))
        else:
            from tools.othello import BLACK

            learner_is_black = episode.learner_color == BLACK
            selected.append(
                episode.to_record(
                    args.size,
                    "ppo(現在)" if learner_is_black else f"ppo({episode.opponent})",
                    f"ppo({episode.opponent})" if learner_is_black else "ppo(現在)",
                )
            )
    if selected:
        write_html(
            selected, run_dir / "games" / f"iter{iteration:04d}.html", title=f"exp004 iter {iteration}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
