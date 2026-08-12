"""exp001: 自己対戦 + PPO でオセロを学習する。

報酬は勝敗のみ(勝ち+1 / 引き分け0 / 負け-1)。中間報酬もヒューリスティックも
学習には使わず、ヒューリスティックは評価の物差しとしてだけ使う。

    python EXP/exp001/train.py --iters 200 --games-per-iter 32

各イテレーションでやること:
    1. いまのネットで自己対戦して経験を集める
    2. GAEでアドバンテージを計算し、PPOでネットを更新する
    3. ときどきベンチマークと対戦して勝率を測り、棋譜をHTMLに書き出す
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

import _bootstrap  # noqa: F401
from evaluate import BENCHMARKS, NetAgent, evaluate
from net import PolicyValueNet
from ppo import PPO, make_batch
from selfplay import run_selfplay, selfplay_stats
from tools.othello import Board, write_html

HERE = Path(__file__).resolve().parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="オセロ自己対戦PPO (exp001)")
    # 実験設定
    p.add_argument("--run-name", default=None, help="出力先 runs/<name> (既定は日時)")
    p.add_argument("--iters", type=int, default=200, help="イテレーション数")
    p.add_argument("--games-per-iter", type=int, default=32, help="1イテレーションの自己対戦数")
    p.add_argument("--size", type=int, default=8, help="盤面サイズ")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    # ネットワーク
    p.add_argument("--channels", type=int, default=32)
    p.add_argument("--blocks", type=int, default=2)
    # PPO
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=4, help="1バッチあたりの学習エポック数")
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=1.0, help="終局のみ報酬なので既定は1.0")
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--target-kl", type=float, default=0.03, help="超えたらそのイテレーションの更新を打ち切る")
    p.add_argument("--temperature", type=float, default=1.0, help="自己対戦時のサンプリング温度")
    # 評価
    p.add_argument("--eval-every", type=int, default=10, help="何イテレーションごとに評価するか")
    p.add_argument("--eval-games", type=int, default=40, help="ベンチマーク1つあたりの対局数")
    p.add_argument("--benchmarks", nargs="*", default=BENCHMARKS)
    p.add_argument("--no-html", action="store_true", help="評価時の棋譜HTMLを書き出さない")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    run_name = args.run_name or time.strftime("%Y%m%d-%H%M%S")
    run_dir = HERE / "runs" / run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "games").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    device = torch.device(args.device)
    net = PolicyValueNet(size=args.size, channels=args.channels, blocks=args.blocks).to(device)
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
    generator = torch.Generator(device="cpu").manual_seed(args.seed)

    print(f"run: {run_dir}")
    print(f"device: {device} / パラメータ数: {net.n_params:,}")
    print(f"自己対戦 {args.games_per_iter}局/iter × {args.iters}iter = {args.games_per_iter * args.iters:,}局\n")

    log_path = run_dir / "log.csv"
    log_fields = [
        "iteration", "games", "steps", "total_games", "elapsed_sec",
        "mean_length", "black_win_rate", "draw_rate",
        "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
        "start_value", *[f"vs_{name}" for name in args.benchmarks],
    ]
    log_file = log_path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(log_file, fieldnames=log_fields, extrasaction="ignore")
    writer.writeheader()

    started = time.perf_counter()
    total_games = 0
    best_score = -1.0

    for iteration in range(1, args.iters + 1):
        episodes = run_selfplay(
            net,
            args.games_per_iter,
            size=args.size,
            device=device,
            temperature=args.temperature,
            generator=generator,
        )
        total_games += len(episodes)
        sp_stats = selfplay_stats(episodes)

        batch = make_batch(episodes, gamma=args.gamma, gae_lambda=args.gae_lambda, device=device)
        update_stats = ppo.update(batch, generator=generator)

        row = {
            "iteration": iteration,
            "total_games": total_games,
            "elapsed_sec": round(time.perf_counter() - started, 1),
            **sp_stats,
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
                keep_records=not args.no_html,
            )
            row.update({f"vs_{k}": round(v, 4) for k, v in win_rates.items()})
            row["start_value"] = round(
                NetAgent(net, device=device).value_of(Board.initial(args.size)), 4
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
    print(f"ログ: {log_path}")
    return 0


def format_row(row: dict, benchmarks: list[str], do_eval: bool) -> str:
    base = (
        f"iter {row['iteration']:>4}  "
        f"{row['elapsed_sec']:>7.1f}s  "
        f"手数 {row['mean_length']:>4.1f}  "
        f"黒勝率 {row['black_win_rate']:.2f}  "
        f"entropy {row['entropy']:.3f}  "
        f"KL {row['approx_kl']:+.4f}  "
        f"v_loss {row['value_loss']:.3f}"
    )
    if not do_eval:
        return base
    wins = "  ".join(f"vs {name} {row.get(f'vs_{name}', float('nan')):.0%}" for name in benchmarks)
    return f"{base}\n            評価: {wins}   初期局面の価値 {row.get('start_value')}"


def save_checkpoint(path: Path, net, args, iteration: int, win_rates: dict) -> None:
    torch.save(
        {
            "model": net.state_dict(),
            "config": vars(args),
            "iteration": iteration,
            "win_rates": win_rates,
        },
        path,
    )


def dump_games(run_dir: Path, iteration: int, records, episodes, args) -> None:
    """評価対局と自己対戦の棋譜をビューア用HTMLに書き出す。"""
    selected = []
    for name in args.benchmarks:
        selected.extend(records.get(name, [])[:2])
    selected.extend(
        ep.to_record(args.size, "ppo(self)", "ppo(self)") for ep in episodes[:2]
    )
    if selected:
        write_html(
            selected,
            run_dir / "games" / f"iter{iteration:04d}.html",
            title=f"exp001 iter {iteration}",
        )


if __name__ == "__main__":
    raise SystemExit(main())
