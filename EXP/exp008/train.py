"""exp008: ネットワークを大きくする（3.2万 → 90万パラメータ）。

学習の中身は exp005 と同一。変えたのは2点だけ。

    - イテレーション数を2倍(400)にした
    - **評価が天井に当たらないようにした**。exp005 では vs random 100%、
      vs minimax2 70%台で飽和し、伸びているかどうか読み取れなかった。
      tools に追加した高速アルファベータ(ab4/ab6)を物差しに加え、さらに
      「MCTSありの本番の強さ」を毎回測る(reference_win)

    python EXP/exp006/train.py --iters 400 --games-per-iter 48 --simulations 32

注意: `search_gain`(MCTS 対 方策のみ)は収束の判定には使えない。探索は方策の
32倍の計算を使うので、学習が進んでもほぼ常に勝つ。収束は「飽和しない
ベンチマークに対する勝率が横ばいになったか」で見る。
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
from evaluate import BENCHMARKS, MCTSAgent, PolicyAgent, evaluate, search_gain
from learn import Learner, value_diagnostics
from net import PolicyValueNet
from replay import ReplayBuffer
from selfplay import run_selfplay, selfplay_stats
from tools.othello import Board, RandomOpeningAgent, make_agent, play_match, write_html

HERE = Path(__file__).resolve().parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="オセロ AlphaZero式学習 (exp005)")
    p.add_argument("--run-name", default=None)
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--games-per-iter", type=int, default=32)
    p.add_argument("--size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="mps", choices=["cpu", "mps", "cuda"])
    # MCTS
    p.add_argument("--simulations", type=int, default=64, help="1手あたりのシミュレーション数")
    p.add_argument("--c-puct", type=float, default=1.5)
    p.add_argument("--temperature-moves", type=int, default=15, help="この手数まで τ=1 でサンプリング")
    p.add_argument("--dirichlet-alpha", type=float, default=0.5)
    p.add_argument("--dirichlet-eps", type=float, default=0.25)
    # リプレイバッファ
    p.add_argument("--buffer-size", type=int, default=100_000)
    p.add_argument("--no-augment", action="store_true", help="8対称のデータ拡張を切る")
    p.add_argument("--min-buffer", type=int, default=2_000, help="この件数が貯まるまで学習しない")
    # 学習
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--steps-per-iter", type=int, default=32, help="1イテレーションの勾配更新回数")
    p.add_argument("--value-coef", type=float, default=1.0)
    # ネットワーク(exp008で変えた部分)
    p.add_argument("--channels", type=int, default=96)
    p.add_argument("--blocks", type=int, default=5, help="残差ブロック数(受容野 = 1+2*(1+2*B))")
    p.add_argument("--policy-channels", type=int, default=8)
    p.add_argument("--value-channels", type=int, default=4)
    p.add_argument("--value-hidden", type=int, default=128)
    p.add_argument("--no-batch-norm", action="store_true")
    # 評価
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-games", type=int, default=40)
    p.add_argument("--eval-simulations", type=int, default=0,
                   help="評価も探索ありで行う場合のシミュレーション数(0=方策のみ)")
    p.add_argument("--gain-games", type=int, default=20, help="ラチェット指標の対局数")
    p.add_argument("--benchmarks", nargs="*", default=["random", "greedy", "positional", "ab4"])
    p.add_argument("--reference", default="ab4", help="探索ありの本番の強さを測る相手")
    p.add_argument("--reference-games", type=int, default=30)
    p.add_argument("--reference-simulations", type=int, default=None,
                   help="本番の強さを測るときのシミュレーション数(既定は学習と同じ)")
    p.add_argument("--compare-simulations", type=int, default=32,
                   help="他の実験と揃えて比較するための固定シミュレーション数")
    p.add_argument("--no-html", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    run_name = args.run_name or time.strftime("%Y%m%d-%H%M%S")
    run_dir = HERE / "runs" / run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "games").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    device = torch.device(args.device)
    net = build_net(args).to(device)
    buffer = ReplayBuffer(capacity=args.buffer_size, size=args.size, augment=not args.no_augment)
    learner = Learner(
        net,
        lr=args.lr,
        weight_decay=args.weight_decay,
        value_coef=args.value_coef,
        batch_size=args.batch_size,
        steps_per_iter=args.steps_per_iter,
        device=device,
    )

    print(f"run: {run_dir}")
    print(f"device: {device} / パラメータ数: {net.n_params:,} / 受容野 {net.receptive_field}x{net.receptive_field}")
    print(f"MCTS: {args.simulations}シミュレーション/手  c_puct={args.c_puct}")
    print(f"バッファ: 最大{args.buffer_size:,}件  8対称拡張: {'なし' if args.no_augment else 'あり'}")
    print(f"学習: {args.steps_per_iter}更新/iter × バッチ{args.batch_size}\n")

    log_fields = [
        "iteration", "games", "steps", "total_games", "elapsed_sec", "nn_calls",
        "mean_length", "black_win_rate", "draw_rate", "search_entropy", "mean_root_value",
        "policy_loss", "value_loss", "entropy", "target_entropy", "top1_agree", "train_steps",
        "buffer_size", "explained_variance", "value_sign_acc",
        "search_gain", "reference_win", "reference_win32", "start_value",
        *[f"vs_{name}" for name in args.benchmarks],
    ]
    log_file = (run_dir / "log.csv").open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(log_file, fieldnames=log_fields, extrasaction="ignore")
    writer.writeheader()

    started = time.perf_counter()
    total_games = 0
    best_score = -1.0

    for iteration in range(1, args.iters + 1):
        episodes, calls = run_selfplay(
            net,
            args.games_per_iter,
            size=args.size,
            simulations=args.simulations,
            c_puct=args.c_puct,
            temperature_moves=args.temperature_moves,
            device=device,
            rng=rng,
        )
        total_games += len(episodes)
        buffer.add_episodes(episodes)

        row = {
            "iteration": iteration,
            "total_games": total_games,
            "elapsed_sec": round(time.perf_counter() - started, 1),
            "nn_calls": calls,
            **selfplay_stats(episodes),
            **buffer.stats(),
        }

        if len(buffer) >= args.min_buffer:
            row.update(learner.update(buffer, rng))
            row.update(value_diagnostics(net, buffer, rng, device=device))

        do_eval = iteration % args.eval_every == 0 or iteration == args.iters
        if do_eval:
            win_rates, records = evaluate(
                net,
                games=args.eval_games,
                size=args.size,
                device=device,
                benchmarks=args.benchmarks,
                simulations=args.eval_simulations,
                seed=args.seed + iteration,
                keep_records=not args.no_html,
            )
            row.update({f"vs_{k}": round(v, 4) for k, v in win_rates.items()})
            row["search_gain"] = round(
                search_gain(
                    net,
                    games=args.gain_games,
                    simulations=args.simulations,
                    size=args.size,
                    device=device,
                    seed=args.seed + iteration,
                ),
                4,
            )
            row["start_value"] = round(
                PolicyAgent(net, device=device).value_of(Board.initial(args.size)), 4
            )
            # 本番(MCTSあり)の強さ。序盤をランダム化しないと決定的な対局2種類に
            # なってしまい、勝率が 0/50/100% に張り付くので注意
            for column, sims in (
                ("reference_win", args.reference_simulations or args.simulations),
                ("reference_win32", args.compare_simulations),
            ):
                if column == "reference_win32" and sims == (args.reference_simulations or args.simulations):
                    row["reference_win32"] = row["reference_win"]   # 同じ条件なら測り直さない
                    continue
                reference = play_match(
                    RandomOpeningAgent(
                        MCTSAgent(net, simulations=sims, device=device, seed=args.seed),
                        plies=6, seed=args.seed + iteration,
                    ),
                    RandomOpeningAgent(
                        make_agent(args.reference, seed=iteration), plies=6, seed=iteration
                    ),
                    games=args.reference_games,
                    keep_records=False,
                )
                row[column] = round(reference.win_rate, 4)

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
    print(f"\n完了: {(time.perf_counter() - started) / 60:.1f}分 / {total_games:,}局")
    print(f"レポート: python -m tools.rl_report EXP/exp005/runs/{run_name}")
    return 0


def build_net(args) -> PolicyValueNet:
    """設定からネットワークを作る（チェックポイントから復元するときも使う）。"""
    get = args.get if isinstance(args, dict) else lambda k, d=None: getattr(args, k, d)
    return PolicyValueNet(
        size=get("size", 8),
        channels=get("channels", 96),
        blocks=get("blocks", 5),
        policy_channels=get("policy_channels", 8),
        value_channels=get("value_channels", 4),
        value_hidden=get("value_hidden", 128),
        batch_norm=not get("no_batch_norm", False),
    )


def format_row(row: dict, benchmarks: list[str], do_eval: bool) -> str:
    base = (
        f"iter {row['iteration']:>4}  "
        f"{row['elapsed_sec']:>7.1f}s  "
        f"buf {row.get('buffer_size', 0):>6,}  "
        f"探索H {row.get('search_entropy', float('nan')):.2f}  "
        f"方策H {row.get('entropy', float('nan')):.2f}  "
        f"一致 {row.get('top1_agree', float('nan')):.2f}  "
        f"v_loss {row.get('value_loss', float('nan')):.3f}"
    )
    if not do_eval:
        return base
    wins = "  ".join(f"vs {name} {row.get(f'vs_{name}', float('nan')):.0%}" for name in benchmarks)
    return (
        f"{base}\n            方策のみ: {wins}\n"
        f"            MCTS本番 vs ab4 {row.get('reference_win', float('nan')):.0%} "
        f"(32回換算 {row.get('reference_win32', float('nan')):.0%})  "
        f"探索の上乗せ {row.get('search_gain', float('nan')):.0%}  "
        f"説明分散 {row.get('explained_variance', float('nan')):+.3f}"
    )


def save_checkpoint(path: Path, net, args, iteration: int, win_rates: dict) -> None:
    torch.save(
        {"model": net.state_dict(), "config": vars(args), "iteration": iteration, "win_rates": win_rates},
        path,
    )


def dump_games(run_dir: Path, iteration: int, records, episodes, args) -> None:
    selected = []
    for name in args.benchmarks:
        selected.extend(records.get(name, [])[:2])
    selected.extend(ep.to_record(args.size, "az(self)", "az(self)") for ep in episodes[:2])
    if selected:
        write_html(
            selected, run_dir / "games" / f"iter{iteration:04d}.html", title=f"exp008 iter {iteration}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
