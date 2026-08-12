"""コマンドラインからオセロを動かすためのエントリポイント。

    python -m tools.othello.cli play --black random --white greedy --games 5 --html games.html
    python -m tools.othello.cli human --agent minimax3
    python -m tools.othello.cli bench --games 200
    python -m tools.othello.cli perft --depth 6
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .agents import AGENT_FACTORIES, HumanAgent, make_agent
from .board import BLACK, DEFAULT_SIZE, WHITE, Board
from .game import play_game, play_match, save_records
from .perft import KNOWN_PERFT_8X8, perft_from_start
from .render import TerminalWatcher, render_text
from .viewer import write_html

AGENT_HELP = f"エージェント名 ({', '.join(sorted(AGENT_FACTORIES))})"


def cmd_play(args: argparse.Namespace) -> int:
    black = make_agent(args.black, seed=args.seed)
    white = make_agent(args.white, seed=None if args.seed is None else args.seed + 1)

    watcher = TerminalWatcher(delay=args.delay) if args.watch else None
    started = time.perf_counter()
    match = play_match(
        black,
        white,
        games=args.games,
        size=args.size,
        swap_colors=args.swap_colors,
        on_step=watcher,
        on_game=None if args.quiet else _print_game,
    )
    elapsed = time.perf_counter() - started

    print()
    print(match.summary())
    print(f"所要時間 {elapsed:.2f}秒 ({args.games / max(elapsed, 1e-9):.1f} 局/秒)")

    if args.records:
        path = save_records(match.records, args.records)
        print(f"棋譜を保存しました: {path}")
    if args.html:
        title = f"{match.name_a} vs {match.name_b} ({args.size}x{args.size})"
        path = write_html(match.records, args.html, title=title, open_browser=args.open)
        print(f"ビューアを書き出しました: {path.resolve()}")
        if not args.open:
            print(f"  ブラウザで開く: open {path}")
    return 0


def _print_game(record, index: int) -> None:
    print(f"[{index + 1:3d}] {record.summary()}")


def cmd_human(args: argparse.Namespace) -> int:
    opponent = make_agent(args.agent, seed=args.seed)
    human = HumanAgent()
    human_is_black = args.color == "black"
    black, white = (human, opponent) if human_is_black else (opponent, human)

    print(f"あなた: {'●黒' if human_is_black else '○白'} / 相手: {opponent.name}")
    print("着手は d3 のように入力してください (Ctrl-C で終了)\n")
    print(render_text(Board.initial(args.size)))

    def show(board: Board, move: int, ply: int) -> None:
        print()
        print(render_text(board, last_move=None if move < 0 else move))

    record = play_game(black, white, size=args.size, on_step=show)
    print()
    print(record.summary())
    human_color = BLACK if human_is_black else WHITE
    verdict = {1.0: "あなたの勝ち！", 0.0: "引き分け", -1.0: "あなたの負け"}
    print(verdict[record.final_board().result_for(human_color)])

    if args.html:
        path = write_html(record, args.html, title="人間 vs " + opponent.name)
        print(f"ビューアを書き出しました: {path.resolve()}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    black = make_agent(args.agent, seed=0)
    white = make_agent(args.agent, seed=1)
    started = time.perf_counter()
    total_moves = 0
    for _ in range(args.games):
        record = play_game(black, white, size=args.size)
        total_moves += len(record.moves)
    elapsed = time.perf_counter() - started
    print(
        f"{args.agent} 同士 {args.games}局 / {args.size}x{args.size}: "
        f"{elapsed:.2f}秒  "
        f"{args.games / elapsed:.1f} 局/秒  "
        f"{total_moves / elapsed:,.0f} 手/秒"
    )
    return 0


def cmd_perft(args: argparse.Namespace) -> int:
    ok = True
    for depth in range(1, args.depth + 1):
        started = time.perf_counter()
        nodes = perft_from_start(depth, size=args.size)
        elapsed = time.perf_counter() - started
        expected = KNOWN_PERFT_8X8.get(depth) if args.size == DEFAULT_SIZE else None
        mark = ""
        if expected is not None:
            mark = "  OK" if nodes == expected else f"  NG (期待値 {expected:,})"
            ok = ok and nodes == expected
        print(f"depth {depth}: {nodes:>12,} nodes  {elapsed:7.3f}秒{mark}")
    return 0 if ok else 1


def cmd_show(args: argparse.Namespace) -> int:
    """棋譜ファイル(JSONL)からHTMLビューアを作り直す。"""
    from .game import load_records

    records = load_records(args.records)
    path = write_html(records, args.html, title=args.title, open_browser=args.open)
    print(f"{len(records)}局を書き出しました: {path.resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="othello", description="オセロの対局と可視化"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("play", help="エージェント同士を対戦させる")
    p.add_argument("--black", default="random", help=AGENT_HELP)
    p.add_argument("--white", default="random", help=AGENT_HELP)
    p.add_argument("--games", type=int, default=1, help="対局数")
    p.add_argument("--size", type=int, default=DEFAULT_SIZE, help="盤面サイズ(偶数)")
    p.add_argument("--seed", type=int, default=None, help="乱数シード")
    p.add_argument("--html", type=Path, default=None, help="HTMLビューアの出力先")
    p.add_argument("--records", type=Path, default=None, help="棋譜(JSONL)の出力先")
    p.add_argument("--open", action="store_true", help="出力したHTMLをブラウザで開く")
    p.add_argument("--watch", action="store_true", help="ターミナルで1手ずつ観戦する")
    p.add_argument("--delay", type=float, default=0.3, help="--watch時の1手あたりの待ち秒数")
    p.add_argument("--quiet", action="store_true", help="1局ごとの結果を表示しない")
    p.add_argument(
        "--no-swap-colors",
        dest="swap_colors",
        action="store_false",
        help="先後を入れ替えない",
    )
    p.set_defaults(func=cmd_play, swap_colors=True)

    p = sub.add_parser("human", help="ターミナルで自分が対局する")
    p.add_argument("--agent", default="minimax2", help=AGENT_HELP)
    p.add_argument("--color", choices=["black", "white"], default="black", help="自分の手番")
    p.add_argument("--size", type=int, default=DEFAULT_SIZE)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--html", type=Path, default=None, help="対局後にHTMLを書き出す")
    p.set_defaults(func=cmd_human)

    p = sub.add_parser("bench", help="対局速度を測る")
    p.add_argument("--agent", default="random", help=AGENT_HELP)
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--size", type=int, default=DEFAULT_SIZE)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("perft", help="ルール実装を既知のperft値で検証する")
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--size", type=int, default=DEFAULT_SIZE)
    p.set_defaults(func=cmd_perft)

    p = sub.add_parser("show", help="保存した棋譜からHTMLビューアを作る")
    p.add_argument("records", type=Path, help="棋譜(JSONL)")
    p.add_argument("--html", type=Path, default=Path("games.html"))
    p.add_argument("--title", default="オセロ 棋譜ビューア")
    p.add_argument("--open", action="store_true")
    p.set_defaults(func=cmd_show)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
