"""ターミナル上での盤面表示。

依存なしで動くので、学習ループの途中経過をそのまま眺めるのに使える。
"""

from __future__ import annotations

import sys
import time

from .board import BLACK, PASS, WHITE, Board, square_name

BLACK_DISC = "●"
WHITE_DISC = "○"
EMPTY_CELL = "·"
LEGAL_CELL = "+"

_RESET = "\033[0m"
_DIM = "\033[2m"
_YELLOW = "\033[33m"
_GREEN = "\033[32m"


def _color(text: str, code: str, enabled: bool) -> str:
    return f"{code}{text}{_RESET}" if enabled else text


def render_text(
    board: Board,
    *,
    last_move: int | None = None,
    show_legal: bool = True,
    color: bool | None = None,
    header: str | None = None,
) -> str:
    """盤面を文字列にする。

    show_legal=True なら手番側の合法手を '+' で表示し、
    last_move を渡すとその位置を強調する。
    """
    if color is None:
        color = sys.stdout.isatty()

    size = board.size
    legal = board.legal_mask if show_legal else 0
    black_bits, white_bits = board.black, board.white

    lines: list[str] = []
    if header:
        lines.append(header)
    lines.append("   " + " ".join(chr(ord("a") + c) for c in range(size)))

    for row in range(size):
        cells = []
        for col in range(size):
            sq = row * size + col
            bit = 1 << sq
            if black_bits & bit:
                cell = BLACK_DISC
            elif white_bits & bit:
                cell = WHITE_DISC
            elif legal & bit:
                cell = _color(LEGAL_CELL, _GREEN, color)
            else:
                cell = _color(EMPTY_CELL, _DIM, color)
            if sq == last_move:
                cell = _color(cell, _YELLOW, color)
            cells.append(cell)
        lines.append(f"{row + 1:2d} " + " ".join(cells))

    black_count, white_count = board.counts
    lines.append(f"   {BLACK_DISC} 黒 {black_count}  -  {white_count} 白 {WHITE_DISC}")

    if board.is_terminal:
        winner = board.winner()
        verdict = {BLACK: "黒の勝ち", WHITE: "白の勝ち"}.get(winner, "引き分け")
        lines.append(f"   終局: {verdict}")
    else:
        turn = f"{BLACK_DISC} 黒" if board.player == BLACK else f"{WHITE_DISC} 白"
        note = "" if board.has_moves else "  (打てる手なし → パス)"
        lines.append(f"   手番: {turn}{note}")

    return "\n".join(lines)


def print_board(board: Board, **kwargs) -> None:
    print(render_text(board, **kwargs))


class TerminalWatcher:
    """play_game の on_step に渡して、対局をターミナルで観戦するためのフック。

        watcher = TerminalWatcher(delay=0.3)
        play_game(black, white, on_step=watcher)
    """

    def __init__(self, delay: float = 0.3, clear: bool = True, title: str = "") -> None:
        self.delay = delay
        self.clear = clear
        self.title = title
        self._first = True

    def __call__(self, board: Board, move: int, ply: int) -> None:
        if self.clear:
            # 画面クリア + カーソルを左上へ
            sys.stdout.write("\033[2J\033[H" if self._first else "\033[H")
        self._first = False
        header = f"{self.title}  第{ply}手: {square_name(move, board.size)}"
        if move == PASS:
            header = f"{self.title}  第{ply}手: パス"
        print(render_text(board, last_move=None if move == PASS else move, header=header))
        sys.stdout.flush()
        if self.delay:
            time.sleep(self.delay)
