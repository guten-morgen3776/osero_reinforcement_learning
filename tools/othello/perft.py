"""perft: 指定深さまでの合法手の並べ方の総数を数える(ルール実装の検証用)。

オセロの perft は公開された既知の値があるので、ルール実装のバグ検出に使える。
数え方の約束: 手番側に合法手が無い場合はパスして同じ深さのまま続け、
両者打てない(終局)ならそのノードを1つの葉として数える。
浅い深さ(<=8)では最短対局が9手なのでパス/終局は発生しない。
"""

from __future__ import annotations

from .board import DEFAULT_SIZE, PASS, Board

#: 8x8標準ルールでの既知の perft 値 (深さ: ノード数)
KNOWN_PERFT_8X8 = {
    1: 4,
    2: 12,
    3: 56,
    4: 244,
    5: 1396,
    6: 8200,
    7: 55092,
    8: 390216,
    9: 3005288,
    10: 24571056,
}


def perft(board: Board, depth: int) -> int:
    if depth == 0:
        return 1
    moves = board.legal_moves()
    if not moves:
        if board.is_terminal:
            return 1
        return perft(board.play(PASS), depth)
    return sum(perft(board.play(move), depth - 1) for move in moves)


def perft_from_start(depth: int, size: int = DEFAULT_SIZE) -> int:
    return perft(Board.initial(size), depth)
