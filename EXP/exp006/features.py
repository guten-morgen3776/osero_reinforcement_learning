"""観測の作り方（exp002 と同じ3プレーン表現）。

    plane 0: 手番側の石 / plane 1: 相手の石 / plane 2: 手番側の合法手

盤面は常に手番側視点なので、黒番・白番でネットを分ける必要はない。
"""

from __future__ import annotations

import numpy as np

import _bootstrap  # noqa: F401
from tools.othello import DRAW, Board

PLANES = 3


def encode(board: Board) -> tuple[np.ndarray, np.ndarray]:
    """(観測(3,N,N) float32, 合法手マスク(N*N,) bool)。"""
    return board.to_planes(), legal_mask(board)


def legal_mask(board: Board) -> np.ndarray:
    mask = np.zeros(board.n_squares, dtype=bool)
    bits = board.legal_mask
    while bits:
        low = bits & -bits
        mask[low.bit_length() - 1] = True
        bits ^= low
    return mask


def outcome_for(player: int, winner: int) -> float:
    """player 視点の勝敗 (+1 / 0 / -1)。"""
    if winner == DRAW:
        return 0.0
    return 1.0 if winner == player else -1.0
