"""履歴つきの観測を作る。

exp002 までは「いまの盤面」1枚だけを見ていた。exp004 では直近 K 手ぶんの
盤面を並べて時系列として扱う。

1フレームあたり4プレーン (すべて **いまの手番プレイヤーから見た** 表現):

    0: 自分の石
    1: 相手の石
    2: その局面に至った着手 (one-hot、最古フレームや初期局面は全0)
    3: 現在の合法手 (最新フレームのみ。それ以外は全0)

プレーン0と1の視点を「各フレーム時点の手番」ではなく「現在の手番」で統一
しているのが要点。そうしないと1手ごとに自分と相手の意味が入れ替わり、
時間方向の畳み込みが交互に反転した信号を見ることになる。

履歴が足りない序盤は、いちばん古いフレームを複製して埋める。
"""

from __future__ import annotations

import numpy as np

import _bootstrap  # noqa: F401
from tools.othello import BLACK, PASS, Board

PLANES = 4
DEFAULT_HISTORY = 8


def _plane(bits: int, size: int) -> np.ndarray:
    plane = np.zeros(size * size, dtype=np.float32)
    while bits:
        low = bits & -bits
        plane[low.bit_length() - 1] = 1.0
        bits ^= low
    return plane.reshape(size, size)


def legal_mask(board: Board) -> np.ndarray:
    """(N*N,) bool の合法手マスク。"""
    mask = np.zeros(board.n_squares, dtype=bool)
    bits = board.legal_mask
    while bits:
        low = bits & -bits
        mask[low.bit_length() - 1] = True
        bits ^= low
    return mask


def encode_history(
    boards: list[Board],
    moves: list[int],
    *,
    history: int = DEFAULT_HISTORY,
) -> tuple[np.ndarray, np.ndarray]:
    """局面列から (観測(K, 4, N, N) float32, 合法手マスク(N*N,) bool) を作る。

    boards: 初手からの局面列(最後が現在の局面)
    moves : boards[i] から boards[i+1] への着手 (len(moves) == len(boards) - 1)
            パス(PASS)も含めてよい
    """
    current = boards[-1]
    size = current.size
    player = current.player

    start = max(0, len(boards) - history)
    window = boards[start:]
    # 各フレームに至った着手 (window[i] を作った手)
    window_moves = [moves[start + i - 1] if start + i - 1 >= 0 else PASS for i in range(len(window))]

    frames = np.zeros((history, PLANES, size, size), dtype=np.float32)
    pad = history - len(window)   # 足りないぶんは最古フレームで埋める
    for i in range(history):
        index = max(0, i - pad)
        board = window[index]
        move = window_moves[index] if index > 0 or start > 0 else PASS

        own = board.black if player == BLACK else board.white
        opp = board.white if player == BLACK else board.black
        frames[i, 0] = _plane(own, size)
        frames[i, 1] = _plane(opp, size)
        if move is not None and move != PASS:
            frames[i, 2].reshape(-1)[move] = 1.0

    mask = legal_mask(current)
    frames[history - 1, 3] = mask.reshape(size, size).astype(np.float32)
    return frames, mask


class HistoryTracker:
    """1対局ぶんの局面列を保持して、観測を作れるようにする。

    自己対戦でも評価対局でも同じものを使うので、学習時と評価時で観測が
    ずれない(test_exp004 でこの一致を検証している)。
    """

    def __init__(self, board: Board, history: int = DEFAULT_HISTORY) -> None:
        self.history = history
        self.boards = [board]
        self.moves: list[int] = []
        self.resyncs = 0        # 履歴をたどれず作り直した回数(0であってほしい)

    def push(self, move: int) -> Board:
        """着手を進めて新しい局面を返す。"""
        board = self.boards[-1].play(move)
        self.moves.append(move)
        self.boards.append(board)
        return board

    def sync(self, board: Board) -> None:
        """外から渡された局面まで履歴を進める。

        評価対局では自分の手番の局面しか見えない。自分の手は push 済みなので、
        差分は「相手の着手」と「強制パス」だけ。それを1〜2手ぶんたどって埋める。
        たどれなかった場合は履歴を捨ててその局面から作り直す(resyncs で数える)。
        """
        if board == self.board:
            return

        for _ in range(2):
            if not self.board.has_moves and not self.board.is_terminal:
                self.push(PASS)          # 自分が打てないときの強制パス
                if board == self.board:
                    return
            for move in self.board.legal_moves():
                nxt = self.board.play(move)
                if nxt == board:         # 相手の1手でたどり着いた
                    self.push(move)
                    return
                if not nxt.has_moves and not nxt.is_terminal and nxt.play(PASS) == board:
                    self.push(move)      # 相手の手 + こちらのパス
                    self.push(PASS)
                    return
            break

        self.resyncs += 1
        self.boards = [board]
        self.moves = []

    @property
    def board(self) -> Board:
        return self.boards[-1]

    def observation(self) -> tuple[np.ndarray, np.ndarray]:
        return encode_history(self.boards, self.moves, history=self.history)


def encode(board: Board, history: int = DEFAULT_HISTORY) -> tuple[np.ndarray, np.ndarray]:
    """履歴なしで1局面だけから観測を作る(テストや単発の評価用)。"""
    return encode_history([board], [], history=history)
