"""オセロ(リバーシ)のルールエンジン。

ビットボード表現を使い、Python標準機能だけで動く。
盤面サイズは可変(4以上の偶数)で、標準は8x8。
Pythonのintは多倍長なので、size>8でもそのまま動作する。

石の表現:
    BLACK = +1, WHITE = -1, 空きマス = 0
マスの番号:
    sq = row * size + col  (row=0 が最上段, col=0 が最左列)
    表記は "d3" のような棋譜形式 (列=a..h, 行=1..8)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

BLACK = 1
WHITE = -1
DRAW = 0
EMPTY = 0

#: パスを表す着手。合法手が無いときのみ Board.play(PASS) で使う。
PASS = -1

DEFAULT_SIZE = 8


# --------------------------------------------------------------------------
# 盤面ジオメトリ (サイズごとに一度だけ計算してキャッシュする)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Geometry:
    """盤サイズごとのビット演算用の定数。"""

    size: int
    full: int
    #: (シフト量, 移動先として許されるマスのマスク) の8方向ぶん
    dirs: tuple[tuple[int, int], ...]


@lru_cache(maxsize=None)
def geometry(size: int = DEFAULT_SIZE) -> Geometry:
    if size < 4 or size % 2 != 0:
        raise ValueError(f"盤面サイズは4以上の偶数である必要があります: {size}")

    full = (1 << (size * size)) - 1
    left_col = 0
    right_col = 0
    for r in range(size):
        left_col |= 1 << (r * size)
        right_col |= 1 << (r * size + size - 1)

    # シフトで隣の行に回り込むのを防ぐため、移動先のマスを制限する。
    #   右向き(col+1)に動くとき、移動先が左端列になることはあり得ない
    #   左向き(col-1)に動くとき、移動先が右端列になることはあり得ない
    no_wrap_right = full & ~left_col
    no_wrap_left = full & ~right_col
    dirs = (
        (1, no_wrap_right),           # →
        (-1, no_wrap_left),           # ←
        (size, full),                 # ↓
        (-size, full),                # ↑
        (size + 1, no_wrap_right),    # ↘
        (size - 1, no_wrap_left),     # ↙
        (-(size - 1), no_wrap_right), # ↗
        (-(size + 1), no_wrap_left),  # ↖
    )
    return Geometry(size=size, full=full, dirs=dirs)


def _shift(bits: int, amount: int) -> int:
    return bits << amount if amount > 0 else bits >> -amount


@lru_cache(maxsize=1 << 17)
def _legal_mask(own: int, opp: int, size: int) -> int:
    """手番側(own)の合法手をビットマスクで返す。"""
    g = geometry(size)
    empty = g.full & ~(own | opp)
    moves = 0
    for shift, mask in g.dirs:
        # 自分の石から相手の石が連続している範囲を伸ばしていき(dumb7fill)、
        # その先が空きマスなら着手可能。
        line = _shift(own, shift) & mask & opp
        for _ in range(size - 3):
            line |= _shift(line, shift) & mask & opp
        moves |= _shift(line, shift) & mask & empty
    return moves


@lru_cache(maxsize=1 << 17)
def _flip_mask(own: int, opp: int, move_bit: int, size: int) -> int:
    """move_bit に着手したときに裏返る石をビットマスクで返す。"""
    g = geometry(size)
    flips = 0
    for shift, mask in g.dirs:
        line = 0
        cur = _shift(move_bit, shift) & mask
        while cur & opp:
            line |= cur
            cur = _shift(cur, shift) & mask
        if cur & own:  # 相手の石の並びを自分の石で挟めた
            flips |= line
    return flips


def bits_to_squares(bits: int) -> list[int]:
    """ビットマスクを立っているビットのマス番号リストに変換する。"""
    out = []
    while bits:
        low = bits & -bits
        out.append(low.bit_length() - 1)
        bits ^= low
    return out


# --------------------------------------------------------------------------
# 棋譜表記
# --------------------------------------------------------------------------


def square_name(square: int, size: int = DEFAULT_SIZE) -> str:
    """マス番号を "d3" 形式に変換する。PASS は "pass"。"""
    if square == PASS:
        return "pass"
    row, col = divmod(square, size)
    return f"{chr(ord('a') + col)}{row + 1}"


def parse_square(name: str, size: int = DEFAULT_SIZE) -> int:
    """"d3" 形式(大文字小文字どちらでも可)をマス番号に変換する。"""
    text = name.strip().lower()
    if text in ("pass", "ps", "--"):
        return PASS
    if len(text) < 2 or not text[0].isalpha() or not text[1:].isdigit():
        raise ValueError(f"着手の表記が不正です: {name!r}")
    col = ord(text[0]) - ord("a")
    row = int(text[1:]) - 1
    if not (0 <= col < size and 0 <= row < size):
        raise ValueError(f"盤外の着手です: {name!r}")
    return row * size + col


# --------------------------------------------------------------------------
# 盤面
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Board:
    """イミュータブルなオセロの局面。

    black / white は石の配置を表すビットマスク、player は手番(BLACK/WHITE)。
    frozen なので play() は常に新しい Board を返す。intのコピーは安価なため、
    MCTSのようにたくさん局面を持ち回る用途でもそのまま使える。
    """

    black: int
    white: int
    player: int = BLACK
    size: int = DEFAULT_SIZE

    # -- 生成 --------------------------------------------------------------

    @classmethod
    def initial(cls, size: int = DEFAULT_SIZE) -> "Board":
        """初期配置(中央4石)の局面を返す。手番は黒。"""
        geometry(size)  # サイズの妥当性チェック
        half = size // 2

        def bit(row: int, col: int) -> int:
            return 1 << (row * size + col)

        black = bit(half - 1, half) | bit(half, half - 1)
        white = bit(half - 1, half - 1) | bit(half, half)
        return cls(black=black, white=white, player=BLACK, size=size)

    @classmethod
    def from_text(cls, text: str, player: int = BLACK) -> "Board":
        """テキストから局面を作る(テスト・デバッグ用)。

        '.'/'-'/' ' が空きマス、'b'/'B'/'X'/'*' が黒、'w'/'W'/'O'/'o' が白。
        空白行と行頭行末の空白は無視する。
        """
        rows = [line.strip() for line in text.strip().splitlines()]
        rows = [row.replace(" ", "") for row in rows if row]
        size = len(rows)
        black = white = 0
        for r, row in enumerate(rows):
            if len(row) != size:
                raise ValueError(f"{r + 1}行目の長さが盤面サイズ{size}と一致しません")
            for c, ch in enumerate(row):
                if ch in "bBX*":
                    black |= 1 << (r * size + c)
                elif ch in "wWOo":
                    white |= 1 << (r * size + c)
                elif ch not in ".-_":
                    raise ValueError(f"不明な文字です: {ch!r}")
        return cls(black=black, white=white, player=player, size=size)

    # -- 基本情報 ----------------------------------------------------------

    @property
    def own_opp(self) -> tuple[int, int]:
        """(手番側の石, 相手側の石) を返す。"""
        if self.player == BLACK:
            return self.black, self.white
        return self.white, self.black

    @property
    def key(self) -> tuple[int, int, int]:
        """局面を一意に表すハッシュ可能なキー。"""
        return (self.black, self.white, self.player)

    @property
    def n_squares(self) -> int:
        return self.size * self.size

    @property
    def counts(self) -> tuple[int, int]:
        """(黒石数, 白石数)。"""
        return self.black.bit_count(), self.white.bit_count()

    @property
    def n_discs(self) -> int:
        return self.black.bit_count() + self.white.bit_count()

    @property
    def move_number(self) -> int:
        """初期配置からの着手数(パスは含まない)。"""
        return self.n_discs - 4

    # -- 合法手 ------------------------------------------------------------

    @property
    def legal_mask(self) -> int:
        own, opp = self.own_opp
        return _legal_mask(own, opp, self.size)

    def legal_moves(self) -> list[int]:
        """手番側の合法手(マス番号)の昇順リスト。無ければ空リスト。"""
        return bits_to_squares(self.legal_mask)

    @property
    def has_moves(self) -> bool:
        return self.legal_mask != 0

    def is_legal(self, square: int) -> bool:
        if square == PASS:
            return not self.has_moves and not self.is_terminal
        if not (0 <= square < self.n_squares):
            return False
        return bool(self.legal_mask >> square & 1)

    @property
    def is_terminal(self) -> bool:
        """両者とも打てなければ終局。"""
        if self.legal_mask:
            return False
        own, opp = self.own_opp
        return _legal_mask(opp, own, self.size) == 0

    # -- 着手 --------------------------------------------------------------

    def play(self, square: int) -> "Board":
        """着手して次の局面を返す。square=PASS はパス。"""
        if square == PASS:
            if self.has_moves:
                raise ValueError("合法手があるためパスできません")
            return Board(self.black, self.white, -self.player, self.size)

        if not self.is_legal(square):
            raise ValueError(
                f"非合法手です: {square_name(square, self.size)} "
                f"(手番={'黒' if self.player == BLACK else '白'})"
            )

        own, opp = self.own_opp
        move_bit = 1 << square
        flips = _flip_mask(own, opp, move_bit, self.size)
        own |= move_bit | flips
        opp &= ~flips
        if self.player == BLACK:
            return Board(own, opp, WHITE, self.size)
        return Board(opp, own, BLACK, self.size)

    def flips(self, square: int) -> list[int]:
        """その着手で裏返る石のマス番号。打てない手なら空リスト。"""
        if square == PASS or (self.black | self.white) >> square & 1:
            return []
        own, opp = self.own_opp
        return bits_to_squares(_flip_mask(own, opp, 1 << square, self.size))

    def pass_if_needed(self) -> "Board":
        """打てないときだけパスした局面を返す(終局していれば自分自身)。"""
        if self.has_moves or self.is_terminal:
            return self
        return self.play(PASS)

    # -- 結果 --------------------------------------------------------------

    def winner(self) -> int:
        """BLACK / WHITE / DRAW。終局していなくても石数で判定する。"""
        black, white = self.counts
        if black > white:
            return BLACK
        if white > black:
            return WHITE
        return DRAW

    def result_for(self, player: int) -> float:
        """player 視点の勝敗を +1 / 0 / -1 で返す(強化学習の報酬用)。"""
        winner = self.winner()
        if winner == DRAW:
            return 0.0
        return 1.0 if winner == player else -1.0

    def disc_diff(self, player: int = BLACK) -> int:
        black, white = self.counts
        return (black - white) if player == BLACK else (white - black)

    # -- ニューラルネット入力 ----------------------------------------------

    def to_array(self) -> np.ndarray:
        """(size, size) の int8 配列。黒=+1, 白=-1, 空=0。"""
        arr = np.zeros(self.n_squares, dtype=np.int8)
        for sq in bits_to_squares(self.black):
            arr[sq] = BLACK
        for sq in bits_to_squares(self.white):
            arr[sq] = WHITE
        return arr.reshape(self.size, self.size)

    def to_planes(self) -> np.ndarray:
        """(3, size, size) の float32 配列。手番側から見た正規化表現。

        plane 0: 手番側の石
        plane 1: 相手側の石
        plane 2: 手番側の合法手
        """
        own, opp = self.own_opp
        planes = np.zeros((3, self.n_squares), dtype=np.float32)
        for i, bits in enumerate((own, opp, self.legal_mask)):
            for sq in bits_to_squares(bits):
                planes[i, sq] = 1.0
        return planes.reshape(3, self.size, self.size)

    # -- 表示 --------------------------------------------------------------

    def to_text(self) -> str:
        """from_text で読み戻せる簡易テキスト表現。"""
        arr = self.to_array()
        chars = {BLACK: "b", WHITE: "w", EMPTY: "."}
        return "\n".join("".join(chars[int(v)] for v in row) for row in arr)

    def __str__(self) -> str:  # pragma: no cover - 表示用
        from .render import render_text

        return render_text(self)

    def __repr__(self) -> str:  # pragma: no cover - 表示用
        black, white = self.counts
        turn = "黒" if self.player == BLACK else "白"
        return f"<Board {self.size}x{self.size} 黒{black}-白{white} 手番={turn}>"
