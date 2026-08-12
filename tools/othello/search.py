"""ベンチマーク用の高速アルファベータ探索。

`MinimaxAgent` は Board オブジェクトを毎回生成し、評価もビット走査ループなので
深く読めない（depth6 で 66ms/手）。ここではビットボードを直接扱い、次のことをする。

    - 置換表（同じ局面の再計算を省く）
    - 反復深化（浅い読みの結果で手を並べ替えると枝刈りが効く）
    - 着手の並べ替え（置換表の手 → 位置価値。ルート付近では相手の着手可能数も見る）
    - 終盤完全読み（空きマスが少なくなったら最後まで読んで勝敗を確定させる）
    - 評価関数を8バイトのテーブル引きにして、ビット走査ループを排除

学習には使わない。あくまで強化学習エージェントを測るための物差し。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from .board import DEFAULT_SIZE, PASS, _flip_mask, _legal_mask, geometry

#: 勝敗が確定したときのスコア（通常の評価値より十分大きく取る）
WIN_SCORE = 1 << 20

# 評価の重み（オセロの定石的な配分。中盤は着手可能数、終盤は石数が効く）
W_POSITION = 2.0
W_MOBILITY = 15.0
W_FRONTIER = -3.0


@dataclass
class SearchStats:
    nodes: int = 0
    tt_hits: int = 0
    depth_reached: int = 0
    exact_endgame: bool = False


@lru_cache(maxsize=None)
def _weights(size: int) -> tuple[int, ...]:
    """マスの位置価値。隅が高く、隅の隣は負。"""
    last = size - 1
    values = []
    for row in range(size):
        for col in range(size):
            near = (min(row, last - row), min(col, last - col))
            if near == (0, 0):
                value = 120
            elif near == (1, 1):
                value = -40
            elif 0 in near and 1 in near:
                value = -20
            elif 0 in near:
                value = 15 if 2 in near else 10
            elif 1 in near:
                value = -5
            else:
                value = 3
            values.append(value)
    return tuple(values)


@lru_cache(maxsize=None)
def _weight_tables(size: int) -> tuple[tuple[int, ...], ...]:
    """バイト単位で位置価値を合計できるテーブル。

    ビットボードを8bitずつ切り出して引くので、64回のビット走査が8回の
    テーブル引きになる。size=8 のときだけ使う。
    """
    weights = _weights(size)
    tables = []
    for chunk in range(size * size // 8):
        table = []
        for byte in range(256):
            total = 0
            for bit in range(8):
                if byte >> bit & 1:
                    total += weights[chunk * 8 + bit]
            table.append(total)
        tables.append(tuple(table))
    return tuple(tables)


def _positional(bits: int, size: int) -> int:
    total = 0
    for table in _weight_tables(size):
        total += table[bits & 0xFF]
        bits >>= 8
    return total


@lru_cache(maxsize=None)
def _neighbor_shifts(size: int) -> tuple[tuple[int, int], ...]:
    return geometry(size).dirs


@lru_cache(maxsize=None)
def _full(size: int) -> int:
    return geometry(size).full


def _neighbors(bits: int, size: int) -> int:
    """石の周囲8マスの集合。"""
    out = 0
    for shift, mask in _neighbor_shifts(size):
        out |= (bits << shift if shift > 0 else bits >> -shift) & mask
    return out


def evaluate(own: int, opp: int, size: int = DEFAULT_SIZE) -> float:
    """手番側から見た評価値。

    中盤は着手可能数と位置価値、終盤に近づくほど石数を重視する。
    葉で最も多く呼ばれるので、ビット演算の回数を抑えてある。
    """
    empty = _full(size) & ~(own | opp)
    empties = empty.bit_count()

    own_moves = _legal_mask(own, opp, size).bit_count()
    opp_moves = _legal_mask(opp, own, size).bit_count()
    if own_moves == 0 and opp_moves == 0:      # 終局
        diff = own.bit_count() - opp.bit_count()
        return WIN_SCORE * (1 if diff > 0 else -1 if diff < 0 else 0)

    score = W_POSITION * (_positional(own, size) - _positional(opp, size))
    score += W_MOBILITY * (own_moves - opp_moves)

    # 開放度（空きマスに接している石は裏返されやすい）。少ないほど良い
    border = _neighbors(empty, size)
    score += W_FRONTIER * ((own & border).bit_count() - (opp & border).bit_count())

    # 終盤は石数の比重を上げる
    if empties < 16:
        score += (16 - empties) * 2.0 * (own.bit_count() - opp.bit_count())
    return score


def _moves_from_mask(mask: int) -> list[int]:
    moves = []
    while mask:
        low = mask & -mask
        moves.append(low.bit_length() - 1)
        mask ^= low
    return moves


def _ordered_moves(
    own: int,
    opp: int,
    size: int,
    best_first: int = -1,
    mobility_ordering: bool = False,
    mask: int | None = None,
) -> list[int]:
    """枝刈りが効きやすい順に着手を並べる。

    置換表の手 → 位置価値の高い手。ルート付近では「相手の着手可能数が少なく
    なる手」も見る（並べ替えの質は上がるが、1手ごとに合法手生成が要るので
    深いノードでは割に合わない）。
    """
    moves = _moves_from_mask(_legal_mask(own, opp, size) if mask is None else mask)
    if len(moves) <= 1:
        return moves

    weights = _weights(size)
    if not mobility_ordering:
        if best_first >= 0:
            moves.sort(key=lambda sq: (sq != best_first, -weights[sq]))
        else:
            moves.sort(key=lambda sq: -weights[sq])
        return moves

    def key(square: int) -> tuple[int, int, int]:
        if square == best_first:
            return (0, 0, 0)
        move_bit = 1 << square
        flips = _flip_mask(own, opp, move_bit, size)
        opp_moves = _legal_mask(opp & ~flips, own | move_bit | flips, size).bit_count()
        return (1, -weights[square], opp_moves)

    moves.sort(key=key)
    return moves


def _endgame(own: int, opp: int, alpha: int, beta: int, size: int, stats: SearchStats) -> int:
    """終盤完全読み。最後まで読んで石数差を返す（評価関数を使わない）。"""
    stats.nodes += 1
    mask = _legal_mask(own, opp, size)
    if mask == 0:
        if _legal_mask(opp, own, size) == 0:
            return own.bit_count() - opp.bit_count()
        return -_endgame(opp, own, -beta, -alpha, size, stats)

    best = -(1 << 30)
    bits = mask
    while bits:
        low = bits & -bits
        bits ^= low
        flips = _flip_mask(own, opp, low, size)
        value = -_endgame(opp & ~flips, own | low | flips, -beta, -alpha, size, stats)
        if value > best:
            best = value
            if best > alpha:
                alpha = best
                if alpha >= beta:
                    break
    return best


def _negamax(
    own: int,
    opp: int,
    depth: int,
    alpha: float,
    beta: float,
    size: int,
    tt: dict,
    stats: SearchStats,
) -> float:
    stats.nodes += 1
    if depth <= 0:
        return evaluate(own, opp, size)

    key = (own, opp)
    entry = tt.get(key)
    best_move = -1
    if entry is not None:
        stored_depth, stored_value, flag, stored_move = entry
        best_move = stored_move        # 浅い探索の最善手は並べ替えに使える
        if stored_depth >= depth:
            if flag == 0:
                stats.tt_hits += 1
                return stored_value
            if flag == 1 and stored_value > alpha:
                alpha = stored_value
            elif flag == 2 and stored_value < beta:
                beta = stored_value
            if alpha >= beta:
                stats.tt_hits += 1
                return stored_value

    mask = _legal_mask(own, opp, size)
    if mask == 0:
        if _legal_mask(opp, own, size) == 0:      # 終局
            diff = own.bit_count() - opp.bit_count()
            return float(WIN_SCORE * (1 if diff > 0 else -1 if diff < 0 else 0))
        return -_negamax(opp, own, depth, -beta, -alpha, size, tt, stats)

    original_alpha = alpha
    best = -float("inf")
    chosen = -1
    for square in _ordered_moves(own, opp, size, best_move, depth >= 4, mask):
        move_bit = 1 << square
        flips = _flip_mask(own, opp, move_bit, size)
        value = -_negamax(
            opp & ~flips, own | move_bit | flips, depth - 1, -beta, -alpha, size, tt, stats
        )
        if value > best:
            best, chosen = value, square
            if best > alpha:
                alpha = best
                if alpha >= beta:
                    break

    flag = 0 if original_alpha < best < beta else (1 if best >= beta else 2)
    previous = tt.get(key)
    if previous is None or previous[0] <= depth:
        tt[key] = (depth, best, flag, chosen)
    return best


def search(
    own: int,
    opp: int,
    *,
    depth: int = 6,
    size: int = DEFAULT_SIZE,
    endgame_empties: int = 10,
    iterative: bool = True,
    tt: dict | None = None,
) -> tuple[int, float, SearchStats]:
    """(最善手, 評価値, 統計) を返す。合法手が無ければ最善手は PASS。"""
    stats = SearchStats()
    tt = {} if tt is None else tt

    moves = _ordered_moves(own, opp, size, mobility_ordering=True)
    if not moves:
        return PASS, evaluate(own, opp, size), stats
    if len(moves) == 1:
        stats.depth_reached = depth
        return moves[0], 0.0, stats

    # 空きマスが少なければ最後まで読み切る。判定はルートで1回だけ行う
    # (木の内部で判定すると、葉に着くたびに全読みが走って現実的な速度でなくなる)
    empties = size * size - (own | opp).bit_count()
    if empties <= endgame_empties:
        stats.exact_endgame = True
        stats.depth_reached = empties
        best_move, best_value = moves[0], -(1 << 30)
        alpha = -(1 << 30)
        for square in moves:
            move_bit = 1 << square
            flips = _flip_mask(own, opp, move_bit, size)
            value = -_endgame(
                opp & ~flips, own | move_bit | flips, -(1 << 30), -alpha, size, stats
            )
            if value > best_value:
                best_value, best_move = value, square
                alpha = max(alpha, value)
        return best_move, float(best_value), stats

    best_move, best_value = moves[0], -float("inf")
    depths = range(1, depth + 1) if iterative else [depth]
    for current_depth in depths:
        alpha, beta = -float("inf"), float("inf")
        local_best, local_value = -1, -float("inf")
        for square in _ordered_moves(own, opp, size, best_move, mobility_ordering=True):
            move_bit = 1 << square
            flips = _flip_mask(own, opp, move_bit, size)
            value = -_negamax(
                opp & ~flips, own | move_bit | flips,
                current_depth - 1, -beta, -alpha, size, tt, stats,
            )
            if value > local_value:
                local_value, local_best = value, square
                alpha = max(alpha, value)
        best_move, best_value = local_best, local_value
        stats.depth_reached = current_depth
    return best_move, best_value, stats
