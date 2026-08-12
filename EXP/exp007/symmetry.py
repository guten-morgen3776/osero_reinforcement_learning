"""盤面の8対称（二面体群D4）によるデータ拡張。

オセロのルールは回転90度×4 と 左右反転の組み合わせ(計8通り)に対して不変。
つまり、ある局面で良い手は、盤を回した局面では対応する位置の手が同じだけ良い。
1手ぶんの経験を8通りに増やせるので、実質8倍のデータになる。

マス番号 sq = row * size + col。各変換は2つの配列で表す:

    gather[i] = 変換後の盤のマス i に来る、変換前のマス番号
                → 変換後の配列は  new = old[gather]
    action[a] = 変換前のマス a が、変換後にどのマスへ行くか
                → gather の逆置換

ネットワークは等変(equivariant)ではないので、**変換したサンプルの
log π や V は元の値と同じにならない**。PPOの重要度比を壊さないために、
拡張後のサンプルについては行動方策で計算し直す必要がある(ppo.make_batch)。
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

#: 変換の名前(gather を作る順序と対応)
SYMMETRY_NAMES = (
    "identity", "rot90", "rot180", "rot270",
    "flip", "flip_rot90", "flip_rot180", "flip_rot270",
)


@lru_cache(maxsize=None)
def symmetries(size: int = 8) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """(gather, action_perm) を8通り返す。"""
    index = np.arange(size * size).reshape(size, size)
    ops = []
    for flipped in (False, True):
        base = np.fliplr(index) if flipped else index
        for k in range(4):
            gather = np.rot90(base, k).ravel().copy()
            ops.append((gather, np.argsort(gather).astype(np.int64)))
    return tuple(ops)


def transform_planes(planes: np.ndarray, gather: np.ndarray) -> np.ndarray:
    """(C, N, N) の観測を変換する。"""
    channels = planes.shape[0]
    return planes.reshape(channels, -1)[:, gather].reshape(planes.shape)


def transform_flat(values: np.ndarray, gather: np.ndarray) -> np.ndarray:
    """(N*N,) のマスク等を変換する。"""
    return values[..., gather]


def transform_bitboard(bits: int, action_perm: np.ndarray) -> int:
    """ビットボードを変換する(テスト・検証用)。"""
    out = 0
    while bits:
        low = bits & -bits
        out |= 1 << int(action_perm[low.bit_length() - 1])
        bits ^= low
    return out


def augment_arrays(
    obs: np.ndarray,
    actions: np.ndarray,
    masks: np.ndarray,
    indices: list[int],
    size: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """観測・行動・マスクを指定した変換で拡張して連結する。

    戻り値の並びは [変換0の全サンプル, 変換1の全サンプル, ...]。
    アドバンテージ等のスカラー値は、同じ順序で np.tile すれば対応が取れる。
    """
    ops = symmetries(size)
    obs_out, action_out, mask_out = [], [], []
    for i in indices:
        gather, perm = ops[i]
        obs_out.append(obs.reshape(len(obs), obs.shape[1], -1)[:, :, gather].reshape(obs.shape))
        action_out.append(perm[actions])
        mask_out.append(masks[:, gather])
    return (
        np.concatenate(obs_out),
        np.concatenate(action_out),
        np.concatenate(mask_out),
    )
