"""exp003 のテスト（対称データ拡張を重点的に）。

    python EXP/exp003/test_exp003.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import _bootstrap  # noqa: F401,E402
from net import PolicyValueNet, masked_distribution  # noqa: E402
from ppo import PPO, make_batch  # noqa: E402
from selfplay import SnapshotPool, encode, run_selfplay  # noqa: E402
from symmetry import (  # noqa: E402
    SYMMETRY_NAMES,
    augment_arrays,
    symmetries,
    transform_bitboard,
    transform_flat,
    transform_planes,
)
from tools.othello import BLACK, Board  # noqa: E402


def _net(size: int = 8) -> PolicyValueNet:
    torch.manual_seed(0)
    return PolicyValueNet(size=size, channels=8, blocks=1)


def _random_board(seed: int = 0, plies: int = 12, size: int = 8) -> Board:
    rng = random.Random(seed)
    board = Board.initial(size)
    for _ in range(plies):
        board = board.pass_if_needed()
        if board.is_terminal:
            break
        board = board.play(rng.choice(board.legal_moves()))
    return board


# --- 変換そのものの性質 ---------------------------------------------------


def test_eight_distinct_symmetries():
    ops = symmetries(8)
    assert len(ops) == len(SYMMETRY_NAMES) == 8
    seen = {tuple(gather.tolist()) for gather, _ in ops}
    assert len(seen) == 8, "8通りの変換が重複している"
    gather0, perm0 = ops[0]
    assert np.array_equal(gather0, np.arange(64)), "先頭は identity のはず"
    assert np.array_equal(perm0, np.arange(64))


def test_gather_and_perm_are_inverse():
    for gather, perm in symmetries(8):
        assert np.array_equal(gather[perm], np.arange(64))
        assert np.array_equal(perm[gather], np.arange(64))


def test_transform_preserves_othello_rules():
    """変換した盤面は、オセロのルール上も正しく対応していること。

    盤を回した局面の合法手が、元の合法手を回したものと一致するか。
    ここが合っていなければ、データ拡張は嘘のデータを教えていることになる。
    """
    for seed in range(6):
        board = _random_board(seed)
        obs, mask = encode(board)
        for name, (gather, perm) in zip(SYMMETRY_NAMES, symmetries(board.size)):
            moved = Board(
                black=transform_bitboard(board.black, perm),
                white=transform_bitboard(board.white, perm),
                player=board.player,
                size=board.size,
            )
            # 石の数は変わらない
            assert moved.counts == board.counts, name
            # 変換した観測 == 変換後の盤面の観測
            assert np.array_equal(transform_planes(obs, gather), moved.to_planes()), name
            # 合法手も対応している
            _, moved_mask = encode(moved)
            assert np.array_equal(transform_flat(mask, gather), moved_mask), name
            # 各合法手について、裏返る石まで対応している
            for square in board.legal_moves():
                flipped = sorted(int(perm[sq]) for sq in board.flips(square))
                assert sorted(moved.flips(int(perm[square]))) == flipped, name


def test_transform_maps_corners_to_corners():
    """隅は隅へ、X打ちはX打ちへ移る(位置の意味が保たれる)。"""
    corners = {0, 7, 56, 63}
    x_squares = {9, 14, 49, 54}
    for _, perm in symmetries(8):
        assert {int(perm[c]) for c in corners} == corners
        assert {int(perm[x]) for x in x_squares} == x_squares


def test_augment_arrays_shapes_and_identity():
    board = _random_board(1)
    obs, mask = encode(board)
    action = board.legal_moves()[0]

    obs_b = np.stack([obs, obs])
    mask_b = np.stack([mask, mask])
    act_b = np.array([action, action])

    aug_obs, aug_act, aug_mask = augment_arrays(obs_b, act_b, mask_b, [0, 1, 2], size=8)
    assert aug_obs.shape == (6, 3, 8, 8) and aug_mask.shape == (6, 64) and aug_act.shape == (6,)
    # 先頭ブロックは identity なのでそのまま
    assert np.array_equal(aug_obs[:2], obs_b)
    assert np.array_equal(aug_act[:2], act_b)
    # どのブロックでも、選んだ行動は合法手のまま
    for i in range(6):
        assert aug_mask[i][aug_act[i]]


# --- バッチ構築 -----------------------------------------------------------


def _episodes(net, n=4):
    return run_selfplay(
        net, n, pool=SnapshotPool(), pool_ratio=0.0,
        generator=torch.Generator().manual_seed(0), rng=random.Random(0),
    )


def test_augmented_batch_is_k_times_larger():
    net = _net()
    episodes = _episodes(net)
    base = make_batch(episodes, gamma=1.0, gae_lambda=0.95)
    for k in (2, 4, 8):
        aug = make_batch(
            episodes, gamma=1.0, gae_lambda=0.95, augment_k=k, net=net,
            rng=np.random.default_rng(0),
        )
        assert len(aug) == len(base) * k, k
        # アドバンテージと収益は対称変換で不変 → そのまま複製されている
        assert torch.allclose(aug.advantages[: len(base)], base.advantages)
        assert torch.allclose(aug.returns[: len(base)], base.returns)
        assert torch.allclose(aug.advantages[len(base) : 2 * len(base)], base.advantages)


def test_identity_block_reproduces_behavior_logps():
    """再計算した log π と V は、identity ブロックでは収集時の値と一致するはず。

    ここがずれていたら、拡張サンプルの重要度比の計算がおかしいということ。
    """
    net = _net()
    episodes = _episodes(net)
    stored_logps = torch.as_tensor(np.concatenate([e.logps for e in episodes]))
    stored_values = torch.as_tensor(np.concatenate([e.values for e in episodes]))

    aug = make_batch(
        episodes, gamma=1.0, gae_lambda=0.95, augment_k=8, net=net, rng=np.random.default_rng(0)
    )
    n = len(stored_logps)
    assert torch.allclose(aug.old_logps[:n], stored_logps, atol=1e-5)
    assert torch.allclose(aug.old_values[:n], stored_values, atol=1e-5)


def test_augmented_logps_differ_from_naive_copy():
    """変換後のlog πは元のlog πと(一般に)違う。単純コピーでは駄目なことの確認。"""
    net = _net()
    episodes = _episodes(net)
    stored = torch.as_tensor(np.concatenate([e.logps for e in episodes]))
    aug = make_batch(
        episodes, gamma=1.0, gae_lambda=0.95, augment_k=8, net=net, rng=np.random.default_rng(0)
    )
    n = len(stored)
    rotated = aug.old_logps[n : 2 * n]
    assert not torch.allclose(rotated, stored, atol=1e-3), "ネットが等変であるはずがない"
    # ただし値としては妥当な範囲(有限で、確率として成立)
    assert torch.isfinite(rotated).all() and (rotated <= 0).all()


def test_augmented_actions_stay_legal():
    net = _net()
    episodes = _episodes(net)
    aug = make_batch(
        episodes, gamma=1.0, gae_lambda=0.95, augment_k=8, net=net, rng=np.random.default_rng(1)
    )
    rows = torch.arange(len(aug))
    assert aug.masks[rows, aug.actions].all(), "拡張後に非合法手が混ざっている"


def test_ppo_update_with_augmented_batch():
    net = _net()
    episodes = _episodes(net)
    aug = make_batch(
        episodes, gamma=1.0, gae_lambda=0.95, augment_k=8, net=net, rng=np.random.default_rng(0)
    )
    ppo = PPO(net, epochs=1, minibatch_size=256, target_kl=None)
    stats = ppo.update(aug, generator=torch.Generator().manual_seed(0))
    assert np.isfinite(stats["policy_loss"]) and np.isfinite(stats["value_loss"])
    assert stats["entropy"] > 0
    # 収集直後は方策が変わっていないので、比は1付近 → KLはほぼ0から始まる
    assert stats["approx_kl"] < 0.05


def test_augment_requires_net():
    net = _net()
    episodes = _episodes(net)
    try:
        make_batch(episodes, augment_k=8)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("net なしで拡張できてはいけない")


def test_augmentation_teaches_symmetry():
    """拡張したデータで学習すると、対称な局面の方策が揃う方向に動く。

    初期局面の4手は対称なので、理想は均等。拡張ありのほうが偏りが小さくなるはず。
    """
    obs, mask = encode(Board.initial())
    obs_t = torch.as_tensor(obs[None])
    mask_t = torch.as_tensor(mask[None])

    def opening_spread(net) -> float:
        with torch.no_grad():
            logits, _ = net(obs_t)
            probs = masked_distribution(logits, mask_t).probs[0].numpy()
        legal = probs[probs > 0]
        return float(legal.max() - legal.min())   # 0に近いほど均等

    spreads = {}
    for k in (1, 8):
        torch.manual_seed(0)
        net = PolicyValueNet(size=8, channels=8, blocks=1)
        episodes = _episodes(net, n=8)
        for _ in range(6):
            batch = make_batch(
                episodes, gamma=1.0, gae_lambda=1.0,
                augment_k=k, net=net if k > 1 else None, rng=np.random.default_rng(0),
            )
            PPO(net, lr=3e-3, epochs=2, minibatch_size=256, target_kl=None).update(
                batch, generator=torch.Generator().manual_seed(0)
            )
        spreads[k] = opening_spread(net)

    assert spreads[8] < spreads[1], f"拡張ありのほうが偏っている: {spreads}"


# --- 発散ガード -----------------------------------------------------------


def test_kl_guard_stops_before_blowing_up():
    """old_logp が極小のサンプル(比が爆発する状況)で、更新を打ち切ること。

    exp003 の最初の実行は、方策が決定的になったあとにこれが起きてNaNで落ちた。
    """
    net = _net()
    episodes = _episodes(net)
    batch = make_batch(episodes, gamma=1.0, gae_lambda=1.0)
    # 収集時の確率が極小だった状況を作る(比 = exp(logp - old_logp) が巨大になる)
    batch.old_logps = torch.full_like(batch.old_logps, -40.0)
    batch.advantages = -torch.ones_like(batch.advantages)   # 負のアドバンテージが危険側

    before = [p.detach().clone() for p in net.parameters()]
    ppo = PPO(net, epochs=4, minibatch_size=64, target_kl=0.03)
    stats = ppo.update(batch, generator=torch.Generator().manual_seed(0))

    assert stats["early_stop"] == 1.0, "打ち切られていない"
    assert stats["updates"] == 0, f"壊れる更新が適用された (updates={stats['updates']})"
    assert all(torch.equal(a, b) for a, b in zip(before, net.parameters()))
    assert all(torch.isfinite(p).all() for p in net.parameters())


def test_params_stay_finite_with_extreme_ratios():
    """比が大きめでも、パラメータがNaN/infにならないこと。"""
    net = _net()
    episodes = _episodes(net)
    batch = make_batch(episodes, gamma=1.0, gae_lambda=1.0)
    batch.old_logps = batch.old_logps - 8.0     # 比 = e^8 程度
    ppo = PPO(net, epochs=2, minibatch_size=64, target_kl=None)   # ガードなしでも落ちない
    stats = ppo.update(batch, generator=torch.Generator().manual_seed(0))
    assert all(torch.isfinite(p).all() for p in net.parameters())
    assert np.isfinite(stats["policy_loss"])


def test_normal_update_is_not_stopped():
    """普通のバッチでは打ち切らずに全ミニバッチを更新すること。"""
    net = _net()
    episodes = _episodes(net)
    batch = make_batch(episodes, gamma=1.0, gae_lambda=0.95)
    ppo = PPO(net, epochs=2, minibatch_size=64, target_kl=0.03)
    stats = ppo.update(batch, generator=torch.Generator().manual_seed(0))
    assert stats["early_stop"] == 0.0
    assert stats["updates"] >= 2


def _run_all() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failures = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok   {name}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
