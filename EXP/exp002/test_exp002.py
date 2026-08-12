"""exp002 のテスト（プール対戦まわりを重点的に）。

    python EXP/exp002/test_exp002.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import _bootstrap  # noqa: F401,E402
from net import PolicyValueNet  # noqa: E402
from ppo import PPO, episode_advantages, make_batch, value_diagnostics  # noqa: E402
from selfplay import (  # noqa: E402
    SnapshotPool,
    encode,
    outcome_for,
    run_selfplay,
    selfplay_stats,
)
from tools.othello import BLACK, DRAW, PASS, WHITE, Board  # noqa: E402


def _net(size: int = 8) -> PolicyValueNet:
    torch.manual_seed(0)
    return PolicyValueNet(size=size, channels=8, blocks=1)


def _pool(net, size: int = 8, n: int = 2) -> SnapshotPool:
    pool = SnapshotPool(capacity=5)
    for i in range(n):
        pool.add(net, i, factory=lambda: PolicyValueNet(size=size, channels=8, blocks=1))
    return pool


# --- スナップショットプール -----------------------------------------------


def test_snapshot_is_frozen_copy():
    net = _net()
    pool = _pool(net, n=1)
    snapshot = pool.snapshots[0]

    obs = torch.zeros(1, 3, 8, 8)
    before = snapshot.net(obs)[0].clone()

    # 学習側を大きく動かしても、スナップショットの出力は変わらない
    with torch.no_grad():
        for param in net.parameters():
            param.add_(torch.randn_like(param))
    after = snapshot.net(obs)[0]
    assert torch.allclose(before, after), "スナップショットが学習側と重みを共有している"
    assert all(not p.requires_grad for p in snapshot.net.parameters())


def test_pool_is_fifo_and_capped():
    net = _net()
    pool = SnapshotPool(capacity=3)
    for i in range(5):
        pool.add(net, i, factory=lambda: PolicyValueNet(size=8, channels=8, blocks=1))
    assert len(pool) == 3
    assert [s.iteration for s in pool.snapshots] == [2, 3, 4]   # 古いものから捨てる
    assert pool.sample(random.Random(0)) in pool.snapshots
    assert SnapshotPool().sample(random.Random(0)) is None      # 空なら None


# --- プール対戦のデータ ---------------------------------------------------


def test_pool_games_record_only_learner_moves():
    """相手(スナップショット)の手が学習データに混ざっていないこと。"""
    net = _net()
    episodes = run_selfplay(
        net, 8, pool=_pool(net), pool_ratio=1.0,
        generator=torch.Generator().manual_seed(0), rng=random.Random(0),
    )
    assert all(ep.opponent != "self" for ep in episodes), "全局プール対戦になっていない"

    for ep in episodes:
        assert len(ep) > 0
        # 記録された手番はすべて学習側の色
        assert set(ep.players.tolist()) == {ep.learner_color}
        # 棋譜は相手の手も含むので、記録ステップ数より長い
        assert len(ep.moves) > len(ep)

        # 棋譜を再生して、記録した観測・行動が学習側の手番のものと一致するか
        board = Board.initial(8)
        step = 0
        for move in ep.moves:
            if move != PASS and board.player == ep.learner_color:
                assert board.is_legal(move)
                obs, mask = encode(board)
                assert np.array_equal(obs, ep.obs[step])
                assert np.array_equal(mask, ep.masks[step])
                assert ep.actions[step] == move
                step += 1
            board = board.play(move)
        assert step == len(ep)
        assert board.is_terminal and board.winner() == ep.winner


def test_learner_color_alternates():
    net = _net()
    episodes = run_selfplay(
        net, 6, pool=_pool(net), pool_ratio=1.0,
        generator=torch.Generator().manual_seed(0), rng=random.Random(0),
    )
    colors = [ep.learner_color for ep in episodes]
    assert colors.count(BLACK) == 3 and colors.count(WHITE) == 3, colors


def test_learner_result_matches_winner():
    net = _net()
    episodes = run_selfplay(
        net, 6, pool=_pool(net), pool_ratio=1.0,
        generator=torch.Generator().manual_seed(1), rng=random.Random(1),
    )
    for ep in episodes:
        expected = 0.0 if ep.winner == DRAW else (1.0 if ep.winner == ep.learner_color else -1.0)
        assert ep.learner_result == expected


def test_pool_ratio_controls_mix():
    net = _net()
    for ratio, expect_pool in [(0.0, False), (1.0, True)]:
        episodes = run_selfplay(
            net, 6, pool=_pool(net), pool_ratio=ratio,
            generator=torch.Generator().manual_seed(0), rng=random.Random(0),
        )
        assert all((ep.opponent != "self") == expect_pool for ep in episodes)

    # プールが空なら pool_ratio に関係なく自己対戦
    episodes = run_selfplay(
        net, 4, pool=SnapshotPool(), pool_ratio=1.0,
        generator=torch.Generator().manual_seed(0), rng=random.Random(0),
    )
    assert all(ep.opponent == "self" for ep in episodes)


def test_selfplay_games_record_both_players():
    net = _net()
    episodes = run_selfplay(
        net, 4, pool=None, pool_ratio=0.0,
        generator=torch.Generator().manual_seed(0), rng=random.Random(0),
    )
    for ep in episodes:
        assert ep.opponent == "self"
        assert set(ep.players.tolist()) == {BLACK, WHITE}   # 両者ぶん入っている
        assert len(ep.moves) == len(ep) + ep.moves.count(PASS)


# --- アドバンテージ -------------------------------------------------------


def test_advantage_has_no_sign_flip_in_pool_games():
    """プール対戦では記録が学習側の手だけなので、価値の符号は反転しない。"""
    players = np.array([BLACK] * 4, dtype=np.int8)
    values = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    adv, ret = episode_advantages(values, players, BLACK, gamma=1.0, gae_lambda=1.0)
    assert np.allclose(ret, 1.0)          # 全ステップ「勝ち」

    adv, _ = episode_advantages(values, players, WHITE, gamma=1.0, gae_lambda=0.0)
    assert np.isclose(adv[0], values[1] - values[0])    # 反転しない
    assert np.isclose(adv[3], -1.0 - values[3])


def test_batch_from_mixed_episodes():
    net = _net()
    episodes = run_selfplay(
        net, 8, pool=_pool(net), pool_ratio=0.5,
        generator=torch.Generator().manual_seed(0), rng=random.Random(0),
    )
    kinds = {ep.opponent == "self" for ep in episodes}
    assert kinds == {True, False}, "自己対戦とプール対戦が混ざっていない"

    batch = make_batch(episodes, gamma=1.0, gae_lambda=0.95)
    assert len(batch) == sum(len(e) for e in episodes)
    assert torch.isfinite(batch.advantages).all() and torch.isfinite(batch.returns).all()

    ppo = PPO(net, epochs=1, minibatch_size=64, target_kl=None)
    stats = ppo.update(batch, generator=torch.Generator().manual_seed(0))
    assert np.isfinite(stats["policy_loss"]) and stats["entropy"] > 0


# --- 診断指標 -------------------------------------------------------------


def test_value_diagnostics():
    net = _net()
    episodes = run_selfplay(net, 4, generator=torch.Generator().manual_seed(0), rng=random.Random(0))
    diag = value_diagnostics(episodes)
    assert -5.0 < diag["explained_variance"] <= 1.0
    assert 0.0 <= diag["value_sign_acc"] <= 1.0

    # 価値が完璧なら説明分散は1.0になる
    for ep in episodes:
        ep.values = np.array(
            [outcome_for(int(p), ep.winner) for p in ep.players], dtype=np.float32
        )
    assert np.isclose(value_diagnostics(episodes)["explained_variance"], 1.0, atol=1e-5)
    assert np.isclose(value_diagnostics(episodes)["value_sign_acc"], 1.0)


def test_stats_report_pool_win_rate():
    net = _net()
    episodes = run_selfplay(
        net, 8, pool=_pool(net), pool_ratio=1.0,
        generator=torch.Generator().manual_seed(0), rng=random.Random(0),
    )
    stats = selfplay_stats(episodes)
    assert stats["pool_games"] == 8
    assert 0.0 <= stats["vs_pool"] <= 1.0
    # 引き分けを0.5勝として数えた勝率になっているか
    results = [ep.learner_result for ep in episodes]
    assert np.isclose(stats["vs_pool"], np.mean([(r + 1) / 2 for r in results]))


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
