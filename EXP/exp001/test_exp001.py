"""exp001 の学習まわりのテスト。

    python EXP/exp001/test_exp001.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import _bootstrap  # noqa: F401,E402
from evaluate import NetAgent, evaluate  # noqa: E402
from net import PolicyValueNet, masked_distribution, masked_logits  # noqa: E402
from ppo import PPO, episode_advantages, make_batch  # noqa: E402
from selfplay import encode, outcome_for, run_selfplay, selfplay_stats  # noqa: E402
from tools.othello import BLACK, DRAW, PASS, WHITE, Board  # noqa: E402


def _net(size: int = 8) -> PolicyValueNet:
    torch.manual_seed(0)
    return PolicyValueNet(size=size, channels=8, blocks=1)


# --- 観測 -----------------------------------------------------------------


def test_encode_matches_board():
    board = Board.initial().play(19)  # d3 の後、白番
    obs, mask = encode(board)
    assert obs.shape == (3, 8, 8) and obs.dtype == np.float32
    assert obs[0].sum() == 1 and obs[1].sum() == 4     # 手番(白)1枚 / 相手(黒)4枚
    assert mask.sum() == len(board.legal_moves())
    for sq in board.legal_moves():
        assert mask[sq]
    assert obs[2].reshape(-1)[board.legal_moves()[0]] == 1.0


def test_outcome_for():
    assert outcome_for(BLACK, BLACK) == 1.0
    assert outcome_for(BLACK, WHITE) == -1.0
    assert outcome_for(WHITE, DRAW) == 0.0


# --- アドバンテージ -------------------------------------------------------


def test_gae_lambda_one_equals_final_outcome():
    """lambda=1, gamma=1 なら returns は「その手番から見た勝敗」に一致する。"""
    rng = np.random.default_rng(0)
    for winner in (BLACK, WHITE, DRAW):
        values = rng.normal(size=17).astype(np.float32)
        players = np.array([BLACK if t % 2 == 0 else WHITE for t in range(17)], dtype=np.int8)
        adv, ret = episode_advantages(values, players, winner, gamma=1.0, gae_lambda=1.0)
        expected = np.array([outcome_for(int(p), winner) for p in players], dtype=np.float32)
        assert np.allclose(ret, expected, atol=1e-5), (winner, ret[:4], expected[:4])
        assert np.allclose(adv, expected - values, atol=1e-5)


def test_gae_handles_pass_without_sign_flip():
    """パスで同じプレイヤーが連続するとき、価値の符号は反転しない。"""
    # 手番: 黒, 黒(相手がパス), 白
    players = np.array([BLACK, BLACK, WHITE], dtype=np.int8)
    values = np.array([0.0, 0.5, 0.25], dtype=np.float32)
    adv, ret = episode_advantages(values, players, BLACK, gamma=1.0, gae_lambda=1.0)
    assert np.allclose(ret, [1.0, 1.0, -1.0])

    # lambda<1 でも、同じプレイヤー間は符号そのまま/相手番は反転
    adv, _ = episode_advantages(values, players, BLACK, gamma=1.0, gae_lambda=0.0)
    assert np.isclose(adv[0], values[1] - values[0])        # 同じプレイヤー → +
    assert np.isclose(adv[1], -values[2] - values[1])       # 相手番 → 符号反転
    assert np.isclose(adv[2], -1.0 - values[2])             # 終局(最後に打ったのは白=負け)


def test_advantage_sign_matches_result():
    """勝った側のアドバンテージ合計は正、負けた側は負になる(価値0のとき)。"""
    players = np.array([BLACK, WHITE] * 5, dtype=np.int8)
    values = np.zeros(10, dtype=np.float32)
    adv, _ = episode_advantages(values, players, BLACK, gamma=1.0, gae_lambda=1.0)
    assert adv[players == BLACK].sum() > 0
    assert adv[players == WHITE].sum() < 0


# --- ネットワーク ---------------------------------------------------------


def test_net_shapes():
    net = _net()
    obs = torch.zeros(5, 3, 8, 8)
    logits, value = net(obs)
    assert logits.shape == (5, 64)
    assert value.shape == (5,)
    assert torch.all(value.abs() <= 1.0)   # tanh


def test_mask_blocks_illegal_moves():
    net = _net()
    board = Board.initial()
    obs, mask = encode(board)
    logits, _ = net(torch.as_tensor(obs[None]))
    dist = masked_distribution(logits, torch.as_tensor(mask[None]))
    probs = dist.probs[0].detach().numpy()
    legal = board.legal_moves()
    assert np.isclose(probs[legal].sum(), 1.0, atol=1e-5)
    illegal = [sq for sq in range(64) if sq not in legal]
    assert probs[illegal].max() < 1e-9
    # マスク後のロジットは有限(NaN/infにならない)
    assert torch.isfinite(masked_logits(logits, torch.as_tensor(mask[None]))).all()


def test_net_agent_returns_legal_moves():
    net = _net()
    for temperature in (0.0, 1.0):
        agent = NetAgent(net, temperature=temperature, seed=0)
        board = Board.initial()
        while not board.is_terminal:
            board = board.pass_if_needed()
            if board.is_terminal:
                break
            move = agent.select(board)
            assert board.is_legal(move)
            board = board.play(move)
    assert -1.0 <= agent.value_of(Board.initial()) <= 1.0


# --- 自己対戦 -------------------------------------------------------------


def test_selfplay_episodes_are_consistent():
    net = _net()
    episodes = run_selfplay(net, 4, size=8, generator=torch.Generator().manual_seed(0))
    assert len(episodes) == 4
    for ep in episodes:
        assert len(ep) == len(ep.obs) == len(ep.actions) == len(ep.players)
        assert ep.obs.dtype == np.float32 and ep.masks.dtype == bool
        # 記録した着手はすべて、その時点で合法だったはず
        board = Board.initial(8)
        step = 0
        for move in ep.moves:
            if move == PASS:
                assert not board.has_moves
            else:
                assert board.is_legal(move)
                assert board.player == ep.players[step]
                assert ep.masks[step][move]
                step += 1
            board = board.play(move)
        assert step == len(ep)
        assert board.is_terminal
        assert board.winner() == ep.winner
        assert board.counts == (ep.black_discs, ep.white_discs)

    stats = selfplay_stats(episodes)
    assert stats["games"] == 4
    assert 0 <= stats["black_win_rate"] <= 1


def test_selfplay_record_replays_in_viewer():
    net = _net(size=6)
    episodes = run_selfplay(net, 2, size=6, generator=torch.Generator().manual_seed(1))
    for ep in episodes:
        record = ep.to_record(6, "a", "b")
        final = record.final_board()
        assert final.is_terminal
        assert final.counts == (ep.black_discs, ep.white_discs)


def test_small_board_selfplay():
    net = _net(size=6)
    episodes = run_selfplay(net, 2, size=6, generator=torch.Generator().manual_seed(0))
    assert all(len(ep) > 0 for ep in episodes)


# --- PPO更新 --------------------------------------------------------------


def test_ppo_update_runs_and_changes_params():
    net = _net()
    episodes = run_selfplay(net, 4, generator=torch.Generator().manual_seed(0))
    batch = make_batch(episodes, gamma=1.0, gae_lambda=0.95)
    assert len(batch) == sum(len(e) for e in episodes)

    before = [p.detach().clone() for p in net.parameters()]
    ppo = PPO(net, epochs=2, minibatch_size=64, target_kl=None)
    stats = ppo.update(batch, generator=torch.Generator().manual_seed(0))

    assert stats["updates"] > 0
    assert np.isfinite(stats["policy_loss"]) and np.isfinite(stats["value_loss"])
    assert stats["entropy"] > 0
    assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))


def test_ppo_learns_a_trivial_target():
    """勝った側の手の確率が上がることを、極端な設定で確認する。

    同じバッチを繰り返し学習させ、アドバンテージが正の行動の対数確率が上がるか見る。
    """
    net = _net()
    episodes = run_selfplay(net, 2, generator=torch.Generator().manual_seed(0))
    batch = make_batch(episodes, gamma=1.0, gae_lambda=1.0)

    def logp_of_actions() -> torch.Tensor:
        with torch.no_grad():
            logits, _ = net(batch.obs)
            dist = masked_distribution(logits, batch.masks)
            return dist.log_prob(batch.actions)

    before = logp_of_actions()
    ppo = PPO(net, lr=1e-2, epochs=4, minibatch_size=64, target_kl=None, entropy_coef=0.0)
    for _ in range(5):
        ppo.update(batch, generator=torch.Generator().manual_seed(0))
    after = logp_of_actions()

    positive = batch.advantages > 0
    assert positive.any()
    assert (after[positive] - before[positive]).mean() > 0, "有利な手の確率が上がっていない"
    assert (after[~positive] - before[~positive]).mean() < 0, "不利な手の確率が下がっていない"


def test_value_loss_decreases():
    net = _net()
    episodes = run_selfplay(net, 4, generator=torch.Generator().manual_seed(0))
    batch = make_batch(episodes, gamma=1.0, gae_lambda=1.0)
    ppo = PPO(net, lr=1e-2, epochs=1, minibatch_size=128, target_kl=None, entropy_coef=0.0)
    first = ppo.update(batch, generator=torch.Generator().manual_seed(0))["value_loss"]
    for _ in range(8):
        last = ppo.update(batch, generator=torch.Generator().manual_seed(0))["value_loss"]
    assert last < first, f"value_loss が下がっていない: {first:.4f} -> {last:.4f}"


# --- 評価 -----------------------------------------------------------------


def test_evaluate_returns_win_rates():
    net = _net()
    win_rates, records = evaluate(net, games=4, benchmarks=["random"], keep_records=True)
    assert set(win_rates) == {"random"}
    assert 0.0 <= win_rates["random"] <= 1.0
    assert len(records["random"]) == 4
    assert all(r.final_board().is_terminal for r in records["random"])


# --- ランナー -------------------------------------------------------------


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
