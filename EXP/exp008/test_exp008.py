"""exp008 のテスト（残差ネットワークとMPSまわりを追加）。

    python EXP/exp008/test_exp008.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import _bootstrap  # noqa: F401,E402
from evaluate import MCTSAgent, PolicyAgent, evaluate, search_gain  # noqa: E402
from features import encode, outcome_for  # noqa: E402
from learn import Learner, value_diagnostics  # noqa: E402
from mcts import Node, advance, run_batched_mcts, search  # noqa: E402
from net import PolicyValueNet, masked_logits  # noqa: E402
from replay import ReplayBuffer  # noqa: E402
from selfplay import run_selfplay, selfplay_stats  # noqa: E402
from tools.othello import BLACK, DRAW, PASS, WHITE, Board  # noqa: E402


def _net(size: int = 8) -> PolicyValueNet:
    torch.manual_seed(0)
    return PolicyValueNet(size=size, channels=8, blocks=1)


class ConstantNet(nn.Module):
    """常に一様な方策と固定の価値を返すダミー（探索のロジック検証用）。"""

    def __init__(self, value: float = 0.0, size: int = 8) -> None:
        super().__init__()
        self.value = value
        self.n = size * size
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch = x.shape[0]
        return torch.zeros(batch, self.n), torch.full((batch,), self.value)


def _exact_value(board: Board, player: int, depth: int = 8) -> float:
    """空きマスが少ない局面の厳密な勝敗（テストの答え合わせ用の総当たり）。"""
    if board.is_terminal:
        return outcome_for(player, board.winner())
    if not board.has_moves:
        return _exact_value(board.play(PASS), player, depth)
    scores = [_exact_value(board.play(m), player, depth - 1) for m in board.legal_moves()]
    return max(scores) if board.player == player else min(scores)


def _endgame(empties: int = 3, seed: int = 0) -> Board:
    """空きマスが指定数になるまでランダムに進めた局面。"""
    rng = random.Random(seed)
    board = Board.initial()
    while not board.is_terminal and (board.n_squares - board.n_discs) > empties:
        board = board.pass_if_needed()
        if board.is_terminal:
            break
        board = board.play(rng.choice(board.legal_moves()))
    return board


# --- 木の構造と符号 -------------------------------------------------------


def test_advance_applies_forced_pass():
    """相手が打てなくなる手では、自動でパスまで進めて2手ぶんと数える。"""
    found = False
    rng = random.Random(0)
    for seed in range(60):
        board = _endgame(empties=rng.randint(2, 8), seed=seed)
        if board.is_terminal:
            continue
        for move in board.legal_moves():
            nxt, plies = advance(board, move)
            if plies == 2:
                assert nxt.player == board.player, "2手進んだのに手番が戻っていない"
                assert nxt.has_moves or nxt.is_terminal
                found = True
            else:
                assert plies == 1 and nxt.player == -board.player
        if found:
            break
    assert found, "パスを挟む局面が見つからなかった"


def test_backup_flips_sign_between_players():
    """相手番の子の価値は、親から見ると符号が反転すること。"""
    board = Board.initial()
    root = Node(board=board)
    # 価値+1を返すネット =「その局面の手番側が必ず勝つ」と評価する。
    # 合法手の数だけシミュレーションすれば、各子は深さ1の葉として1回ずつ評価される
    n = len(board.legal_moves())
    run_batched_mcts(ConstantNet(1.0), [root], simulations=n, add_noise=False)
    assert (root.visits == 1).all(), root.visits
    # 子はすべて相手番なので、親から見た Q は反転して -1 になる
    assert np.allclose(root.q_values(), -1.0), root.q_values()


def test_terminal_nodes_use_exact_result():
    """終端では厳密な勝敗が入る（ネットの価値は使わない）。"""
    board = _endgame(empties=1, seed=3)
    root = Node(board=board)
    # 価値を常に -1（自分が負け）と誤って返すネットでも、終端の事実が優先される
    run_batched_mcts(ConstantNet(-1.0), [root], simulations=24, add_noise=False)
    best = root.legal[int(np.argmax(root.visits))]
    exact = _exact_value(board, board.player)
    achieved = _exact_value(board.play(best), board.player)
    assert achieved == exact, f"厳密解 {exact} に対して {achieved} を選んだ"


def test_mcts_finds_forced_line_in_endgame():
    """終盤では、価値ヘッドがデタラメでも探索が正解を見つける。

    空きマスが少ない局面では木が終端まで届くので、ルール由来の厳密な情報だけで
    最善手が決まる。これが「探索が新しい情報を持ち込む」ことの一番わかりやすい例。
    """
    checked = 0
    for seed in range(12):
        board = _endgame(empties=3, seed=seed)
        if board.is_terminal or len(board.legal_moves()) < 2:
            continue
        exact = _exact_value(board, board.player)
        # 選択肢によって結果が変わる局面だけを対象にする
        outcomes = {m: _exact_value(board.play(m), board.player) for m in board.legal_moves()}
        if len(set(outcomes.values())) < 2:
            continue

        root = search(ConstantNet(0.0), board, simulations=64, add_noise=False)
        best = root.legal[int(np.argmax(root.visits))]
        assert outcomes[best] == exact, f"seed={seed}: 最善{exact} に対し {outcomes[best]}"
        checked += 1
    assert checked >= 3, f"検証できた局面が少なすぎる ({checked})"


def test_priors_cover_only_legal_moves():
    net = _net()
    board = Board.initial()
    root = search(net, board, simulations=8, add_noise=False)
    assert root.legal == board.legal_moves()
    assert len(root.prior) == len(root.legal)
    assert np.isclose(root.prior.sum(), 1.0, atol=1e-5)
    assert (root.visits.sum() > 0) and (root.visits >= 0).all()


def test_visits_sum_to_simulations():
    net = _net()
    root = search(net, Board.initial(), simulations=32, add_noise=False)
    assert root.visits.sum() == 32, root.visits.sum()


def test_dirichlet_noise_changes_priors():
    net = _net()
    board = Board.initial()
    quiet = search(net, board, simulations=1, add_noise=False)
    noisy = search(net, board, simulations=1, add_noise=True, rng=np.random.default_rng(0))
    assert not np.allclose(quiet.prior, noisy.prior), "ルートにノイズが入っていない"
    assert np.isclose(noisy.prior.sum(), 1.0, atol=1e-4)


def test_temperature_zero_is_argmax():
    net = _net()
    root = search(net, Board.initial(), simulations=16, add_noise=False)
    policy = root.policy(temperature=0.0)
    assert policy.sum() == 1.0
    assert int(np.argmax(policy)) == int(np.argmax(root.visits))


def test_full_policy_maps_to_board_squares():
    net = _net()
    board = Board.initial()
    root = search(net, board, simulations=16, add_noise=False)
    full = root.full_policy()
    assert full.shape == (64,)
    assert np.isclose(full.sum(), 1.0, atol=1e-5)
    illegal = [sq for sq in range(64) if sq not in board.legal_moves()]
    assert full[illegal].sum() == 0.0


def test_more_simulations_concentrate_on_best_moves():
    """シミュレーションを増やすほど、厳密に最善な手に訪問が集まる。"""
    shares = {8: [], 128: []}
    for seed in range(60):
        if len(shares[8]) >= 5:
            break
        board = _endgame(empties=4, seed=seed)
        if board.is_terminal or len(board.legal_moves()) < 2:
            continue
        outcomes = {m: _exact_value(board.play(m), board.player) for m in board.legal_moves()}
        best = max(outcomes.values())
        if len(set(outcomes.values())) < 2:
            continue
        for sims in shares:
            root = search(ConstantNet(0.0), board, simulations=sims, add_noise=False)
            good = sum(v for m, v in zip(root.legal, root.visits) if outcomes[m] == best)
            shares[sims].append(good / root.visits.sum())
    assert len(shares[8]) >= 3, f"検証できた局面が少なすぎる ({len(shares[8])})"
    assert np.mean(shares[128]) > np.mean(shares[8]), shares


# --- 自己対戦 -------------------------------------------------------------


def test_selfplay_produces_consistent_data():
    net = _net()
    episodes, calls = run_selfplay(
        net, 3, simulations=8, rng=np.random.default_rng(0), temperature_moves=5
    )
    assert calls > 0
    for ep in episodes:
        assert len(ep.samples) > 0
        # 棋譜を再生して、記録した観測とマスクが再現できるか
        board = Board.initial()
        step = 0
        for move in ep.moves:
            if move != PASS:
                obs, mask = encode(board)
                assert np.array_equal(obs, ep.samples[step].obs), f"step {step}"
                assert np.array_equal(mask, ep.samples[step].mask)
                assert board.player == ep.samples[step].player
                step += 1
            board = board.play(move)
        assert step == len(ep.samples)
        assert board.is_terminal
        assert board.winner() == ep.winner
        assert board.counts == (ep.black_discs, ep.white_discs)

        # 価値ターゲットは「その手番から見た勝敗」
        for sample in ep.samples:
            assert sample.value == outcome_for(sample.player, ep.winner)
        # 方策ターゲットは合法手の上の確率分布
        for sample in ep.samples:
            assert np.isclose(sample.policy.sum(), 1.0, atol=1e-5)
            assert sample.policy[~sample.mask].sum() == 0.0


def test_selfplay_stats():
    net = _net()
    episodes, _ = run_selfplay(net, 2, simulations=8, rng=np.random.default_rng(0))
    stats = selfplay_stats(episodes)
    assert stats["games"] == 2
    assert stats["search_entropy"] >= 0
    assert -1.0 <= stats["mean_root_value"] <= 1.0


# --- リプレイバッファ -----------------------------------------------------


def test_buffer_capacity_and_eviction():
    net = _net()
    episodes, _ = run_selfplay(net, 2, simulations=4, rng=np.random.default_rng(0))
    buffer = ReplayBuffer(capacity=50, augment=False)
    buffer.add_episodes(episodes)
    assert len(buffer) == 50                     # 古いものから捨てられる
    assert buffer.total_added > 50


def test_buffer_augmentation_keeps_data_consistent():
    """対称変換しても、方策の確率は合法手の上に乗ったまま。"""
    net = _net()
    episodes, _ = run_selfplay(net, 2, simulations=4, rng=np.random.default_rng(0))
    buffer = ReplayBuffer(capacity=10_000, augment=True)
    buffer.add_episodes(episodes)
    rng = np.random.default_rng(0)
    obs, policies, values, masks = buffer.sample(256, rng)

    assert obs.shape[1:] == (3, 8, 8) and policies.shape[1] == 64
    assert np.allclose(policies.sum(axis=1), 1.0, atol=1e-5)
    # 非合法手に確率が乗っていない
    assert (policies * ~masks).sum() == 0.0
    # 観測の合法手プレーンとマスクが一致している
    assert np.array_equal(obs[:, 2].reshape(len(obs), -1) > 0, masks)
    assert set(np.unique(values)).issubset({-1.0, 0.0, 1.0})


def test_buffer_without_augmentation_returns_originals():
    net = _net()
    episodes, _ = run_selfplay(net, 1, simulations=4, rng=np.random.default_rng(0))
    buffer = ReplayBuffer(capacity=10_000, augment=False)
    buffer.add_episodes(episodes)
    obs, policies, _, _ = buffer.sample(8, np.random.default_rng(0))
    assert np.allclose(policies.sum(axis=1), 1.0, atol=1e-5)
    assert obs.shape[1:] == (3, 8, 8)


# --- 学習 -----------------------------------------------------------------


def test_learner_reduces_loss():
    net = _net()
    episodes, _ = run_selfplay(net, 4, simulations=8, rng=np.random.default_rng(0))
    buffer = ReplayBuffer(capacity=10_000, augment=False)
    buffer.add_episodes(episodes)
    learner = Learner(net, lr=3e-3, steps_per_iter=8, batch_size=128)
    rng = np.random.default_rng(0)

    first = learner.update(buffer, rng)
    for _ in range(10):
        last = learner.update(buffer, rng)
    assert last["policy_loss"] < first["policy_loss"], (first["policy_loss"], last["policy_loss"])
    assert last["value_loss"] < first["value_loss"]


def test_learner_distills_the_search_policy():
    """学習すると、NNの最善手が探索の最善手に一致していく（蒸留の確認）。"""
    net = _net()
    episodes, _ = run_selfplay(net, 6, simulations=8, rng=np.random.default_rng(0))
    buffer = ReplayBuffer(capacity=10_000, augment=False)
    buffer.add_episodes(episodes)
    learner = Learner(net, lr=3e-3, steps_per_iter=16, batch_size=128)
    rng = np.random.default_rng(0)

    before = learner.update(buffer, rng)["top1_agree"]
    for _ in range(12):
        after = learner.update(buffer, rng)["top1_agree"]
    assert after > before, f"蒸留が進んでいない: {before:.2f} → {after:.2f}"


def test_value_diagnostics_range():
    net = _net()
    episodes, _ = run_selfplay(net, 3, simulations=4, rng=np.random.default_rng(0))
    buffer = ReplayBuffer(capacity=10_000, augment=False)
    buffer.add_episodes(episodes)
    diag = value_diagnostics(net, buffer, np.random.default_rng(0))
    assert -10.0 < diag["explained_variance"] <= 1.0
    assert 0.0 <= diag["value_sign_acc"] <= 1.0


def test_policy_loss_is_zero_when_matching_target():
    """ターゲットと完全一致なら方策損失はエントロピーに等しくなる（下限）。"""
    net = _net()
    learner = Learner(net)
    board = Board.initial()
    obs, mask = encode(board)
    obs_t = torch.as_tensor(obs[None])
    mask_t = torch.as_tensor(mask[None])
    with torch.no_grad():
        from net import masked_logits

        logits, _ = net(obs_t)
        probs = torch.softmax(masked_logits(logits, mask_t), dim=-1)
    loss, stats = learner.loss_on(obs_t, probs, torch.zeros(1), mask_t)
    assert np.isclose(stats["policy_loss"], stats["entropy"], atol=1e-4)


# --- エージェントと評価 ---------------------------------------------------


def test_agents_play_legal_moves():
    net = _net()
    for agent in (PolicyAgent(net), MCTSAgent(net, simulations=8)):
        board = Board.initial()
        while not board.is_terminal:
            board = board.pass_if_needed()
            if board.is_terminal:
                break
            move = agent.select(board)
            assert board.is_legal(move), agent.name
            board = board.play(move)


def test_search_gain_is_a_win_rate():
    net = _net()
    gain = search_gain(net, games=4, simulations=8)
    assert 0.0 <= gain <= 1.0


def test_evaluate_runs_with_and_without_search():
    net = _net()
    for sims in (0, 4):
        win_rates, _ = evaluate(net, games=2, benchmarks=["random"], simulations=sims)
        assert 0.0 <= win_rates["random"] <= 1.0


def test_evaluate_randomizes_openings_against_deterministic_benchmarks():
    """決定的な相手でも棋譜がばらけること（勝率が0/50/100%に張り付かないように）。"""
    net = _net()
    _, records = evaluate(
        net, games=6, benchmarks=["ab4"], simulations=0, keep_records=True, opening_plies=6
    )
    notations = {r.notation() for r in records["ab4"]}
    assert len(notations) >= 5, f"棋譜が {len(notations)} 種類しかない"

    # opening_plies=0 なら（従来どおり）2種類に退化する
    _, records = evaluate(
        net, games=6, benchmarks=["ab4"], simulations=0, keep_records=True, opening_plies=0
    )
    assert len({r.notation() for r in records["ab4"]}) <= 2


# --- 残差ネットワーク -----------------------------------------------------


def test_default_net_covers_the_whole_board():
    """受容野が盤面(8x8)全体を覆うこと。exp007までは 7x7 で届いていなかった。"""
    net = PolicyValueNet()
    assert net.receptive_field >= 8, net.receptive_field
    assert 700_000 < net.n_params < 1_200_000, net.n_params


def test_receptive_field_grows_with_blocks():
    assert PolicyValueNet(blocks=1).receptive_field == 7      # exp007相当
    assert PolicyValueNet(blocks=5).receptive_field == 23


def test_deeper_net_uses_the_far_side_of_the_board():
    """遠くのマスを変えると出力が変わる（受容野が実際に届いている）。"""
    net = PolicyValueNet(channels=16, blocks=5).eval()
    x = torch.zeros(1, 3, 8, 8)
    with torch.no_grad():
        base = net(x)[0].clone()
        x[0, 0, 0, 0] = 1.0            # 左上の隅だけ変える
        changed = net(x)[0]
    assert not torch.allclose(base, changed, atol=1e-6)

    shallow = PolicyValueNet(channels=16, blocks=1).eval()   # 受容野7x7
    y = torch.zeros(1, 3, 8, 8)
    with torch.no_grad():
        b2 = shallow(y)[0].clone()
        y[0, 0, 0, 0] = 1.0
        c2 = shallow(y)[0]
    assert not torch.allclose(b2, c2, atol=1e-6)   # 全結合ヘッド経由では届く


def test_batch_norm_modes():
    """eval() では移動平均を使い、バッチサイズに依らず決定的になること。"""
    net = PolicyValueNet(channels=16, blocks=2)
    x = torch.randn(8, 3, 8, 8)

    net.train()
    net(x)                                  # 移動平均を更新
    net.eval()
    with torch.no_grad():
        full = net(x)[0]
        single = net(x[:1])[0]
    assert torch.allclose(full[:1], single, atol=1e-5), "eval時にバッチ依存が残っている"

    net.train()
    with torch.no_grad():
        train_mode = net(x)[0]
    assert not torch.allclose(train_mode, full, atol=1e-5), "train/eval で挙動が同じ"


def test_batch_norm_can_be_disabled():
    net = PolicyValueNet(channels=16, blocks=2, batch_norm=False)
    logits, value = net(torch.zeros(4, 3, 8, 8))
    assert logits.shape == (4, 64) and value.shape == (4,)


def test_selfplay_and_learning_work_with_the_big_net():
    torch.manual_seed(0)
    net = PolicyValueNet(channels=16, blocks=2)
    episodes, calls = run_selfplay(net, 2, simulations=8, rng=np.random.default_rng(0))
    assert calls > 0 and all(len(e.samples) > 0 for e in episodes)

    buffer = ReplayBuffer(capacity=5_000, augment=True)
    buffer.add_episodes(episodes)
    learner = Learner(net, lr=1e-3, steps_per_iter=4, batch_size=64)
    stats = learner.update(buffer, np.random.default_rng(0))
    assert np.isfinite(stats["policy_loss"]) and np.isfinite(stats["value_loss"])
    # 学習後も eval で使える（BatchNormの移動平均が壊れていない）
    net.eval()
    with torch.no_grad():
        logits, value = net(torch.zeros(2, 3, 8, 8))
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()


# --- MPS -------------------------------------------------------------------


def test_mps_matches_cpu():
    """MPSとCPUで同じ重みなら同じ答えを出すこと（学習をGPUに移す前提の検証）。"""
    if not torch.backends.mps.is_available():
        return
    torch.manual_seed(0)
    net = PolicyValueNet(channels=32, blocks=3).eval()
    x = torch.randn(16, 3, 8, 8)
    mask = torch.zeros(16, 64, dtype=torch.bool)
    mask[:, ::7] = True

    with torch.no_grad():
        cpu_logits, cpu_value = net(x)
        cpu_probs = torch.softmax(masked_logits(cpu_logits, mask), dim=-1)
        net_mps = net.to("mps")
        mps_logits, mps_value = net_mps(x.to("mps"))
        mps_probs = torch.softmax(masked_logits(mps_logits, mask.to("mps")), dim=-1)
    net.to("cpu")

    assert torch.allclose(cpu_value, mps_value.cpu(), atol=1e-4), (cpu_value[:3], mps_value[:3])
    assert torch.allclose(cpu_probs, mps_probs.cpu(), atol=1e-5)
    # 非合法手の確率が0のまま（finfo.min の扱いがMPSで壊れていない）
    assert mps_probs.cpu()[~mask].abs().max() < 1e-9


def test_mcts_runs_on_mps():
    if not torch.backends.mps.is_available():
        return
    torch.manual_seed(0)
    net = PolicyValueNet(channels=16, blocks=2).to("mps")
    episodes, calls = run_selfplay(
        net, 2, simulations=8, device="mps", rng=np.random.default_rng(0)
    )
    net.to("cpu")
    assert calls > 0
    for ep in episodes:
        assert len(ep.samples) > 0
        for sample in ep.samples:
            assert np.isclose(sample.policy.sum(), 1.0, atol=1e-5)
            assert sample.policy[~sample.mask].sum() == 0.0


def test_training_loop_pieces_run_on_mps():
    """自己対戦・学習・診断・評価が、すべてMPS上のネットで動くこと。

    どこか1箇所でもCPUのテンソルを作ると device mismatch で落ちる
    （実際 value_diagnostics がそうなっていた）。
    """
    if not torch.backends.mps.is_available():
        return
    torch.manual_seed(0)
    net = PolicyValueNet(channels=16, blocks=2).to("mps")
    rng = np.random.default_rng(0)

    episodes, _ = run_selfplay(net, 2, simulations=8, device="mps", rng=rng)
    buffer = ReplayBuffer(capacity=5_000, augment=True)
    buffer.add_episodes(episodes)

    learner = Learner(net, lr=1e-3, steps_per_iter=2, batch_size=64, device="mps")
    assert np.isfinite(learner.update(buffer, rng)["policy_loss"])
    assert np.isfinite(value_diagnostics(net, buffer, rng, device="mps")["explained_variance"])

    win_rates, _ = evaluate(net, games=2, benchmarks=["random"], device="mps", simulations=4)
    assert 0.0 <= win_rates["random"] <= 1.0
    assert 0.0 <= search_gain(net, games=2, simulations=4, device="mps") <= 1.0
    net.to("cpu")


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
