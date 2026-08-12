"""exp004 のテスト（履歴観測とTCNを重点的に）。

    python EXP/exp004/test_exp004.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import _bootstrap  # noqa: F401,E402
from evaluate import NetAgent, evaluate  # noqa: E402
from features import (  # noqa: E402
    DEFAULT_HISTORY,
    PLANES,
    HistoryTracker,
    encode_history,
    legal_mask,
)
from net import TCNPolicyValueNet, masked_distribution  # noqa: E402
from ppo import PPO, make_batch  # noqa: E402
from selfplay import SnapshotPool, run_selfplay  # noqa: E402
from tools.othello import BLACK, PASS, WHITE, Board, GreedyAgent, RandomAgent, play_game  # noqa: E402


def _net(history: int = DEFAULT_HISTORY, **kw) -> TCNPolicyValueNet:
    torch.manual_seed(0)
    return TCNPolicyValueNet(history=history, frame_channels=8, channels=8, blocks=1, **kw)


def _tracker_after(plies: int, history: int = DEFAULT_HISTORY, seed: int = 0) -> HistoryTracker:
    rng = random.Random(seed)
    tracker = HistoryTracker(Board.initial(), history=history)
    for _ in range(plies):
        if not tracker.board.has_moves:
            if tracker.board.is_terminal:
                break
            tracker.push(PASS)
            continue
        tracker.push(rng.choice(tracker.board.legal_moves()))
    return tracker


# --- 観測 -----------------------------------------------------------------


def test_observation_shape_and_planes():
    tracker = _tracker_after(10)
    obs, mask = tracker.observation()
    assert obs.shape == (DEFAULT_HISTORY, PLANES, 8, 8)
    assert obs.dtype == np.float32
    assert np.array_equal(mask, legal_mask(tracker.board))

    # 最新フレームの石は現在の局面と一致し、視点は「現在の手番」
    board = tracker.board
    own = board.black if board.player == BLACK else board.white
    opp = board.white if board.player == BLACK else board.black
    assert obs[-1, 0].sum() == bin(own).count("1")
    assert obs[-1, 1].sum() == bin(opp).count("1")
    # 合法手プレーンは最新フレームだけ
    assert obs[-1, 3].sum() == mask.sum() > 0
    assert obs[:-1, 3].sum() == 0


def test_all_frames_use_current_player_perspective():
    """過去フレームも「いまの手番」から見た自分/相手で書かれていること。"""
    tracker = _tracker_after(6)
    obs, _ = tracker.observation()
    player = tracker.board.player
    for i, board in enumerate(tracker.boards[-DEFAULT_HISTORY:]):
        own = board.black if player == BLACK else board.white
        frame = obs[DEFAULT_HISTORY - len(tracker.boards[-DEFAULT_HISTORY:]) + i]
        assert frame[0].sum() == bin(own).count("1"), i

    # 1手進めると視点が入れ替わるので、同じ局面のプレーンが入れ替わる
    before, _ = tracker.observation()
    tracker.push(tracker.board.legal_moves()[0])
    after, _ = tracker.observation()
    assert np.array_equal(before[-1, 0], after[-2, 1])
    assert np.array_equal(before[-1, 1], after[-2, 0])


def test_history_padding_at_game_start():
    """履歴が足りない序盤は、いちばん古いフレームで埋める。"""
    tracker = HistoryTracker(Board.initial(), history=DEFAULT_HISTORY)
    obs, _ = tracker.observation()
    for i in range(DEFAULT_HISTORY - 1):
        assert np.array_equal(obs[i, :2], obs[i + 1, :2]), "初期局面が複製されていない"
    assert obs[:, 2].sum() == 0, "着手プレーンが立っている"


def test_move_plane_marks_the_played_square():
    tracker = HistoryTracker(Board.initial(), history=4)
    moves = [19, 18, 26]        # d3, c3, c4
    for move in moves:
        tracker.push(move)
    obs, _ = tracker.observation()
    assert obs[-1, 2].reshape(-1)[moves[-1]] == 1.0
    assert obs[-2, 2].reshape(-1)[moves[-2]] == 1.0
    assert obs[-1, 2].sum() == 1.0


def test_history_window_is_limited():
    tracker = _tracker_after(20, history=4)
    obs, _ = tracker.observation()
    assert obs.shape[0] == 4
    # 4フレームは直近4局面に対応している
    player = tracker.board.player
    for i, board in enumerate(tracker.boards[-4:]):
        own = board.black if player == BLACK else board.white
        assert obs[i, 0].sum() == bin(own).count("1")


def test_pass_does_not_break_history():
    board = Board.from_text(
        """
        wwwwwwww
        wwwwwwww
        wwwwwwww
        wwwwwwww
        wwwwwwww
        wwwwwwww
        wwwwwwww
        wwwwwwb.
        """,
        player=BLACK,
    )
    tracker = HistoryTracker(board, history=4)
    assert not tracker.board.has_moves
    tracker.push(PASS)                       # 黒がパス
    obs, mask = tracker.observation()
    assert obs[-1, 2].sum() == 0             # パスは着手プレーンに出ない
    assert mask.sum() == 1                   # 白は h8 に打てる


# --- TCN ------------------------------------------------------------------


def test_net_shapes_and_receptive_field():
    net = _net()
    assert net.receptive_field == 8          # kernel2 × dilation 1,2,4
    logits, value = net(torch.zeros(3, DEFAULT_HISTORY, PLANES, 8, 8))
    assert logits.shape == (3, 64) and value.shape == (3,)
    assert torch.all(value.abs() <= 1.0)


def test_tcn_is_causal_beyond_receptive_field():
    """受容野より古いフレームを変えても出力が変わらない（未来を覗いていない）。"""
    net = _net(history=16)
    assert net.receptive_field == 8
    x = torch.randn(1, 16, PLANES, 8, 8)
    base_logits, base_value = net(x)

    changed = x.clone()
    changed[:, :16 - net.receptive_field] = torch.randn_like(changed[:, :16 - net.receptive_field])
    logits, value = net(changed)
    assert torch.allclose(base_logits, logits, atol=1e-5), "受容野の外のフレームが効いている"
    assert torch.allclose(base_value, value, atol=1e-5)

    # 受容野の内側(直近)を変えれば、当然出力は変わる
    changed = x.clone()
    changed[:, -1] = torch.randn_like(changed[:, -1])
    assert not torch.allclose(base_logits, net(changed)[0], atol=1e-5)


def test_history_actually_changes_the_output():
    """同じ現在局面でも、履歴が違えば出力が変わる（履歴を使えている）。"""
    net = _net()
    a = _tracker_after(8, seed=1)
    obs_a, _ = a.observation()

    # 同じ最新局面・違う履歴を作る（最古フレームだけ差し替え）
    obs_b = obs_a.copy()
    obs_b[0] = obs_a[-1]
    la, _ = net(torch.as_tensor(obs_a[None]))
    lb, _ = net(torch.as_tensor(obs_b[None]))
    assert not torch.allclose(la, lb, atol=1e-6)


def test_net_accepts_single_frame():
    net = _net(history=1)
    logits, value = net(torch.zeros(2, PLANES, 8, 8))     # (B,P,N,N) も受ける
    assert logits.shape == (2, 64) and value.shape == (2,)


def test_param_count_is_comparable_to_exp002():
    net = TCNPolicyValueNet()
    assert 20_000 < net.n_params < 60_000, net.n_params


# --- 自己対戦と学習 -------------------------------------------------------


def _episodes(net, n=4, history=DEFAULT_HISTORY):
    return run_selfplay(
        net, n, pool=SnapshotPool(), pool_ratio=0.0, history=history,
        generator=torch.Generator().manual_seed(0), rng=random.Random(0),
    )


def test_selfplay_records_history_observations():
    net = _net()
    episodes = _episodes(net)
    for ep in episodes:
        assert ep.obs.shape[1:] == (DEFAULT_HISTORY, PLANES, 8, 8)
        assert len(ep.obs) == len(ep.actions)

        # 棋譜を再生して、記録された観測が再現できるか
        tracker = HistoryTracker(Board.initial(), history=DEFAULT_HISTORY)
        step = 0
        for move in ep.moves:
            if move != PASS:
                obs, mask = tracker.observation()
                assert np.array_equal(obs, ep.obs[step]), f"step {step} の観測がずれている"
                assert np.array_equal(mask, ep.masks[step])
                step += 1
            tracker.push(move)
        assert step == len(ep)


def test_agent_reconstructs_the_same_observation_as_training():
    """評価対局のエージェントが、学習時と同じ観測を組み立てられること。

    エージェントは自分の手番の局面しか見えないので、相手の手を復元する必要がある。
    ここがずれると「学習した入力」と「評価時の入力」が別物になる。
    """
    net = _net()
    agent = NetAgent(net, name="ppo")
    seen: list[np.ndarray] = []

    original_select = agent.select

    def recording_select(board):
        move = original_select(board)
        seen.append(agent.tracker.observation()[0])   # 着手後の観測(次のフレーム)
        return move

    agent.select = recording_select
    record = play_game(agent, GreedyAgent(seed=0))
    assert agent.tracker.resyncs == 0, "履歴を復元できずに作り直している"

    # 棋譜から再現した局面列と、エージェントが持っていた履歴が一致するか
    boards = record.boards()
    assert agent.tracker.boards[: len(boards)] == boards[: len(agent.tracker.boards)]


def test_agent_history_survives_passes():
    net = _net()
    agent = NetAgent(net)
    for seed in range(4):
        play_game(agent, RandomAgent(seed))
        assert agent.tracker.resyncs == 0, f"seed={seed} で履歴が壊れた"


def test_agent_resets_between_games():
    net = _net()
    agent = NetAgent(net)
    play_game(agent, RandomAgent(0))
    length = len(agent.tracker.boards)
    play_game(agent, RandomAgent(1))
    assert len(agent.tracker.boards) < length + 5, "前の対局の履歴が残っている"


def test_ppo_update_with_history_batch():
    net = _net()
    episodes = _episodes(net)
    batch = make_batch(episodes, gamma=1.0, gae_lambda=0.95)
    assert batch.obs.shape[1:] == (DEFAULT_HISTORY, PLANES, 8, 8)

    before = [p.detach().clone() for p in net.parameters()]
    stats = PPO(net, epochs=2, minibatch_size=64, target_kl=None).update(
        batch, generator=torch.Generator().manual_seed(0)
    )
    assert np.isfinite(stats["policy_loss"]) and stats["entropy"] > 0
    assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))


def test_evaluate_runs():
    net = _net()
    win_rates, records = evaluate(net, games=4, benchmarks=["random"], keep_records=True)
    assert 0.0 <= win_rates["random"] <= 1.0
    assert all(r.final_board().is_terminal for r in records["random"])


def test_agent_plays_legal_moves_with_history():
    net = _net()
    agent = NetAgent(net, temperature=1.0, seed=0)
    agent.reset()
    board = Board.initial()
    while not board.is_terminal:
        board = board.pass_if_needed()
        if board.is_terminal:
            break
        move = agent.select(board)
        assert board.is_legal(move)
        board = board.play(move)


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
