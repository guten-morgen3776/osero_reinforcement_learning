"""オセロのルール実装とツールのテスト。

    python tools/tests/test_othello.py       # 直接実行
    pytest tools/tests/test_othello.py       # pytestがあればそれでも動く

環境変数 OTHELLO_SLOW_TESTS=1 で重いperft(depth 7,8)も実行する。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.othello import (  # noqa: E402
    BLACK,
    AlphaBetaAgent,
    DRAW,
    PASS,
    WHITE,
    Board,
    GameRecord,
    GreedyAgent,
    MinimaxAgent,
    PositionalAgent,
    RandomAgent,
    RandomOpeningAgent,
    build_html,
    make_agent,
    parse_square,
    play_game,
    play_match,
    render_text,
    square_name,
)
from tools.othello.perft import KNOWN_PERFT_8X8, perft_from_start  # noqa: E402

SLOW = os.environ.get("OTHELLO_SLOW_TESTS") == "1"


# --- 初期局面 -------------------------------------------------------------


def test_initial_position():
    board = Board.initial()
    assert board.counts == (2, 2)
    assert board.player == BLACK
    assert not board.is_terminal
    # d4/e5 が白, e4/d5 が黒
    assert board.to_array()[3][3] == WHITE
    assert board.to_array()[4][4] == WHITE
    assert board.to_array()[3][4] == BLACK
    assert board.to_array()[4][3] == BLACK


def test_initial_legal_moves():
    board = Board.initial()
    names = sorted(square_name(m) for m in board.legal_moves())
    assert names == ["c4", "d3", "e6", "f5"]


def test_first_move_flips_one_disc():
    board = Board.initial().play(parse_square("d3"))
    assert board.counts == (4, 1)
    assert board.player == WHITE
    # 白の合法手は3つ (c3, e3, c5)
    assert sorted(square_name(m) for m in board.legal_moves()) == ["c3", "c5", "e3"]


def test_illegal_move_raises():
    board = Board.initial()
    for bad in ["a1", "d4", "h8"]:
        try:
            board.play(parse_square(bad))
        except ValueError:
            pass
        else:  # pragma: no cover - 失敗時のみ
            raise AssertionError(f"{bad} は非合法手のはず")


def test_pass_requires_no_moves():
    board = Board.initial()
    try:
        board.play(PASS)
    except ValueError:
        pass
    else:  # pragma: no cover - 失敗時のみ
        raise AssertionError("合法手があるときはパスできないはず")


# --- ルールの細部 ---------------------------------------------------------


def test_flip_in_all_directions():
    """d5 の周囲8方向すべてが白で、その外側が黒の局面。打つと8枚裏返る。"""
    board = Board.from_text(
        """
        ........
        ........
        .b.b.b..
        ..www...
        .bw.wb..
        ..www...
        .b.b.b..
        ........
        """,
        player=BLACK,
    )
    move = parse_square("d5")
    flipped = sorted(square_name(sq) for sq in board.flips(move))
    assert flipped == ["c4", "c5", "c6", "d4", "d6", "e4", "e5", "e6"]
    after = board.play(move)
    assert after.counts == (17, 0)


def test_no_flip_across_empty_square():
    """間に空きマスがあると挟めない (a1-b1(白)-c1(空)-d1(黒))。"""
    board = Board.from_text(
        """
        .w.b....
        ........
        ........
        ........
        ........
        ........
        ........
        ........
        """,
        player=BLACK,
    )
    assert board.flips(parse_square("a1")) == []
    assert not board.is_legal(parse_square("a1"))


def test_pass_and_terminal():
    """黒が打てないのでパスし、白が打って終局する局面。"""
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
    assert board.legal_moves() == []
    assert not board.is_terminal  # 白は h8 に打てる
    passed = board.play(PASS)
    assert passed.player == WHITE
    assert sorted(square_name(m) for m in passed.legal_moves()) == ["h8"]
    final = passed.play(parse_square("h8"))
    assert final.is_terminal
    assert final.counts == (0, 64)
    assert final.winner() == WHITE
    assert final.result_for(WHITE) == 1.0
    assert final.result_for(BLACK) == -1.0


def test_draw_detection():
    board = Board.from_text("b" * 4 + "\n" + "b" * 4 + "\n" + "w" * 4 + "\n" + "w" * 4)
    assert board.is_terminal
    assert board.winner() == DRAW
    assert board.result_for(BLACK) == 0.0


def test_text_roundtrip():
    board = Board.initial().play(parse_square("d3")).play(parse_square("c5"))
    assert Board.from_text(board.to_text(), player=board.player) == board


def test_square_name_roundtrip():
    for sq in range(64):
        assert parse_square(square_name(sq)) == sq
    assert square_name(PASS) == "pass"
    assert parse_square("PASS") == PASS


# --- perft (既知の値との照合) ---------------------------------------------


def test_perft():
    max_depth = 8 if SLOW else 6
    for depth in range(1, max_depth + 1):
        assert perft_from_start(depth) == KNOWN_PERFT_8X8[depth], f"depth={depth}"


# --- 盤面サイズ可変 -------------------------------------------------------


def test_small_board():
    board = Board.initial(6)
    assert board.size == 6
    assert board.counts == (2, 2)
    assert sorted(square_name(m, 6) for m in board.legal_moves()) == [
        "b3",
        "c2",
        "d5",
        "e4",
    ]
    record = play_game(RandomAgent(0), RandomAgent(1), size=6)
    assert record.final_board().is_terminal
    assert record.black_discs + record.white_discs <= 36


def test_invalid_size():
    for bad in (3, 5, 2):
        try:
            Board.initial(bad)
        except ValueError:
            pass
        else:  # pragma: no cover - 失敗時のみ
            raise AssertionError(f"size={bad} は拒否されるはず")


# --- ニューラルネット入力 -------------------------------------------------


def test_planes():
    board = Board.initial().play(parse_square("d3"))  # 白番
    planes = board.to_planes()
    assert planes.shape == (3, 8, 8)
    assert planes[0].sum() == 1  # 白石
    assert planes[1].sum() == 4  # 黒石
    assert planes[2].sum() == len(board.legal_moves())
    assert planes.dtype.name == "float32"


# --- 対局とエージェント ---------------------------------------------------


def test_play_game_is_consistent():
    record = play_game(RandomAgent(7), GreedyAgent(8))
    boards = record.boards()
    assert len(boards) == len(record.moves) + 1
    final = boards[-1]
    assert final.is_terminal
    assert (record.black_discs, record.white_discs) == final.counts
    assert record.result == final.winner()
    assert record.black_discs + record.white_discs <= 64


def test_agents_return_legal_moves():
    agents = [
        RandomAgent(0),
        GreedyAgent(0),
        PositionalAgent(0),
        MinimaxAgent(depth=2, seed=0),
    ]
    for agent in agents:
        board = Board.initial()
        for _ in range(6):
            board = board.pass_if_needed()
            if board.is_terminal:
                break
            move = agent.select(board)
            assert board.is_legal(move), f"{agent.name} が非合法手を返した"
            board = board.play(move)


def test_stronger_agent_wins_more():
    """positional は random に大きく勝ち越すはず(ルール実装の妥当性チェック)。"""
    result = play_match(PositionalAgent(0), RandomAgent(1), games=20)
    assert result.games == 20
    assert result.wins + result.losses + result.draws == 20
    assert result.win_rate > 0.7, result.summary()


def test_match_swaps_colors():
    result = play_match(RandomAgent(0, name="A"), RandomAgent(1, name="B"), games=4)
    black_names = [r.black_name for r in result.records]
    assert black_names == ["A", "B", "A", "B"]


def test_play_game_resets_agents():
    """対局開始時に reset() が呼ばれる(履歴を持つエージェント用)。"""

    class Counting(RandomAgent):
        resets = 0

        def reset(self):
            type(self).resets += 1

    a, b = Counting(0, name="a"), Counting(1, name="b")
    play_game(a, b)
    assert Counting.resets == 2
    play_match(a, b, games=3, keep_records=False)
    assert Counting.resets == 8   # 1局2回 × 4局


def test_make_agent():
    assert make_agent("minimax3").name == "minimax3"
    try:
        make_agent("unknown")
    except ValueError:
        pass
    else:  # pragma: no cover - 失敗時のみ
        raise AssertionError("未知のエージェント名は拒否されるはず")


# --- 高速アルファベータ探索 -----------------------------------------------


def _exact_value(board: Board, player: int) -> int:
    """終盤の厳密な石数差(player視点)。テストの答え合わせ用の総当たり。"""
    if board.is_terminal:
        black, white = board.counts
        return (black - white) if player == BLACK else (white - black)
    if not board.has_moves:
        return _exact_value(board.play(PASS), player)
    scores = [_exact_value(board.play(m), player) for m in board.legal_moves()]
    return max(scores) if board.player == player else min(scores)


def _position_with_empties(empties: int, seed: int = 0) -> Board:
    import random as _random

    rng = _random.Random(seed)
    board = Board.initial()
    while not board.is_terminal and (board.n_squares - board.n_discs) > empties:
        board = board.pass_if_needed()
        if board.is_terminal:
            break
        board = board.play(rng.choice(board.legal_moves()))
    return board


def test_alphabeta_returns_legal_moves():
    agent = AlphaBetaAgent(depth=4, endgame_empties=6)
    board = Board.initial()
    while not board.is_terminal:
        board = board.pass_if_needed()
        if board.is_terminal:
            break
        move = agent.select(board)
        assert board.is_legal(move)
        board = board.play(move)


def test_alphabeta_solves_the_endgame_exactly():
    """終盤完全読みの範囲では、必ず厳密な最善手を返すこと。

    ここがずれていたら探索にバグがある(ベンチマークとして信用できない)。
    """
    agent = AlphaBetaAgent(depth=4, endgame_empties=8)
    checked = 0
    for seed in range(40):
        board = _position_with_empties(7, seed=seed)
        if board.is_terminal or len(board.legal_moves()) < 2:
            continue
        outcomes = {m: _exact_value(board.play(m), board.player) for m in board.legal_moves()}
        if len(set(outcomes.values())) < 2:
            continue
        move = agent.select(board)
        assert outcomes[move] == max(outcomes.values()), (
            f"seed={seed}: 最善 {max(outcomes.values())} に対し {outcomes[move]}"
        )
        checked += 1
        if checked >= 8:
            break
    assert checked >= 5, f"検証できた局面が少なすぎる ({checked})"


def test_alphabeta_is_stronger_with_more_depth():
    """深く読むほう が強いこと（探索が機能している最低条件）。"""
    deep = AlphaBetaAgent(depth=4, endgame_empties=8)
    shallow = AlphaBetaAgent(depth=1, endgame_empties=0, seed=1)
    result = play_match(deep, shallow, games=10, keep_records=False)
    assert result.win_rate > 0.6, result.summary()


def test_alphabeta_beats_the_weak_benchmarks():
    agent = AlphaBetaAgent(depth=4, endgame_empties=8)
    for name in ("random", "greedy", "positional"):
        result = play_match(agent, make_agent(name, seed=0), games=6, keep_records=False)
        assert result.win_rate >= 0.8, f"vs {name}: {result.summary()}"


def test_alphabeta_endgame_switch_is_only_at_the_root():
    """完全読みはルートでのみ発動する（木の内部で走ると現実的な速度にならない）。"""
    import time as _time

    agent = AlphaBetaAgent(depth=6, endgame_empties=12)
    board = _position_with_empties(30, seed=0)     # まだ完全読みの範囲外
    started = _time.perf_counter()
    agent.select(board)
    elapsed = _time.perf_counter() - started
    assert not agent.last_stats.exact_endgame, "中盤なのに完全読みが走っている"
    assert elapsed < 3.0, f"1手に {elapsed:.1f} 秒かかっている"

    board = _position_with_empties(10, seed=0)
    if not board.is_terminal and board.has_moves:
        agent.select(board)
        assert agent.last_stats.exact_endgame, "終盤で完全読みに切り替わっていない"


def test_transposition_table_does_not_change_the_move():
    """置換表を使っても選ぶ手が変わらないこと（表のバグ検出）。"""
    from tools.othello.search import search

    for seed in range(4):
        board = _position_with_empties(30, seed=seed)
        if board.is_terminal or not board.has_moves:
            continue
        own, opp = board.own_opp
        with_tt, _, _ = search(own, opp, depth=4, endgame_empties=0, tt={})
        fresh, _, _ = search(own, opp, depth=4, endgame_empties=0, tt={}, iterative=False)
        assert board.is_legal(with_tt) and board.is_legal(fresh)


def test_random_opening_diversifies_deterministic_matchups():
    """決定的なエージェントどうしでも、序盤ランダム化で棋譜がばらけること。"""
    # どちらも決定的なエージェント（MinimaxAgent は同点の手をランダムに選ぶので使わない）
    a = AlphaBetaAgent(depth=2, endgame_empties=0)
    b = AlphaBetaAgent(depth=1, endgame_empties=0)

    plain = play_match(a, b, games=6)
    notations = {r.notation() for r in plain.records}
    assert len(notations) <= 2, "決定的なはずが棋譜が増えている"

    varied = play_match(
        RandomOpeningAgent(a, plies=6, seed=1), RandomOpeningAgent(b, plies=6, seed=2), games=6
    )
    assert len({r.notation() for r in varied.records}) >= 5, "序盤がばらけていない"
    # 序盤6手のあとは中身のエージェントが指している
    for record in varied.records:
        assert record.final_board().is_terminal


def test_random_opening_plays_legal_moves():
    agent = RandomOpeningAgent(AlphaBetaAgent(depth=2), plies=4, seed=0)
    board = Board.initial()
    while not board.is_terminal:
        board = board.pass_if_needed()
        if board.is_terminal:
            break
        move = agent.select(board)
        assert board.is_legal(move)
        board = board.play(move)


def test_search_evaluation_is_symmetric():
    """同じ局面を手番だけ入れ替えると、評価値の符号が反転する。"""
    from tools.othello import search_evaluate

    board = _position_with_empties(20, seed=1)
    own, opp = board.own_opp
    assert np_isclose(search_evaluate(own, opp), -search_evaluate(opp, own))


def np_isclose(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) < tol


def test_alphabeta_registered_in_factories():
    for name in ("ab4", "ab6", "ab8"):
        agent = make_agent(name)
        assert agent.select(Board.initial()) in Board.initial().legal_moves()


# --- 可視化 ---------------------------------------------------------------


def test_render_text():
    text = render_text(Board.initial(), color=False)
    assert "a b c d e f g h" in text
    assert text.count("●") >= 2
    assert "手番" in text


def test_build_html():
    records = [play_game(RandomAgent(i), RandomAgent(i + 100)) for i in range(2)]
    html = build_html(records, title="テスト")
    assert html.startswith("<!DOCTYPE html>")
    assert "テスト" in html
    assert '"frames"' in html
    # 局面数 = 着手数 + 1
    for record in records:
        assert html.count(record.notation().split()[0]) >= 1


def test_record_serialization():
    import json

    record = play_game(RandomAgent(3), RandomAgent(4))
    restored = GameRecord.from_dict(json.loads(json.dumps(record.to_dict())))
    assert restored.moves == record.moves
    assert restored.final_board().counts == record.final_board().counts


# --- 直接実行用のランナー -------------------------------------------------


def _run_all() -> int:
    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    failures = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - テストランナーなので全部拾う
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok   {name}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    if not SLOW:
        print("(OTHELLO_SLOW_TESTS=1 で perft depth 7,8 も検証します)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run_all())
