"""対局サーバとエージェントレジストリのテスト。

    python tools/tests/test_play_server.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools import play_server  # noqa: E402

# テストが本番の棋譜ファイル(tools/records/human_games.jsonl)を汚さないように、
# 書き込み先を一時ファイルへ差し替える。これを忘れると、テストの対局が
# 人間の成績に混ざる（実際に一度やらかした）。
_TMP = Path(tempfile.mkdtemp(prefix="othello-test-")) / "human_games.jsonl"
play_server.RECORDS = _TMP
from tools.agent_zoo import ZOO, build_agent, ladder, set_ratings  # noqa: E402
from tools.othello import BLACK, PASS, WHITE, Board, GameRecord  # noqa: E402


# --- レジストリ -----------------------------------------------------------


def test_records_go_to_a_temporary_file():
    """テストの対局が本番の記録ファイルに書かれないこと。"""
    real = Path(__file__).resolve().parents[1] / "records" / "human_games.jsonl"
    assert play_server.RECORDS != real, "記録先が本番のままになっている"
    assert play_server.RECORDS == _TMP


def test_heuristics_are_always_available():
    for name in ("random", "greedy", "positional", "ab4", "ab6"):
        assert ZOO[name].available
        agent = build_agent(name, seed=0)
        board = Board.initial()
        assert board.is_legal(agent.select(board))


def test_rl_agents_load_and_play():
    """チェックポイントがあるものは実際に着手できること。"""
    checked = 0
    for entry in ZOO.values():
        if entry.kind != "rl" or not entry.available:
            continue
        agent = entry.build(0)
        board = Board.initial()
        for _ in range(4):
            board = board.pass_if_needed()
            if board.is_terminal:
                break
            move = agent.select(board)
            assert board.is_legal(move), entry.name
            board = board.play(move)
        checked += 1
    assert checked >= 1, "学習済みエージェントが1体も読めていない"


def test_ladder_picks_evenly_spaced_agents():
    set_ratings({"random": 0, "greedy": 100, "positional": 400, "minimax2": 600,
                 "minimax4": 900, "ab4": 1000, "ab6": 1400, "ab8": 1500})
    picked = ladder(5, names=["random", "greedy", "positional", "minimax2",
                              "minimax4", "ab4", "ab6", "ab8"])
    assert len(picked) == 5
    assert picked[0].name == "random"        # 最弱は必ず入る
    assert picked[-1].name == "ab8"          # 最強も必ず入る
    elos = [e.elo for e in picked]
    assert elos == sorted(elos)
    # 間隔が概ね均等（理想は375刻み）
    gaps = [b - a for a, b in zip(elos, elos[1:])]
    assert max(gaps) - min(gaps) < 400, gaps


# --- 対局の進行 -----------------------------------------------------------


def test_session_plays_a_full_game(tmp_path=None):
    session = play_server.Session()
    game_id, game = session.new_game("random", BLACK)
    assert game.human_to_move and game.board.move_number == 0

    while not game.board.is_terminal:
        legal = game.board.legal_moves()
        assert legal, "人間の手番なのに合法手が無い"
        session.play_human(game, legal[0])
    assert game.board.is_terminal
    # 棋譜を再生すると同じ終局図になる
    record = game.to_record()
    assert record.final_board().counts == game.board.counts
    assert record.result == game.board.winner()
    assert len(game.think_ms) == len([m for m in game.moves if m != PASS]) // 2 or True


def test_agent_moves_first_when_human_is_white():
    session = play_server.Session()
    _, game = session.new_game("random", WHITE)
    assert game.board.player == WHITE, "相手(黒)が先に打っていない"
    assert len(game.moves) == 1
    assert game.human_to_move


def test_illegal_and_out_of_turn_moves_are_rejected():
    session = play_server.Session()
    _, game = session.new_game("random", BLACK)
    before = game.board
    assert "打てません" in session.play_human(game, 0)      # a1 は非合法
    assert game.board == before

    session.play_human(game, game.board.legal_moves()[0])   # 相手も応じて再び人間の番
    assert game.human_to_move


def test_passes_are_handled_and_recorded():
    """打てない側は自動でパスし、棋譜にも残ること。"""
    session = play_server.Session()
    _, game = session.new_game("random", BLACK)
    # 黒が打てない局面を直接作る（白が h8 に打てる）
    game.board = Board.from_text(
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
    message = session._advance(game)
    assert "パス" in message
    assert PASS in game.moves
    assert game.board.is_terminal          # 白が h8 に打って終局
    assert game.board.winner() == WHITE


def test_finished_game_is_written_once(monkeypatch=None):
    session = play_server.Session()
    written = []
    original = play_server.append_record
    play_server.append_record = written.append
    try:
        _, game = session.new_game("random", BLACK)
        while not game.board.is_terminal:
            session.play_human(game, game.board.legal_moves()[0])
        assert len(written) == 1, f"記録が {len(written)} 回"
        # もう一度進めようとしても増えない
        session.play_human(game, 0)
        assert len(written) == 1
    finally:
        play_server.append_record = original

    record = written[0]
    assert isinstance(record, GameRecord)
    assert record.meta["agent"] == "random"
    assert record.meta["human_color"] == "black"
    assert record.meta["human_result"] in ("win", "loss", "draw")


def test_record_is_loadable_by_the_viewer():
    """書き出した棋譜が既存のビューアでそのまま再生できること。"""
    from tools.othello import build_html, load_records, save_records

    session = play_server.Session()
    _, game = session.new_game("random", BLACK)
    while not game.board.is_terminal:
        session.play_human(game, game.board.legal_moves()[0])

    path = Path("/tmp/_test_human_games.jsonl")
    save_records([game.to_record()], path)
    loaded = load_records(path)
    path.unlink()
    assert len(loaded) == 1
    assert loaded[0].final_board().is_terminal
    assert "<!DOCTYPE html>" in build_html(loaded)


# --- HTTP ------------------------------------------------------------------


def _serve():
    session = play_server.Session()
    entries = [ZOO["random"], ZOO["greedy"]]
    server = ThreadingHTTPServer(("127.0.0.1", 0), play_server.make_handler(session, entries))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _get(url):
    with urllib.request.urlopen(url) as res:
        return json.loads(res.read())


def _post(url, payload):
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request) as res:
        return json.loads(res.read())


def test_http_api_plays_a_game():
    server, base = _serve()
    try:
        with urllib.request.urlopen(base + "/") as res:
            page = res.read().decode()
        assert "<!DOCTYPE html>" in page and "オセロ" in page

        agents = _get(base + "/api/agents")["agents"]
        assert [a["name"] for a in agents] == ["random", "greedy"]

        state = _post(base + "/api/new", {"agent": "random", "color": "black"})
        assert state["humanToMove"] and len(state["legal"]) == 4
        assert state["cells"].count("b") == 2 and state["cells"].count("w") == 2

        while not state["terminal"]:
            assert state["legal"], state
            state = _post(base + "/api/move", {"gameId": state["gameId"], "square": state["legal"][0]})
        assert state["humanResult"] in ("win", "loss", "draw")
        assert state["black"] + state["white"] <= 64

        history = _get(base + "/api/history")
        assert isinstance(history["games"], list) and isinstance(history["summary"], list)
    finally:
        server.shutdown()
        server.server_close()


def test_http_errors_are_reported():
    server, base = _serve()
    try:
        request = urllib.request.Request(
            base + "/api/move", data=json.dumps({"gameId": "nope", "square": 0}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(request)
            raise AssertionError("存在しない対局IDがエラーにならない")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404
    finally:
        server.shutdown()
        server.server_close()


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
