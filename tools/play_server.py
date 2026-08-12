"""ブラウザでエージェントと対局するためのローカルサーバ。

    python -m tools.play_server            # http://127.0.0.1:8000 を開く
    python -m tools.play_server --port 8080 --no-open

標準ライブラリだけで動く（http.server）。人間が打つ → 相手が返す、を繰り返す。
終局した対局は `tools/records/human_games.jsonl` に追記され、既存のビューアで
そのまま再生できる。

    python -m tools.othello.cli show tools/records/human_games.jsonl --html games.html --open

■ 記録するもの
盤面の履歴（棋譜）、勝敗、石数、相手の名前、人間の手番、**1手ごとの思考時間**。
待ったは実装していない。人間の実力を測るのが目的なので、やり直せると測定にならない。
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from tools.agent_zoo import ZOO, build_agent, ladder, load_ratings
from tools.othello import BLACK, DRAW, PASS, WHITE, Board, GameRecord, save_records, square_name
from tools.play_ui import PAGE

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "tools" / "records" / "human_games.jsonl"


# --------------------------------------------------------------------------
# 対局の状態
# --------------------------------------------------------------------------


@dataclass
class Game:
    agent_name: str
    human_color: int
    size: int = 8
    board: Board = None            # type: ignore[assignment]
    moves: list[int] = field(default_factory=list)
    think_ms: list[int] = field(default_factory=list)
    started: float = field(default_factory=time.time)
    last_move: int | None = None
    agent_moves: list[int] = field(default_factory=list)
    saved: bool = False

    def __post_init__(self) -> None:
        if self.board is None:
            self.board = Board.initial(self.size)

    @property
    def agent_color(self) -> int:
        return -self.human_color

    @property
    def human_to_move(self) -> bool:
        return self.board.player == self.human_color and not self.board.is_terminal

    def state(self, message: str = "") -> dict:
        board = self.board
        cells = []
        for square in range(board.n_squares):
            bit = 1 << square
            cells.append("b" if board.black & bit else "w" if board.white & bit else ".")
        black, white = board.counts
        legal = board.legal_moves() if self.human_to_move else []
        return {
            "cells": "".join(cells),
            "size": board.size,
            "player": board.player,
            "humanColor": self.human_color,
            "agentColor": self.agent_color,
            "agentName": self.agent_name,
            "agentLabel": ZOO[self.agent_name].label if self.agent_name in ZOO else self.agent_name,
            "legal": legal,
            "humanToMove": self.human_to_move,
            "black": black,
            "white": white,
            "moveNumber": board.move_number,
            "lastMove": self.last_move,
            "agentMoves": self.agent_moves[-1:],
            "terminal": board.is_terminal,
            "winner": board.winner() if board.is_terminal else 0,
            "humanResult": (
                None if not board.is_terminal
                else ("win" if board.winner() == self.human_color
                      else "draw" if board.winner() == DRAW else "loss")
            ),
            "notation": " ".join(square_name(m, board.size) for m in self.moves),
            "message": message,
        }

    def to_record(self) -> GameRecord:
        black, white = self.board.counts
        human_is_black = self.human_color == BLACK
        return GameRecord(
            moves=list(self.moves),
            size=self.size,
            black_name="人間" if human_is_black else ZOO[self.agent_name].label,
            white_name=ZOO[self.agent_name].label if human_is_black else "人間",
            black_discs=black,
            white_discs=white,
            result=self.board.winner(),
            meta={
                "agent": self.agent_name,
                "human_color": "black" if human_is_black else "white",
                "human_result": self.state()["humanResult"],
                "think_ms": self.think_ms,
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.started)),
                "duration_sec": round(time.time() - self.started, 1),
            },
        )


class Session:
    """対局の生成と進行。1プロセスに1つ。"""

    def __init__(self) -> None:
        self.games: dict[str, Game] = {}
        self.counter = 0
        self.lock = threading.Lock()
        self.agents: dict[str, object] = {}

    def agent(self, name: str):
        if name not in self.agents:
            self.agents[name] = build_agent(name, seed=int(time.time()) % 10_000)
        return self.agents[name]

    def new_game(self, agent_name: str, human_color: int, size: int = 8) -> tuple[str, Game]:
        if agent_name not in ZOO:
            raise KeyError(agent_name)
        with self.lock:
            self.counter += 1
            game_id = f"g{self.counter}"
            game = Game(agent_name=agent_name, human_color=human_color, size=size)
            self.games[game_id] = game
        agent = self.agent(agent_name)
        if hasattr(agent, "reset"):
            agent.reset()
        self._advance(game)            # 相手が先手なら先に打たせる
        return game_id, game

    def play_human(self, game: Game, square: int) -> str:
        """人間の着手を適用し、続けて相手に打たせる。"""
        if game.board.is_terminal:
            return "対局は終わっています"
        if not game.human_to_move:
            return "あなたの手番ではありません"
        if not game.board.is_legal(square):
            return "そこには打てません"

        elapsed = int((time.time() - getattr(game, "_turn_started", time.time())) * 1000)
        game.think_ms.append(max(elapsed, 0))
        game.board = game.board.play(square)
        game.moves.append(square)
        game.last_move = square
        return self._advance(game)

    def _advance(self, game: Game) -> str:
        """人間の番が来るまで（またはが終局まで）進める。"""
        messages = []
        while not game.board.is_terminal:
            if not game.board.has_moves:              # 打てない側は自動でパス
                who = "あなた" if game.board.player == game.human_color else "相手"
                game.board = game.board.play(PASS)
                game.moves.append(PASS)
                messages.append(f"{who}は打てないのでパスしました")
                continue
            if game.board.player == game.human_color:
                break
            move = self.agent(game.agent_name).select(game.board)
            game.board = game.board.play(move)
            game.moves.append(move)
            game.last_move = move
            game.agent_moves.append(move)

        game._turn_started = time.time()              # 人間の思考時間の起点
        if game.board.is_terminal and not game.saved:
            game.saved = True
            append_record(game.to_record())
        return " / ".join(messages)


def append_record(record: GameRecord) -> None:
    RECORDS.parent.mkdir(parents=True, exist_ok=True)
    with RECORDS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def load_history(limit: int = 200) -> list[dict]:
    if not RECORDS.exists():
        return []
    rows = []
    with RECORDS.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            meta = data.get("meta", {})
            rows.append({
                "agent": meta.get("agent", "?"),
                "label": ZOO[meta["agent"]].label if meta.get("agent") in ZOO else meta.get("agent", "?"),
                "humanColor": meta.get("human_color"),
                "result": meta.get("human_result"),
                "black": data.get("black_discs"),
                "white": data.get("white_discs"),
                "startedAt": meta.get("started_at"),
                "moves": len([m for m in data.get("moves", []) if m != PASS]),
            })
    return rows[-limit:]


def summarize(rows: list[dict]) -> list[dict]:
    """相手ごとの成績。"""
    stats: dict[str, dict] = {}
    for row in rows:
        s = stats.setdefault(row["agent"], {"agent": row["agent"], "label": row["label"],
                                            "win": 0, "loss": 0, "draw": 0})
        if row["result"] in ("win", "loss", "draw"):
            s[row["result"]] += 1
    for s in stats.values():
        total = s["win"] + s["loss"] + s["draw"]
        s["games"] = total
        s["rate"] = (s["win"] + 0.5 * s["draw"]) / total if total else 0.0
        s["elo"] = ZOO[s["agent"]].elo if s["agent"] in ZOO else None
    return sorted(stats.values(), key=lambda s: (s["elo"] is None, s["elo"] or 0))


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------


def make_handler(session: Session, entries: list) -> type[BaseHTTPRequestHandler]:
    agent_list = [
        {"name": e.name, "label": e.label, "kind": e.kind,
         "description": e.description, "elo": None if e.elo is None else round(e.elo)}
        for e in entries
    ]

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:      # アクセスログは出さない
            pass

        def _send(self, payload, status: int = 200, content_type: str = "application/json") -> None:
            body = (payload if isinstance(payload, bytes)
                    else json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            self.send_response(status)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(length) or b"{}")

        def do_GET(self) -> None:                  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send(PAGE.encode("utf-8"), content_type="text/html")
            elif path == "/api/agents":
                self._send({"agents": agent_list})
            elif path == "/api/history":
                rows = load_history()
                self._send({"games": rows[::-1], "summary": summarize(rows)})
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self) -> None:                 # noqa: N802
            path = urlparse(self.path).path
            try:
                data = self._body()
                if path == "/api/new":
                    color = BLACK if data.get("color", "black") == "black" else WHITE
                    game_id, game = session.new_game(data["agent"], color)
                    self._send({"gameId": game_id, **game.state()})
                elif path == "/api/move":
                    game = session.games.get(data.get("gameId", ""))
                    if game is None:
                        self._send({"error": "対局が見つかりません"}, 404)
                        return
                    message = session.play_human(game, int(data["square"]))
                    self._send({"gameId": data["gameId"], **game.state(message)})
                elif path == "/api/resign":
                    game = session.games.get(data.get("gameId", ""))
                    if game is not None and not game.board.is_terminal:
                        game.saved = True          # 投了は記録しない
                    self._send({"ok": True})
                else:
                    self._send({"error": "not found"}, 404)
            except Exception as exc:               # noqa: BLE001 - 画面に出す
                self._send({"error": f"{type(exc).__name__}: {exc}"}, 400)

    return Handler


def select_agents(count: int, names: list[str] | None) -> list:
    load_ratings()
    if names:
        return [ZOO[n] for n in names if n in ZOO]
    picked = ladder(count)
    if picked:
        return picked
    # Elo がまだ無ければ、決め打ちの並びで返す
    fallback = ["random", "greedy", "positional", "ab4", "exp008-mcts64"]
    return [ZOO[n] for n in fallback if ZOO[n].available]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ブラウザでエージェントと対局する")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--agents", nargs="*", default=None, help="使うエージェント名（既定はEloで等間隔に5体）")
    parser.add_argument("--count", type=int, default=5, help="Eloで等間隔に選ぶ体数")
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args(argv)

    entries = select_agents(args.count, args.agents)
    session = Session()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(session, entries))
    url = f"http://{args.host}:{args.port}"

    print(f"対局サーバを起動しました: {url}")
    print("相手:")
    for entry in entries:
        elo = f"Elo {entry.elo:>5.0f}" if entry.elo is not None else "Elo   -  "
        print(f"  {elo}  {entry.label}  ({entry.name})")
    print(f"\n棋譜の記録先: {RECORDS}")
    print("停止は Ctrl-C")

    if not args.no_open:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n停止しました")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
