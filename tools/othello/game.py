"""対局の進行と棋譜(GameRecord)の管理。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, Protocol

from .board import BLACK, DEFAULT_SIZE, DRAW, PASS, WHITE, Board, square_name


class Agent(Protocol):
    """エージェントの最小インターフェース。"""

    name: str

    def select(self, board: Board) -> int:
        """合法手のマス番号を1つ返す。"""

    def reset(self) -> None:
        """対局開始時に呼ばれる(任意)。履歴を持つエージェント用。"""


#: on_step(board_after_move, move, ply) 形式のコールバック
StepHook = Callable[[Board, int, int], None]


@dataclass
class GameRecord:
    """1局分の棋譜。パスは PASS(-1) として moves に含める。"""

    moves: list[int]
    size: int = DEFAULT_SIZE
    black_name: str = "black"
    white_name: str = "white"
    black_discs: int = 0
    white_discs: int = 0
    result: int = DRAW  # BLACK / WHITE / DRAW
    meta: dict = field(default_factory=dict)

    # -- 参照 --------------------------------------------------------------

    @property
    def n_moves(self) -> int:
        """パスを除いた着手数。"""
        return sum(1 for m in self.moves if m != PASS)

    def winner_name(self) -> str:
        if self.result == BLACK:
            return self.black_name
        if self.result == WHITE:
            return self.white_name
        return "draw"

    def replay(self) -> Iterator[Board]:
        """初期局面から終局まで、各手を打った後の局面を順に返す。"""
        board = Board.initial(self.size)
        yield board
        for move in self.moves:
            board = board.play(move)
            yield board

    def boards(self) -> list[Board]:
        return list(self.replay())

    def final_board(self) -> Board:
        return self.boards()[-1]

    def notation(self) -> str:
        """"d3 c5 f6 ..." 形式の棋譜文字列。"""
        return " ".join(square_name(m, self.size) for m in self.moves)

    def summary(self) -> str:
        outcome = {BLACK: "黒の勝ち", WHITE: "白の勝ち"}.get(self.result, "引き分け")
        return (
            f"{self.black_name}(黒) {self.black_discs} - "
            f"{self.white_discs} {self.white_name}(白)  {outcome}  "
            f"{self.n_moves}手"
        )

    # -- 入出力 ------------------------------------------------------------

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "GameRecord":
        return cls(**data)


def save_records(records: Iterable[GameRecord], path: str | Path) -> Path:
    """棋譜をJSON Lines形式で保存する。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
    return path


def load_records(path: str | Path) -> list[GameRecord]:
    with Path(path).open(encoding="utf-8") as f:
        return [GameRecord.from_dict(json.loads(line)) for line in f if line.strip()]


# --------------------------------------------------------------------------
# 対局
# --------------------------------------------------------------------------


def play_game(
    black_agent: Agent,
    white_agent: Agent,
    *,
    size: int = DEFAULT_SIZE,
    on_step: StepHook | None = None,
    meta: dict | None = None,
) -> GameRecord:
    """1局プレイして棋譜を返す。

    打てる手が無い側は自動的にパスするので、エージェントは常に合法手だけを
    返せばよい。
    """
    board = Board.initial(size)
    moves: list[int] = []
    ply = 0

    # 履歴を持つエージェントのために、対局の開始を知らせる
    for agent in (black_agent, white_agent):
        if hasattr(agent, "reset"):
            agent.reset()

    while not board.is_terminal:
        if not board.has_moves:
            board = board.play(PASS)
            moves.append(PASS)
            ply += 1
            if on_step:
                on_step(board, PASS, ply)
            continue

        agent = black_agent if board.player == BLACK else white_agent
        move = agent.select(board)
        if not board.is_legal(move):
            raise ValueError(
                f"{getattr(agent, 'name', agent)} が非合法手を返しました: "
                f"{square_name(move, size)}"
            )
        board = board.play(move)
        moves.append(move)
        ply += 1
        if on_step:
            on_step(board, move, ply)

    black_discs, white_discs = board.counts
    return GameRecord(
        moves=moves,
        size=size,
        black_name=getattr(black_agent, "name", "black"),
        white_name=getattr(white_agent, "name", "white"),
        black_discs=black_discs,
        white_discs=white_discs,
        result=board.winner(),
        meta=dict(meta or {}),
    )


@dataclass
class MatchResult:
    """agent_a 視点でまとめた連続対局の結果。"""

    name_a: str
    name_b: str
    wins: int = 0
    losses: int = 0
    draws: int = 0
    records: list[GameRecord] = field(default_factory=list)

    @property
    def games(self) -> int:
        return self.wins + self.losses + self.draws

    @property
    def win_rate(self) -> float:
        """引き分けを0.5勝として数えた勝率。"""
        if self.games == 0:
            return 0.0
        return (self.wins + 0.5 * self.draws) / self.games

    def summary(self) -> str:
        return (
            f"{self.name_a} vs {self.name_b}: "
            f"{self.wins}勝 {self.losses}敗 {self.draws}分 "
            f"(勝率 {self.win_rate:.1%} / {self.games}局)"
        )


def play_match(
    agent_a: Agent,
    agent_b: Agent,
    games: int = 10,
    *,
    size: int = DEFAULT_SIZE,
    swap_colors: bool = True,
    on_step: StepHook | None = None,
    on_game: Callable[[GameRecord, int], None] | None = None,
    keep_records: bool = True,
) -> MatchResult:
    """agent_a と agent_b を games 局対戦させる。

    swap_colors=True なら1局ごとに先後を入れ替える(先手番の有利/不利を平均化)。
    強化学習エージェントの評価用。
    """
    result = MatchResult(
        name_a=getattr(agent_a, "name", "A"),
        name_b=getattr(agent_b, "name", "B"),
    )
    for i in range(games):
        a_is_black = (i % 2 == 0) or not swap_colors
        black, white = (agent_a, agent_b) if a_is_black else (agent_b, agent_a)
        record = play_game(
            black, white, size=size, on_step=on_step, meta={"game_index": i}
        )

        a_color = BLACK if a_is_black else WHITE
        if record.result == DRAW:
            result.draws += 1
        elif record.result == a_color:
            result.wins += 1
        else:
            result.losses += 1

        if keep_records:
            result.records.append(record)
        if on_game:
            on_game(record, i)
    return result
