"""オセロのルールエンジンと可視化ツール。

強化学習エージェントを載せるための土台。

    from tools.othello import Board, play_game, RandomAgent, write_html

    record = play_game(RandomAgent(0), RandomAgent(1))
    print(record.summary())
    write_html(record, "game.html")
"""

from .agents import (
    AGENT_FACTORIES,
    AlphaBetaAgent,
    BaseAgent,
    FunctionAgent,
    GreedyAgent,
    HumanAgent,
    MinimaxAgent,
    PositionalAgent,
    RandomAgent,
    RandomOpeningAgent,
    make_agent,
)
from .board import (
    BLACK,
    DEFAULT_SIZE,
    DRAW,
    EMPTY,
    PASS,
    WHITE,
    Board,
    bits_to_squares,
    parse_square,
    square_name,
)
from .game import (
    Agent,
    GameRecord,
    MatchResult,
    load_records,
    play_game,
    play_match,
    save_records,
)
from .perft import perft, perft_from_start
from .render import TerminalWatcher, print_board, render_text
from .search import evaluate as search_evaluate
from .search import search as alphabeta_search
from .viewer import build_html, write_html

__all__ = [
    "AGENT_FACTORIES",
    "AlphaBetaAgent",
    "Agent",
    "BLACK",
    "BaseAgent",
    "Board",
    "DEFAULT_SIZE",
    "DRAW",
    "EMPTY",
    "FunctionAgent",
    "GameRecord",
    "GreedyAgent",
    "HumanAgent",
    "MatchResult",
    "MinimaxAgent",
    "PASS",
    "PositionalAgent",
    "RandomAgent",
    "RandomOpeningAgent",
    "TerminalWatcher",
    "WHITE",
    "bits_to_squares",
    "build_html",
    "load_records",
    "make_agent",
    "parse_square",
    "perft",
    "perft_from_start",
    "play_game",
    "play_match",
    "print_board",
    "render_text",
    "save_records",
    "alphabeta_search",
    "search_evaluate",
    "square_name",
    "write_html",
]
