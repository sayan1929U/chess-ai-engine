"""Tactics the engine must see (Phase 1, Step 7). Puzzles live in fixtures/phase1_tactics.json."""

import json
from pathlib import Path

import chess
import pytest

from chess_ai.engine import Engine
from chess_ai.types import MATE, SearchConfig

FIXTURE = Path(__file__).parent / "fixtures" / "phase1_tactics.json"
PUZZLES = json.loads(FIXTURE.read_text(encoding="utf-8-sig"))["puzzles"]


def cases():
    for puzzle in PUZZLES:
        for search in ("negamax", "minimax"):
            if search == "minimax" and puzzle["depth"] > 3:
                continue  # plain Minimax is too slow at depth 5 in Python
            yield pytest.param(puzzle, search, id=f"{puzzle['name']}-{search}")


@pytest.mark.parametrize("puzzle,search", list(cases()))
def test_puzzle_solved(puzzle: dict, search: str) -> None:
    board = chess.Board(puzzle["fen"])
    result = Engine(SearchConfig(max_depth=puzzle["depth"], search=search)).search(board)
    assert result.best_move is not None
    if "mate_in_plies" in puzzle:
        assert result.score == MATE - puzzle["mate_in_plies"]
        if puzzle["mate_in_plies"] == 1:
            board.push(result.best_move)
            assert board.is_checkmate()
    else:
        assert result.best_move.uci() in puzzle["moves"]


def test_avoids_one_move_blunder() -> None:
    # 2.g4?? would allow ...Qh4#. At depth 2 the engine must see it.
    board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2")
    result = Engine(SearchConfig(max_depth=2)).search(board)
    assert result.best_move != chess.Move.from_uci("g2g4")
    assert result.score > -MATE + 1000


def test_prefers_faster_mate() -> None:
    # Searching deeper than needed must still report the quickest mate (mate in 1).
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    result = Engine(SearchConfig(max_depth=3)).search(board)
    assert result.score == MATE - 1
    assert result.best_move == chess.Move.from_uci("a1a8")


def test_shallow_search_misses_deep_mate() -> None:
    # A mate in 3 needs 5 plies; at depth 3 the engine must NOT claim to see it.
    board = chess.Board("8/8/8/k7/3K4/8/8/3R4 w - - 0 1")
    result = Engine(SearchConfig(max_depth=3)).search(board)
    assert result.score < MATE - 1000
