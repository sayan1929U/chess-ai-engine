"""Phase 2 Step 2: iterative deepening with a time limit."""

from __future__ import annotations

import json
import time
from pathlib import Path

import chess
import pytest

from chess_ai.engine import Engine
from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.search.iterative import iterative_deepening
from chess_ai.search.negamax import negamax
from chess_ai.types import MATE_BOUND, SearchConfig

ROOT = Path(__file__).parents[1]
POSITIONS = json.loads(
    (ROOT / "experiments/benchmarks/positions.json").read_text(encoding="utf-8-sig")
)["positions"]
FENS = [p["fen"] for p in POSITIONS]
TACTICS = json.loads((ROOT / "tests/fixtures/phase1_tactics.json").read_text(encoding="utf-8-sig"))


@pytest.mark.parametrize("fen", FENS)
def test_same_score_as_fixed_depth(fen: str) -> None:
    ev = MaterialEvaluator()
    fixed = negamax(chess.Board(fen), 3, ev)
    deepened = iterative_deepening(chess.Board(fen), 3, ev)
    assert deepened.score == fixed.score
    assert 1 <= deepened.depth <= 3  # stops early when a forced mate is found


@pytest.mark.parametrize("order", [False, True])
def test_move_is_legal_and_board_untouched(order: bool) -> None:
    board = chess.Board(FENS[1])
    before = board.fen()
    result = iterative_deepening(board, 3, MaterialEvaluator(), order=order)
    assert result.best_move in board.legal_moves
    assert board.fen() == before


def test_time_limit_is_respected_and_returns_a_move() -> None:
    board = chess.Board(FENS[1])  # kiwipete: depth 20 is impossible in the time
    before = board.fen()
    start = time.perf_counter()
    result = iterative_deepening(board, 20, MaterialEvaluator(), time_limit=0.3)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.5
    assert 1 <= result.depth < 20
    assert board.fen() == before  # a timed-out search must restore the board
    assert result.best_move in board.legal_moves


def test_tiny_time_limit_still_completes_depth_one() -> None:
    board = chess.Board()
    result = iterative_deepening(board, 6, MaterialEvaluator(), time_limit=0.0)
    assert result.depth >= 1
    assert result.best_move in board.legal_moves


def test_stops_early_when_mate_is_found() -> None:
    puzzle = next(p for p in TACTICS["puzzles"] if p["name"] == "scholars_mate_in_1")
    result = iterative_deepening(chess.Board(puzzle["fen"]), 6, MaterialEvaluator())
    assert result.score > MATE_BOUND
    assert result.depth < 6


def test_game_over_position_returns_no_move() -> None:
    board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")  # black is stalemated
    result = iterative_deepening(board, 3, MaterialEvaluator())
    assert result.best_move is None
    assert result.score == 0


def test_deadline_none_keeps_baseline_node_count() -> None:
    assert negamax(chess.Board(), 3, MaterialEvaluator()).nodes == 581


def test_engine_flag_and_time_limit() -> None:
    board = chess.Board(FENS[1])
    cfg = SearchConfig(
        max_depth=20, use_ordering=True, use_iterative_deepening=True, time_limit=0.3
    )
    start = time.perf_counter()
    result = Engine(cfg).search(board)
    assert time.perf_counter() - start < 1.5
    assert result.best_move in board.legal_moves


def test_engine_rejects_iterative_with_minimax() -> None:
    with pytest.raises(ValueError):
        Engine(SearchConfig(search="minimax", use_iterative_deepening=True))
