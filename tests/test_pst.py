"""Phase 2 Step 7: piece-square tables."""

from __future__ import annotations

import chess
import pytest

from chess_ai.engine import Engine
from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.evaluation.pst import PSTEvaluator
from chess_ai.types import SearchConfig

FENS = [
    chess.STARTING_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
]


def test_start_position_is_balanced() -> None:
    assert PSTEvaluator().evaluate(chess.Board()) == 0


@pytest.mark.parametrize("fen", FENS)
def test_colour_symmetry(fen: str) -> None:
    """Flipping the board and swapping colours must give the same score for the side to move."""
    board = chess.Board(fen)
    assert PSTEvaluator().evaluate(board) == PSTEvaluator().evaluate(board.mirror())


@pytest.mark.parametrize("fen", FENS)
def test_side_to_move_flips_the_sign(fen: str) -> None:
    white = chess.Board(fen)
    white.turn = chess.WHITE
    black = chess.Board(fen)
    black.turn = chess.BLACK
    assert PSTEvaluator().evaluate(white) == -PSTEvaluator().evaluate(black)


def test_centre_knight_beats_rim_knight() -> None:
    centre = chess.Board("4k3/8/8/8/3N4/8/8/4K3 w - - 0 1")
    rim = chess.Board("4k3/8/8/8/8/8/8/N3K3 w - - 0 1")
    assert PSTEvaluator().evaluate(centre) > PSTEvaluator().evaluate(rim)


def test_developing_a_knight_improves_the_score() -> None:
    board = chess.Board()
    board.push_uci("g1f3")
    board.push_uci("a7a6")
    assert PSTEvaluator().evaluate(board) > 0  # white to move, white better developed


def test_material_still_dominates() -> None:
    queen_up = chess.Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
    assert PSTEvaluator().evaluate(queen_up) > 800
    assert abs(PSTEvaluator().evaluate(queen_up) - MaterialEvaluator().evaluate(queen_up)) < 100


def test_engine_accepts_pst() -> None:
    board = chess.Board()
    result = Engine(SearchConfig(max_depth=2, evaluator="pst")).search(board)
    assert result.best_move in board.legal_moves
