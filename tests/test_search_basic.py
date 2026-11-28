"""Minimax and Alpha-Beta must agree, and Alpha-Beta must be cheaper (Phase 1)."""

import chess
import pytest

from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.search.minimax import minimax
from chess_ai.search.negamax import negamax

FENS = [
    chess.STARTING_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",  # kiwipete
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "rnb1kbnr/pppp1ppp/8/4p3/4P2q/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1",
]


@pytest.mark.parametrize("fen", FENS)
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_alphabeta_matches_minimax(fen: str, depth: int) -> None:
    ev = MaterialEvaluator()
    mm = minimax(chess.Board(fen), depth, ev)
    ab = negamax(chess.Board(fen), depth, ev)
    assert ab.score == mm.score
    assert ab.best_move == mm.best_move
    assert ab.nodes <= mm.nodes


def test_alphabeta_searches_far_fewer_nodes() -> None:
    ev = MaterialEvaluator()
    board = chess.Board(FENS[1])  # kiwipete
    mm = minimax(board.copy(), 3, ev)
    ab = negamax(board.copy(), 3, ev)
    assert ab.nodes * 5 < mm.nodes


def test_invalid_depth_rejected() -> None:
    with pytest.raises(ValueError):
        negamax(chess.Board(), 0, MaterialEvaluator())
    with pytest.raises(ValueError):
        minimax(chess.Board(), 0, MaterialEvaluator())
