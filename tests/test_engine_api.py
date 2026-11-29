"""Engine facade (Phase 1, Step 5)."""

import chess
import pytest

from chess_ai.engine import Engine
from chess_ai.types import SearchConfig


def test_default_engine_returns_legal_move() -> None:
    board = chess.Board()
    result = Engine().search(board)
    assert result.best_move in board.legal_moves
    assert result.nodes > 0
    assert result.depth == SearchConfig().max_depth
    assert result.pv == [result.best_move]


def test_engine_honours_max_depth() -> None:
    for depth in (1, 2, 3):
        assert Engine(SearchConfig(max_depth=depth)).search(chess.Board()).depth == depth


def test_search_does_not_modify_callers_board() -> None:
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    before = board.fen(), list(board.move_stack)
    Engine(SearchConfig(max_depth=2)).search(board)
    assert (board.fen(), list(board.move_stack)) == before


def test_nps_is_positive() -> None:
    assert Engine(SearchConfig(max_depth=2)).search(chess.Board()).nps > 0


def test_both_searchers_agree_through_the_facade() -> None:
    board = chess.Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
    mm = Engine(SearchConfig(max_depth=2, search="minimax")).search(board)
    ab = Engine(SearchConfig(max_depth=2, search="negamax")).search(board)
    assert (mm.score, mm.best_move) == (ab.score, ab.best_move)
    assert ab.nodes < mm.nodes


def test_unknown_evaluator_rejected() -> None:
    with pytest.raises(ValueError, match="not available yet"):
        Engine(SearchConfig(evaluator="neural"))


def test_unknown_search_rejected() -> None:
    with pytest.raises(ValueError, match="not available yet"):
        Engine(SearchConfig(search="pvs"))
