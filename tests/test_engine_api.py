"""Engine facade and CLI helpers (Phase 1)."""

import chess
import pytest

from chess_ai.engine import Engine
from chess_ai.interfaces.cli import outcome_text, parse_move
from chess_ai.types import SearchConfig


def test_default_engine_returns_legal_move() -> None:
    board = chess.Board()
    result = Engine().search(board)
    assert result.best_move in board.legal_moves
    assert result.nodes > 0
    assert result.depth == 4 or result.depth == SearchConfig().max_depth
    assert result.pv == [result.best_move]


def test_search_does_not_modify_callers_board() -> None:
    board = chess.Board()
    Engine(SearchConfig(max_depth=2)).search(board)
    assert board.fen() == chess.STARTING_FEN
    assert len(board.move_stack) == 0


def test_nps_is_positive() -> None:
    assert Engine(SearchConfig(max_depth=2)).search(chess.Board()).nps > 0


def test_unknown_evaluator_rejected() -> None:
    with pytest.raises(ValueError, match="not available yet"):
        Engine(SearchConfig(evaluator="nnue"))


def test_unknown_search_rejected() -> None:
    with pytest.raises(ValueError, match="not available yet"):
        Engine(SearchConfig(search="pvs"))


def test_parse_move_accepts_san_and_uci() -> None:
    board = chess.Board()
    assert parse_move(board, "Nf3") == chess.Move.from_uci("g1f3")
    assert parse_move(board, "e2e4") == chess.Move.from_uci("e2e4")
    assert parse_move(board, " e4 ") == chess.Move.from_uci("e2e4")


def test_parse_move_rejects_garbage_and_illegal() -> None:
    board = chess.Board()
    assert parse_move(board, "hello") is None
    assert parse_move(board, "e2e5") is None
    assert parse_move(board, "Qd4") is None


def test_outcome_text_checkmate() -> None:
    board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert outcome_text(board) == "Checkmate. Black wins."
