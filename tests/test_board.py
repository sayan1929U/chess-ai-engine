"""Game-end handling inside the searchers (Phase 1, Step 7)."""

import chess
import pytest

from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.search.minimax import minimax
from chess_ai.search.negamax import negamax
from chess_ai.types import MATE

SEARCHERS = [minimax, negamax]
CHECKMATED = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"  # fool's mate
STALEMATE = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
KK = "8/8/4k3/8/8/3K4/8/8 w - - 0 1"


@pytest.mark.parametrize("search", SEARCHERS)
def test_checkmated_root_has_no_move_and_mated_score(search) -> None:
    result = search(chess.Board(CHECKMATED), 2, MaterialEvaluator())
    assert result.best_move is None
    assert result.score == -MATE


@pytest.mark.parametrize("search", SEARCHERS)
def test_stalemate_root_scores_zero(search) -> None:
    result = search(chess.Board(STALEMATE), 2, MaterialEvaluator())
    assert result.best_move is None
    assert result.score == 0


@pytest.mark.parametrize("search", SEARCHERS)
def test_bare_kings_score_zero(search) -> None:
    result = search(chess.Board(KK), 3, MaterialEvaluator())
    assert result.score == 0


@pytest.mark.parametrize("search", SEARCHERS)
def test_walking_into_stalemate_is_scored_as_draw(search) -> None:
    # White is a queen up but can stalemate Black with Qf7 -> must not score that as +900 forever
    board = chess.Board("7k/8/5K2/8/8/8/8/6Q1 w - - 0 1")
    result = search(board, 2, MaterialEvaluator())
    assert result.best_move is not None
    board.push(result.best_move)
    assert not (not any(board.legal_moves) and not board.is_check())  # engine avoids stalemating


@pytest.mark.parametrize("search", SEARCHERS)
def test_search_restores_board(search) -> None:
    board = chess.Board()
    before = board.fen()
    search(board, 3, MaterialEvaluator())
    assert board.fen() == before
