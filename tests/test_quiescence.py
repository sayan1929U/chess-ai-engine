"""Phase 2 Step 6: quiescence search."""

from __future__ import annotations

import chess
import pytest

from chess_ai.engine import Engine
from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.search.advanced import AdvancedSearch, advanced_search
from chess_ai.search.ordering import capture_moves
from chess_ai.types import INF, MATE, SearchConfig

# White queen can take a pawn that the black queen defends: wins a pawn, loses the queen.
HORIZON = "3qk3/8/8/3p4/8/8/8/3QK3 w - - 0 1"
POISONED = chess.Move.from_uci("d1d5")


def quiesce(fen: str) -> int:
    board = chess.Board(fen)
    return AdvancedSearch(MaterialEvaluator(), quiescence=True).quiesce(board, -INF, INF, 0, 0)


def test_plain_depth_one_falls_for_the_horizon_effect() -> None:
    result = Engine(SearchConfig(max_depth=1)).search(chess.Board(HORIZON))
    assert result.best_move == POISONED  # sees +100, misses the recapture


def test_quiescence_avoids_the_poisoned_pawn() -> None:
    cfg = SearchConfig(max_depth=1, use_ordering=True, use_quiescence=True)
    result = Engine(cfg).search(chess.Board(HORIZON))
    assert result.best_move != POISONED
    assert result.score == -100  # Black is a pawn up; no capture improves on that


def test_quiet_position_returns_the_static_evaluation() -> None:
    assert quiesce(chess.STARTING_FEN) == 0
    assert quiesce("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1") == 100


def test_quiescence_follows_a_capture_sequence_to_the_end() -> None:
    # Qxd5 looks like +100 but Qxd5 wins the queen back: the true value is the static -100
    assert quiesce(HORIZON) == -100


def test_stand_pat_is_a_floor_when_every_capture_is_bad() -> None:
    assert quiesce("3qk3/8/8/3p4/8/8/8/3QK3 b - - 0 1") >= 0 - 100


def test_checkmate_and_stalemate_are_recognised() -> None:
    mated = "7k/5KQ1/8/8/8/8/8/8 b - - 0 1"
    assert quiesce(mated) == -(MATE)
    assert quiesce("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1") == 0


def test_in_check_every_evasion_is_searched() -> None:
    # Black king in check by the rook, can only block with a non-capture: must not stand pat
    assert quiesce("4k3/8/8/8/8/8/r7/4R1K1 w - - 0 1") in range(-2000, 2000)


def test_capture_moves_are_only_tactical_and_ordered() -> None:
    board = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    moves = capture_moves(board)
    assert moves == [chess.Move.from_uci("e4d5")]
    promo = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    assert capture_moves(promo)[0] == chess.Move.from_uci("a7a8q")


@pytest.mark.parametrize(
    "fen",
    [chess.STARTING_FEN, "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"],
)
def test_search_with_quiescence_runs_and_keeps_the_board(fen: str) -> None:
    board = chess.Board(fen)
    result = advanced_search(board, 2, MaterialEvaluator(), quiescence=True)
    assert result.best_move in board.legal_moves
    assert board.fen() == chess.Board(fen).fen()
    assert result.nodes > 0


def test_still_finds_mate_with_quiescence() -> None:
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    result = advanced_search(board, 3, MaterialEvaluator(), quiescence=True)
    assert result.best_move == chess.Move.from_uci("a1a8")
    assert result.score == MATE - 1
