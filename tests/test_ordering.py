"""Phase 2 Step 1: move ordering (MVV-LVA, promotions, checks, TT move)."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import pytest

from chess_ai.engine import Engine
from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.search.negamax import negamax
from chess_ai.search.ordering import order_moves
from chess_ai.types import SearchConfig

POSITIONS = json.loads(
    (Path(__file__).parents[1] / "experiments/benchmarks/positions.json").read_text(
        encoding="utf-8-sig"
    )
)["positions"]
FENS = [p["fen"] for p in POSITIONS]


@pytest.mark.parametrize("fen", FENS)
def test_ordering_is_a_permutation_of_legal_moves(fen: str) -> None:
    board = chess.Board(fen)
    ordered = order_moves(board)
    assert len(ordered) == len(set(ordered))
    assert set(ordered) == set(board.legal_moves)


def test_is_deterministic() -> None:
    board = chess.Board(FENS[1])
    assert order_moves(board) == order_moves(board)


def test_captures_come_before_quiet_moves() -> None:
    board = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    ordered = order_moves(board)
    assert ordered[0] == chess.Move.from_uci("e4d5")


def test_hanging_queen_is_taken_first() -> None:
    board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/4P2q/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    assert order_moves(board)[0] == chess.Move.from_uci("f3h4")


def test_cheap_attacker_before_expensive_attacker() -> None:
    board = chess.Board("4k3/8/8/3p4/2P1Q3/8/8/4K3 w - - 0 1")
    ordered = order_moves(board)
    assert ordered[0] == chess.Move.from_uci("c4d5")  # pawn takes pawn before queen takes pawn
    assert chess.Move.from_uci("e4d5") in ordered[:3]


def test_queen_promotion_first() -> None:
    board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    assert order_moves(board)[0] == chess.Move.from_uci("a7a8q")


def test_en_passant_counts_as_pawn_capture() -> None:
    board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
    assert order_moves(board)[0] == chess.Move.from_uci("e5d6")


def test_tt_move_goes_first() -> None:
    board = chess.Board()
    quiet = chess.Move.from_uci("a2a3")
    assert order_moves(board, tt_move=quiet)[0] == quiet


@pytest.mark.parametrize("fen", FENS)
def test_ordering_never_changes_the_score(fen: str) -> None:
    evaluator = MaterialEvaluator()
    plain = negamax(chess.Board(fen), 3, evaluator)
    ordered = negamax(chess.Board(fen), 3, evaluator, order=True)
    assert ordered.score == plain.score


def test_ordering_searches_fewer_nodes_in_total() -> None:
    evaluator = MaterialEvaluator()
    plain = sum(negamax(chess.Board(f), 3, evaluator).nodes for f in FENS)
    ordered = sum(negamax(chess.Board(f), 3, evaluator, order=True).nodes for f in FENS)
    assert ordered < plain


def test_default_is_unordered_baseline() -> None:
    result = negamax(chess.Board(), 3, MaterialEvaluator())
    assert result.nodes == 581  # exact Phase 1 count: the default must not change
    assert result.cutoffs >= result.first_move_cutoffs > 0


def test_engine_use_ordering_flag() -> None:
    board = chess.Board(FENS[1])
    plain = Engine(SearchConfig(max_depth=3)).search(board)
    fast = Engine(SearchConfig(max_depth=3, use_ordering=True)).search(board)
    assert fast.score == plain.score
    assert fast.nodes <= plain.nodes
    assert board.fen() == chess.Board(FENS[1]).fen()


def test_engine_rejects_ordering_with_minimax() -> None:
    with pytest.raises(ValueError):
        Engine(SearchConfig(search="minimax", use_ordering=True))
