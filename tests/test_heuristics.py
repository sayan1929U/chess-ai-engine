"""Phase 2 Step 3: killer moves and history heuristic."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import pytest

from chess_ai.engine import Engine
from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.search.heuristics import MAX_PLY, Heuristics
from chess_ai.search.iterative import iterative_deepening
from chess_ai.search.negamax import negamax
from chess_ai.search.ordering import order_moves
from chess_ai.types import SearchConfig

POSITIONS = json.loads(
    (Path(__file__).parents[1] / "experiments/benchmarks/positions.json").read_text(
        encoding="utf-8-sig"
    )
)["positions"]
FENS = [p["fen"] for p in POSITIONS]
A3 = chess.Move.from_uci("a2a3")
B3 = chess.Move.from_uci("b2b3")
C3 = chess.Move.from_uci("c2c3")


def test_killer_slots_keep_the_two_most_recent_without_duplicates() -> None:
    h, board = Heuristics(), chess.Board()
    h.record_cutoff(board, A3, 3, 2)
    h.record_cutoff(board, B3, 3, 2)
    assert h.killers_at(2) == [B3, A3]
    h.record_cutoff(board, A3, 3, 2)  # already known: moves to the front, no duplicate
    assert h.killers_at(2) == [A3, B3]
    h.record_cutoff(board, C3, 3, 2)
    assert h.killers_at(2) == [C3, A3]  # oldest dropped
    assert h.killers_at(5) == []  # other plies untouched


def test_captures_and_promotions_are_not_remembered() -> None:
    h = Heuristics()
    board = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    h.record_cutoff(board, chess.Move.from_uci("e4d5"), 3, 1)
    assert h.killers_at(1) == []
    assert h.history_score(chess.WHITE, chess.Move.from_uci("e4d5")) == 0
    promo = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    h.record_cutoff(promo, chess.Move.from_uci("a7a8q"), 3, 1)
    assert h.killers_at(1) == []


def test_history_grows_with_depth_squared_per_colour() -> None:
    h, board = Heuristics(), chess.Board()
    h.record_cutoff(board, A3, 3, 0)
    h.record_cutoff(board, A3, 2, 4)
    assert h.history_score(chess.WHITE, A3) == 9 + 4
    assert h.history_score(chess.BLACK, A3) == 0


def test_ply_beyond_table_is_safe() -> None:
    h = Heuristics()
    h.record_cutoff(chess.Board(), A3, 1, MAX_PLY + 5)
    assert h.killers_at(MAX_PLY + 5) == []


def test_killer_is_tried_before_other_quiet_moves_but_after_captures() -> None:
    h = Heuristics()
    board = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    killer = chess.Move.from_uci("g1f3")
    h.record_cutoff(board, killer, 3, 1)
    ordered = order_moves(board, None, h, 1)
    assert ordered[0] == chess.Move.from_uci("e4d5")  # capture still first
    quiet = [m for m in ordered if not board.is_capture(m) and not board.gives_check(m)]
    assert quiet[0] == killer


def test_history_orders_quiet_moves() -> None:
    h, board = Heuristics(), chess.Board()
    h.record_cutoff(board, C3, 4, 0)
    ordered = order_moves(board, None, h, 7)  # ply 7 has no killers, so only history acts
    assert ordered[0] == C3


@pytest.mark.parametrize("fen", FENS)
def test_heuristics_never_change_the_score(fen: str) -> None:
    ev = MaterialEvaluator()
    plain = negamax(chess.Board(fen), 4, ev)
    smart = negamax(chess.Board(fen), 4, ev, order=True, heuristics=Heuristics())
    assert smart.score == plain.score


@pytest.mark.parametrize("fen", FENS)
def test_iterative_with_heuristics_same_score(fen: str) -> None:
    ev = MaterialEvaluator()
    a = iterative_deepening(chess.Board(fen), 4, ev)
    b = iterative_deepening(chess.Board(fen), 4, ev, use_heuristics=True)
    assert a.score == b.score


def test_default_search_is_unchanged() -> None:
    assert negamax(chess.Board(), 3, MaterialEvaluator()).nodes == 581


def test_fewer_nodes_in_total_when_tables_carry_across_iterations() -> None:
    ev = MaterialEvaluator()
    base = sum(iterative_deepening(chess.Board(f), 5, ev).nodes for f in FENS[:4])
    smart = sum(
        iterative_deepening(chess.Board(f), 5, ev, use_heuristics=True).nodes for f in FENS[:4]
    )
    assert smart < base


def test_engine_flag() -> None:
    board = chess.Board(FENS[1])
    cfg = SearchConfig(max_depth=3, use_ordering=True, use_heuristics=True)
    assert Engine(cfg).search(board).score == Engine(SearchConfig(max_depth=3)).search(board).score
    with pytest.raises(ValueError):
        Engine(SearchConfig(use_heuristics=True))
