"""Phase 2 Step 5: transposition table."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import pytest

from chess_ai.engine import Engine
from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.search.advanced import advanced_search
from chess_ai.search.negamax import negamax
from chess_ai.search.table import (
    EXACT,
    LOWER,
    UPPER,
    TranspositionTable,
    score_from_tt,
    score_to_tt,
)
from chess_ai.types import MATE, SearchConfig

POSITIONS = json.loads(
    (Path(__file__).parents[1] / "experiments/benchmarks/positions.json").read_text(
        encoding="utf-8-sig"
    )
)["positions"]
FENS = [
    p["fen"]
    for p in POSITIONS
    if p["name"] in {"start", "kiwipete", "position3_endgame", "position5"}
]
MOVE = chess.Move.from_uci("e2e4")


def test_store_and_probe() -> None:
    tt = TranspositionTable(1)
    assert tt.probe(42) is None
    tt.store(42, 3, 77, EXACT, MOVE)
    entry = tt.probe(42)
    assert entry is not None
    assert (entry.depth, entry.score, entry.flag, entry.move) == (3, 77, EXACT, MOVE)
    assert tt.probes == 2 and tt.hits == 1


def test_deeper_result_is_not_overwritten_by_shallower() -> None:
    tt = TranspositionTable(1)
    tt.store(1, 5, 10, EXACT, None)
    tt.store(1, 2, 99, LOWER, None)
    entry = tt.probe(1)
    assert entry is not None and entry.depth == 5 and entry.score == 10
    tt.store(1, 6, 20, UPPER, None)  # deeper replaces
    entry = tt.probe(1)
    assert entry is not None and entry.depth == 6


def test_mate_scores_round_trip_and_are_root_independent() -> None:
    mate_in_3_from_ply_2 = MATE - 5
    stored = score_to_tt(mate_in_3_from_ply_2, 2)
    assert score_from_tt(stored, 2) == mate_in_3_from_ply_2
    assert score_from_tt(stored, 4) == MATE - 7  # same node found 2 plies deeper is 2 plies longer
    assert score_to_tt(-(MATE - 5), 2) == -(MATE - 3)
    assert score_from_tt(score_to_tt(123, 9), 4) == 123  # ordinary scores untouched


def test_table_clears_itself_when_full() -> None:
    tt = TranspositionTable(1)
    tt.max_entries = 10
    for key in range(25):
        tt.store(key, 1, 0, EXACT, None)
    assert len(tt) <= 10


@pytest.mark.parametrize("depth", [3, 4])
@pytest.mark.parametrize("fen", FENS)
def test_tt_with_same_depth_rule_matches_plain_search_exactly(fen: str, depth: int) -> None:
    ev = MaterialEvaluator()
    plain = negamax(chess.Board(fen), depth, ev)
    tt = advanced_search(
        chess.Board(fen), depth, ev, tt=TranspositionTable(4), exact_tt=True, iterative=False
    )
    assert tt.score == plain.score


@pytest.mark.parametrize("fen", FENS)
def test_tt_in_iterative_deepening_keeps_the_score(fen: str) -> None:
    ev = MaterialEvaluator()
    plain = negamax(chess.Board(fen), 4, ev)
    result = advanced_search(chess.Board(fen), 4, ev, use_heuristics=True, tt=TranspositionTable(4))
    assert result.score == plain.score


def test_tt_searches_fewer_nodes() -> None:
    ev = MaterialEvaluator()
    without = sum(advanced_search(chess.Board(f), 4, ev).nodes for f in FENS)
    with_tt = sum(
        advanced_search(chess.Board(f), 4, ev, tt=TranspositionTable(4)).nodes for f in FENS
    )
    assert with_tt < without


def test_tt_gets_hits_and_returns_a_legal_move_without_touching_the_board() -> None:
    board = chess.Board(FENS[1])
    before = board.fen()
    tt = TranspositionTable(4)
    result = advanced_search(board, 4, MaterialEvaluator(), tt=tt)
    assert tt.hits > 0 and len(tt) > 0
    assert result.best_move in board.legal_moves
    assert board.fen() == before


def test_timeout_with_tt_restores_the_board() -> None:
    board = chess.Board(FENS[1])
    before = board.fen()
    result = advanced_search(
        board, 30, MaterialEvaluator(), tt=TranspositionTable(4), time_limit=0.3
    )
    assert board.fen() == before
    assert result.best_move in board.legal_moves and result.depth < 30


def test_finds_mate_with_tt() -> None:
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    result = advanced_search(board, 4, MaterialEvaluator(), tt=TranspositionTable(4))
    assert result.best_move == chess.Move.from_uci("a1a8")
    assert result.score == MATE - 1


def test_engine_flag_and_persistent_table() -> None:
    board = chess.Board(FENS[1])
    engine = Engine(SearchConfig(max_depth=3, use_ordering=True, use_tt=True))
    first = engine.search(board)
    assert engine.tt is not None and len(engine.tt) > 0
    second = engine.search(board)  # reuses what the first search stored
    assert second.score == first.score and second.nodes < first.nodes
    engine.new_game()
    assert len(engine.tt) == 0
