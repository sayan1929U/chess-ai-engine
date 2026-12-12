"""Phase 3: PVS, null-move pruning and late move reductions."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import pytest

from chess_ai.engine import Engine
from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.evaluation.pst import PSTEvaluator
from chess_ai.search.advanced import advanced_search
from chess_ai.search.negamax import negamax
from chess_ai.search.table import TranspositionTable
from chess_ai.search.zobrist import null_key, zobrist_key
from chess_ai.types import MATE, SearchConfig

ROOT = Path(__file__).parents[1]
NAMES = {"start", "kiwipete", "position3_endgame", "position5"}
FENS = [
    p["fen"]
    for p in json.loads(
        (ROOT / "experiments/benchmarks/positions.json").read_text(encoding="utf-8-sig")
    )["positions"]
    if p["name"] in NAMES
]
TACTICS = json.loads((ROOT / "tests/fixtures/phase1_tactics.json").read_text(encoding="utf-8-sig"))[
    "puzzles"
]
FULL = {"use_heuristics": True, "quiescence": True, "pvs": True, "null_move": True, "lmr": True}


@pytest.mark.parametrize("depth", [3, 4])
@pytest.mark.parametrize("fen", FENS)
def test_pvs_gives_exactly_the_same_score_as_plain_alpha_beta(fen: str, depth: int) -> None:
    ev = MaterialEvaluator()
    plain = negamax(chess.Board(fen), depth, ev)
    pvs = advanced_search(chess.Board(fen), depth, ev, iterative=False, pvs=True)
    with_tt = advanced_search(
        chess.Board(fen),
        depth,
        ev,
        iterative=False,
        pvs=True,
        tt=TranspositionTable(4),
        exact_tt=True,
    )
    assert pvs.score == plain.score == with_tt.score


def test_pvs_searches_fewer_nodes() -> None:
    ev = MaterialEvaluator()
    plain = sum(advanced_search(chess.Board(f), 4, ev, iterative=False).nodes for f in FENS)
    pvs = sum(advanced_search(chess.Board(f), 4, ev, iterative=False, pvs=True).nodes for f in FENS)
    assert pvs < plain


@pytest.mark.parametrize(
    "fen",
    FENS
    + [
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",  # en passant available before the null move
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
    ],
)
def test_null_key_matches_a_full_hash_after_a_null_move(fen: str) -> None:
    board = chess.Board(fen)
    key = zobrist_key(board)
    expected = null_key(key, board)
    board.push(chess.Move.null())
    assert expected == zobrist_key(board)


def test_null_move_is_never_used_without_pieces() -> None:
    pawns_only = "8/5k2/8/p1p5/P1P5/8/5K2/8 w - - 0 1"
    ev = MaterialEvaluator()
    off = advanced_search(chess.Board(pawns_only), 5, ev)
    on = advanced_search(chess.Board(pawns_only), 5, ev, null_move=True)
    assert off.score == on.score and off.nodes == on.nodes


@pytest.mark.parametrize("puzzle", TACTICS, ids=[p["name"] for p in TACTICS])
def test_every_feature_together_still_solves_the_puzzles(puzzle: dict) -> None:  # type: ignore[type-arg]
    result = advanced_search(
        chess.Board(puzzle["fen"]),
        # LMR is not exact: at a fixed depth it can reduce away the one quiet move that mates,
        # so give it one extra ply (iterative deepening still stops as soon as mate is proven)
        puzzle["depth"] + 1,
        MaterialEvaluator(),
        tt=TranspositionTable(8),
        **FULL,
    )
    if "mate_in_plies" in puzzle:
        assert result.score == MATE - puzzle["mate_in_plies"]
    else:
        assert result.best_move is not None and result.best_move.uci() in puzzle["moves"]


def test_pruning_cuts_nodes_without_changing_the_best_move() -> None:
    ev = PSTEvaluator()
    base_nodes = full_nodes = same = 0
    for fen in FENS:
        base = advanced_search(
            chess.Board(fen), 5, ev, use_heuristics=True, tt=TranspositionTable(16), quiescence=True
        )
        full = advanced_search(chess.Board(fen), 5, ev, tt=TranspositionTable(16), **FULL)
        base_nodes += base.nodes
        full_nodes += full.nodes
        same += base.best_move == full.best_move
    assert full_nodes * 1.5 < base_nodes
    assert same >= 3


def test_board_is_restored_after_a_timeout_with_every_feature() -> None:
    board = chess.Board(FENS[1])
    before = board.fen()
    result = advanced_search(
        board, 30, PSTEvaluator(), tt=TranspositionTable(8), time_limit=0.4, **FULL
    )
    assert board.fen() == before and not board.move_stack
    assert result.best_move in board.legal_moves and result.depth < 30


def test_engine_flags_and_validation() -> None:
    cfg = SearchConfig(
        max_depth=3,
        use_ordering=True,
        use_heuristics=True,
        use_tt=True,
        use_quiescence=True,
        use_pvs=True,
        use_null_move=True,
        use_lmr=True,
    )
    board = chess.Board(FENS[1])
    assert Engine(cfg).search(board).best_move in board.legal_moves
    with pytest.raises(ValueError):
        Engine(SearchConfig(search="minimax", use_pvs=True))
