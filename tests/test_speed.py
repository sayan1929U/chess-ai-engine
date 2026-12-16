"""Phase 5: the speed-ups must not change a single number."""

from __future__ import annotations

import random

import chess
import pytest

from chess_ai.engine import Engine
from chess_ai.evaluation import features
from chess_ai.evaluation.cache import CachedEvaluator
from chess_ai.evaluation.pst import PSTEvaluator
from chess_ai.evaluation.tapered import TunedEvaluator, terms, terms_reference
from chess_ai.types import SearchConfig

KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"


def random_boards(count: int, seed: int) -> list[chess.Board]:
    rng = random.Random(seed)
    boards = []
    for _ in range(count):
        board = chess.Board()
        for _ in range(rng.randint(0, 110)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        boards.append(board)
    return boards


@pytest.mark.parametrize("board", random_boards(150, 11) + [chess.Board(KIWIPETE)])
def test_fast_features_equal_the_reference(board: chess.Board) -> None:
    assert features.extract(board) == features.extract_reference(board)
    assert terms(board) == terms_reference(board)


def test_fast_features_on_edge_positions() -> None:
    for fen in (
        "8/8/8/8/8/8/8/K6k w - - 0 1",  # bare kings
        "4k3/8/8/8/8/8/8/4K3 b - - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
        "7k/P7/8/8/8/8/p7/K7 w - - 0 1",  # pawns about to promote
    ):
        board = chess.Board(fen)
        assert features.extract(board) == features.extract_reference(board)


def test_cached_evaluator_gives_the_same_scores_and_counts_hits() -> None:
    plain = TunedEvaluator()
    cached = CachedEvaluator(TunedEvaluator())
    boards = random_boards(40, 5)
    first = [cached.evaluate(b) for b in boards]
    assert first == [plain.evaluate(b) for b in boards]
    assert cached.misses >= 1
    before = cached.hits
    assert [cached.evaluate(b) for b in boards] == first
    assert cached.hits - before == len(boards)
    assert 0 < cached.hit_rate < 1
    cached.clear()
    assert cached.hits == cached.misses == 0 and not cached.table


def test_cache_key_separates_side_to_move_and_pieces() -> None:
    cached = CachedEvaluator(PSTEvaluator())
    white = chess.Board(KIWIPETE)
    black = white.copy()
    black.turn = chess.BLACK
    assert cached.evaluate(white) == PSTEvaluator().evaluate(white)
    assert cached.evaluate(black) == PSTEvaluator().evaluate(black)


def test_cache_is_bounded() -> None:
    cached = CachedEvaluator(PSTEvaluator(), max_size=10)
    for board in random_boards(60, 2):
        cached.evaluate(board)
    assert len(cached.table) <= 10


def test_search_is_identical_with_and_without_the_cache() -> None:
    base = {
        "max_depth": 4,
        "evaluator": "tuned",
        "use_ordering": True,
        "use_heuristics": True,
        "use_tt": True,
        "use_quiescence": True,
        "use_pvs": True,
        "use_null_move": True,
        "use_lmr": True,
        "use_iterative_deepening": True,
        "tt_size_mb": 8,
    }
    board = chess.Board(KIWIPETE)
    a = Engine(SearchConfig(**base)).search(board.copy())  # type: ignore[arg-type]
    b = Engine(SearchConfig(**base, use_eval_cache=True)).search(board.copy())  # type: ignore[arg-type]
    assert (a.best_move, a.score, a.nodes) == (b.best_move, b.score, b.nodes)
