"""Iterative deepening: search depth 1, then 2, then 3 ... until depth or time runs out.

Phase 2, Step 2. See docs/notes/phase2.md.

Why repeat the shallow searches? They are cheap (the tree grows about 5-30x per level) and
they buy three things:
  1. Anytime behaviour: when time runs out we still have the best move of the last COMPLETED
     depth. A fixed-depth search that is cut off has nothing.
  2. Better move ordering: the best move of depth d is tried first at depth d+1.
  3. Early exit: once a forced win is found, deeper search cannot find a faster one.
An unfinished iteration is thrown away completely (SearchTimeout), never half-trusted.
"""

from __future__ import annotations

import time

import chess

from chess_ai.evaluation.base import Evaluator
from chess_ai.search.heuristics import Heuristics
from chess_ai.search.negamax import SearchTimeout, negamax
from chess_ai.types import MATE_BOUND, SearchResult


def iterative_deepening(
    board: chess.Board,
    max_depth: int,
    evaluator: Evaluator,
    order: bool = True,
    time_limit: float | None = None,
    use_heuristics: bool = False,
) -> SearchResult:
    """Best result of the deepest completed iteration. Depth 1 always completes.

    nodes and time are totals over all iterations (the real cost of the search).
    """
    if max_depth < 1:
        raise ValueError("depth must be at least 1")
    start = time.perf_counter()
    deadline = None if time_limit is None else start + time_limit

    heuristics = Heuristics() if use_heuristics and order else None
    result: SearchResult | None = None
    total_nodes = 0
    total_cutoffs = 0
    total_first = 0
    for depth in range(1, max_depth + 1):
        previous = result.best_move if result else None
        try:
            current = negamax(
                board,
                depth,
                evaluator,
                order=order,
                root_move=previous,
                heuristics=heuristics,
                # depth 1 is never interrupted, so there is always a legal answer
                deadline=deadline if depth > 1 else None,
            )
        except SearchTimeout:
            break
        total_nodes += current.nodes
        total_cutoffs += current.cutoffs
        total_first += current.first_move_cutoffs
        result = current
        if current.best_move is None or current.score > MATE_BOUND:
            break  # game over, or a forced win found: deeper search cannot improve it

    assert result is not None
    result.nodes = total_nodes
    result.cutoffs = total_cutoffs
    result.first_move_cutoffs = total_first
    result.time = time.perf_counter() - start
    return result
