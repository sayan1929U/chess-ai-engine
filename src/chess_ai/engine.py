"""Public Engine facade: config in, SearchResult out.

Phase 1 (use_ordering and use_iterative_deepening added in Phase 2). See docs/notes/phase1.md.

The CLI, UCI adapter, GUI, benchmarks and tests all go through this class, so adding
a new searcher or evaluator in a later phase means adding one line to a registry here.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import chess

from chess_ai.evaluation.base import Evaluator
from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.search.heuristics import Heuristics
from chess_ai.search.iterative import iterative_deepening
from chess_ai.search.minimax import minimax
from chess_ai.search.negamax import negamax
from chess_ai.types import SearchConfig, SearchResult

EVALUATORS: dict[str, Callable[[], Evaluator]] = {
    "material": MaterialEvaluator,
}

SEARCHERS: dict[str, Callable[[chess.Board, int, Evaluator], SearchResult]] = {
    "minimax": minimax,
    "negamax": negamax,
}


def _ordered_negamax(
    use_heuristics: bool,
) -> Callable[[chess.Board, int, Evaluator], SearchResult]:
    def run(board: chess.Board, depth: int, evaluator: Evaluator) -> SearchResult:
        heuristics = Heuristics() if use_heuristics else None
        return negamax(board, depth, evaluator, order=True, heuristics=heuristics)

    return run


class Engine:
    def __init__(self, config: SearchConfig | None = None) -> None:
        self.config = config or SearchConfig()
        if self.config.evaluator not in EVALUATORS:
            raise ValueError(
                f"evaluator {self.config.evaluator!r} is not available yet; "
                f"choose from {sorted(EVALUATORS)}"
            )
        if self.config.search not in SEARCHERS:
            raise ValueError(
                f"search {self.config.search!r} is not available yet; "
                f"choose from {sorted(SEARCHERS)}"
            )
        if self.config.use_ordering and self.config.search != "negamax":
            raise ValueError("use_ordering needs search='negamax' (Minimax is the pure baseline)")
        if self.config.use_heuristics and not self.config.use_ordering:
            raise ValueError("use_heuristics needs use_ordering=True")
        if self.config.use_iterative_deepening and self.config.search != "negamax":
            raise ValueError("use_iterative_deepening needs search='negamax'")
        self.evaluator = EVALUATORS[self.config.evaluator]()
        self._searcher: Callable[[chess.Board, int, Evaluator], SearchResult] = SEARCHERS[
            self.config.search
        ]
        if self.config.use_iterative_deepening:
            self._searcher = partial(
                iterative_deepening,
                order=self.config.use_ordering,
                time_limit=self.config.time_limit,
                use_heuristics=self.config.use_heuristics,
            )
        elif self.config.use_ordering:
            self._searcher = _ordered_negamax(self.config.use_heuristics)

    def search(self, board: chess.Board) -> SearchResult:
        """Search a copy of `board`, so the caller's board is never modified."""
        return self._searcher(board.copy(stack=True), self.config.max_depth, self.evaluator)
