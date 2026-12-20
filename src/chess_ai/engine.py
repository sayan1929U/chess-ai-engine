"""Public Engine facade: config in, SearchResult out.

Phase 1 (Phase 2 flags added). See docs/notes/phase1.md.

The CLI, UCI adapter, GUI, benchmarks and tests all go through this class, so adding
a new searcher or evaluator in a later phase means adding one line to a registry here.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import chess

from chess_ai.book.opening_book import OpeningBook, default_book
from chess_ai.evaluation.base import Evaluator
from chess_ai.evaluation.cache import CachedEvaluator
from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.evaluation.pst import PSTEvaluator
from chess_ai.evaluation.tapered import TaperedEvaluator, TunedEvaluator
from chess_ai.search.advanced import advanced_search
from chess_ai.search.heuristics import Heuristics
from chess_ai.search.iterative import iterative_deepening
from chess_ai.search.minimax import minimax
from chess_ai.search.negamax import negamax
from chess_ai.search.table import TranspositionTable
from chess_ai.types import SearchConfig, SearchResult


def _neural() -> Evaluator:
    """Built on demand so that numpy is only needed when this evaluator is chosen."""
    from chess_ai.evaluation.neural import NeuralEvaluator

    return NeuralEvaluator()


EVALUATORS: dict[str, Callable[[], Evaluator]] = {
    "material": MaterialEvaluator,
    "pst": PSTEvaluator,
    "tapered": TaperedEvaluator,
    "tuned": TunedEvaluator,
    "neural": _neural,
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
        cfg = self.config
        if cfg.evaluator not in EVALUATORS:
            raise ValueError(
                f"evaluator {cfg.evaluator!r} is not available yet; "
                f"choose from {sorted(EVALUATORS)}"
            )
        if cfg.search not in SEARCHERS:
            raise ValueError(
                f"search {cfg.search!r} is not available yet; choose from {sorted(SEARCHERS)}"
            )
        advanced = (
            cfg.use_tt or cfg.use_quiescence or cfg.use_pvs or cfg.use_null_move or cfg.use_lmr
        )
        if (
            cfg.use_ordering or cfg.use_iterative_deepening or advanced
        ) and cfg.search != "negamax":
            raise ValueError(
                "ordering, iterative deepening, TT and quiescence need search='negamax'"
            )
        if cfg.use_heuristics and not (cfg.use_ordering or advanced):
            raise ValueError("use_heuristics needs use_ordering=True")
        self.evaluator: Evaluator = EVALUATORS[cfg.evaluator]()
        if cfg.use_eval_cache:
            self.evaluator = CachedEvaluator(self.evaluator)
        self.tt = TranspositionTable(cfg.tt_size_mb) if cfg.use_tt else None
        self.book: OpeningBook | None = default_book(cfg.seed) if cfg.use_book else None
        self._timed = advanced or cfg.use_iterative_deepening
        self._searcher: Callable[..., SearchResult] = SEARCHERS[cfg.search]
        if advanced:
            self._searcher = partial(
                advanced_search,
                use_heuristics=cfg.use_heuristics,
                tt=self.tt,
                quiescence=cfg.use_quiescence,
                pvs=cfg.use_pvs,
                null_move=cfg.use_null_move,
                lmr=cfg.use_lmr,
                iterative=cfg.use_iterative_deepening,
                time_limit=cfg.time_limit,
            )
        elif cfg.use_iterative_deepening:
            self._searcher = partial(
                iterative_deepening,
                order=cfg.use_ordering,
                time_limit=cfg.time_limit,
                use_heuristics=cfg.use_heuristics,
            )
        elif cfg.use_ordering:
            self._searcher = _ordered_negamax(cfg.use_heuristics)

    def new_game(self) -> None:
        """Forget what the transposition table learned (call between games)."""
        if self.tt is not None:
            self.tt.clear()

    def search(
        self,
        board: chess.Board,
        depth: int | None = None,
        time_limit: float | None = None,
    ) -> SearchResult:
        """Search a copy of `board`, so the caller's board is never modified.

        depth and time_limit override the config for this one call (time only applies to
        iterative or advanced searches). A book move is returned instantly when there is one.
        """
        if self.book is not None:
            move = self.book.pick(board)
            if move is not None:
                return SearchResult(move, 0, 0, 0, 0.0, [move])
        extra = {"time_limit": time_limit} if time_limit is not None and self._timed else {}
        return self._searcher(
            board.copy(stack=True), depth or self.config.max_depth, self.evaluator, **extra
        )
