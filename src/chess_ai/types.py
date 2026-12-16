"""Shared data types."""

from __future__ import annotations

from dataclasses import dataclass, field

import chess

INF = 1_000_000
MATE = 100_000
MATE_BOUND = MATE - 1_000


@dataclass
class SearchConfig:
    max_depth: int = 4
    time_limit: float | None = None
    evaluator: str = "material"
    search: str = "negamax"
    use_tt: bool = False
    tt_size_mb: int = 64
    use_ordering: bool = False
    use_heuristics: bool = False
    use_quiescence: bool = False
    use_pvs: bool = False  # principal variation search (null-window re-search)
    use_null_move: bool = False  # null-move pruning
    use_lmr: bool = False  # late move reductions
    use_book: bool = False  # play opening-book moves
    use_eval_cache: bool = False  # remember static evaluations of positions already seen
    use_iterative_deepening: bool = False
    threads: int = 1
    seed: int = 0


@dataclass
class SearchResult:
    best_move: chess.Move | None
    score: int
    depth: int
    nodes: int
    time: float
    pv: list[chess.Move] = field(default_factory=list)
    cutoffs: int = 0
    first_move_cutoffs: int = 0

    @property
    def nps(self) -> float:
        return self.nodes / self.time if self.time > 0 else 0.0

    @property
    def first_move_cutoff_rate(self) -> float:
        return self.first_move_cutoffs / self.cutoffs if self.cutoffs else 0.0
