"""Evaluation cache: remember the score of positions already evaluated (Phase 5).

Iterative deepening re-searches the same leaf positions on every iteration, and different move
orders reach the same position, so a lot of evaluations are repeats. The key is the piece
layout plus the side to move, which is everything the evaluators look at (castling rights and
en passant do not change a static score). A cache hit costs about one dictionary lookup instead
of a full evaluation.
"""

from __future__ import annotations

import chess

from chess_ai.evaluation.base import Evaluator


class CachedEvaluator:
    def __init__(self, evaluator: Evaluator, max_size: int = 400_000) -> None:
        self.evaluator = evaluator
        self.max_size = max_size
        self.table: dict[tuple[int, ...], int] = {}
        self.hits = 0
        self.misses = 0

    def evaluate(self, board: chess.Board) -> int:
        key = (
            board.occupied_co[chess.WHITE],
            board.occupied_co[chess.BLACK],
            board.pawns,
            board.knights,
            board.bishops,
            board.rooks,
            board.queens,
            board.turn,
        )
        score = self.table.get(key)
        if score is not None:
            self.hits += 1
            return score
        self.misses += 1
        score = self.evaluator.evaluate(board)
        if len(self.table) >= self.max_size:
            self.table.clear()
        self.table[key] = score
        return score

    def clear(self) -> None:
        self.table.clear()
        self.hits = self.misses = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
