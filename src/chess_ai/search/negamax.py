"""Negamax with Alpha-Beta pruning and mate-distance scoring.

Phase 1 (move-ordering flag added in Phase 2). See docs/notes/phase1.md.

Negamax folds Minimax's two cases (max for White, min for Black) into one, using
max(a, b) = -min(-a, -b). Every score is from the side-to-move perspective, so the
parent just negates the child's score.

Alpha-Beta keeps a window (alpha, beta):
  alpha = the best score the side to move is already guaranteed
  beta  = the score at which the opponent would refuse to enter this line
If alpha >= beta the rest of this node's moves cannot matter, so we stop (a "cutoff").

With order=False (the default) moves are tried in python-chess's order: this is the exact
Phase 1 behaviour and stays as the baseline. With order=True the most promising moves are
tried first (search/ordering.py), which gives more cutoffs.
"""

from __future__ import annotations

import time

import chess

from chess_ai.evaluation.base import Evaluator
from chess_ai.search.heuristics import Heuristics
from chess_ai.search.ordering import order_moves
from chess_ai.search.terminal import has_legal_move, is_draw, mated_score
from chess_ai.types import INF, SearchResult

CHECK_EVERY = 1024  # look at the clock once per this many nodes (the clock call is slow)


class SearchTimeout(Exception):
    """Raised inside a search when its deadline passes; the unfinished result is discarded."""


class _AlphaBeta:
    def __init__(
        self,
        evaluator: Evaluator,
        order: bool = False,
        deadline: float | None = None,
        heuristics: Heuristics | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.order = order
        self.heuristics = heuristics
        self.deadline = deadline
        self.nodes = 0
        self.cutoffs = 0
        self.first_move_cutoffs = 0

    def moves(self, board: chess.Board, ply: int) -> list[chess.Move]:
        if self.order:
            return order_moves(board, None, self.heuristics, ply)
        return list(board.legal_moves)

    def search(self, board: chess.Board, depth: int, alpha: int, beta: int, ply: int) -> int:
        self.nodes += 1
        if (
            self.deadline is not None
            and self.nodes % CHECK_EVERY == 0
            and time.perf_counter() > self.deadline
        ):
            raise SearchTimeout

        if depth == 0:
            if not has_legal_move(board):
                return mated_score(ply) if board.is_check() else 0
            if is_draw(board):
                return 0
            return self.evaluator.evaluate(board)

        moves = self.moves(board, ply)
        if not moves:
            return mated_score(ply) if board.is_check() else 0
        if is_draw(board):
            return 0

        best = -INF
        for index, move in enumerate(moves):
            board.push(move)
            score = -self.search(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()
            if score > best:
                best = score
            if best > alpha:
                alpha = best
            if alpha >= beta:
                self.cutoffs += 1
                if index == 0:
                    self.first_move_cutoffs += 1
                if self.heuristics is not None:
                    self.heuristics.record_cutoff(board, move, depth, ply)
                break  # beta cutoff: the opponent will never allow this position
        return best


def negamax(
    board: chess.Board,
    depth: int,
    evaluator: Evaluator,
    order: bool = False,
    root_move: chess.Move | None = None,
    deadline: float | None = None,
    heuristics: Heuristics | None = None,
) -> SearchResult:
    """Alpha-Beta search to a fixed depth. Score is from the side-to-move perspective.

    root_move: with order=True, try this move first at the root (iterative deepening passes
    the previous iteration's best move). deadline: time.perf_counter() value after which the
    search raises SearchTimeout. heuristics: killer/history tables (needs order=True); pass the
    same object to every iteration so what was learned carries over.
    """
    if depth < 1:
        raise ValueError("depth must be at least 1")
    start = time.perf_counter()
    searcher = _AlphaBeta(evaluator, order, deadline, heuristics)

    moves = order_moves(board, root_move, heuristics, 0) if order else list(board.legal_moves)
    if not moves:
        score = mated_score(0) if board.is_check() else 0
        return SearchResult(None, score, depth, 1, time.perf_counter() - start)

    best_move = moves[0]
    best = -INF
    alpha, beta = -INF, INF
    base = len(board.move_stack)
    for move in moves:
        board.push(move)
        try:
            score = -searcher.search(board, depth - 1, -beta, -alpha, 1)
        except SearchTimeout:
            while len(board.move_stack) > base:  # unwind: never leave the caller's board mutated
                board.pop()
            raise
        board.pop()
        if score > best:
            best, best_move = score, move
        alpha = max(alpha, best)

    return SearchResult(
        best_move,
        best,
        depth,
        searcher.nodes + 1,
        time.perf_counter() - start,
        [best_move],
        searcher.cutoffs,
        searcher.first_move_cutoffs,
    )
