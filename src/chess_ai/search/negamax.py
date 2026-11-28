"""Negamax with Alpha-Beta pruning and mate-distance scoring.

Phase 1. See docs/notes/phase1.md.

Negamax folds Minimax's two cases (max for White, min for Black) into one, using
max(a, b) = -min(-a, -b). Every score is from the side-to-move perspective, so the
parent just negates the child's score.

Alpha-Beta keeps a window (alpha, beta):
  alpha = the best score the side to move is already guaranteed
  beta  = the score at which the opponent would refuse to enter this line
If alpha >= beta the rest of this node's moves cannot matter, so we stop (a "cutoff").
"""

from __future__ import annotations

import time

import chess

from chess_ai.evaluation.base import Evaluator
from chess_ai.search.terminal import has_legal_move, is_draw, mated_score
from chess_ai.types import INF, SearchResult


class _AlphaBeta:
    def __init__(self, evaluator: Evaluator) -> None:
        self.evaluator = evaluator
        self.nodes = 0

    def search(self, board: chess.Board, depth: int, alpha: int, beta: int, ply: int) -> int:
        self.nodes += 1

        if depth == 0:
            if not has_legal_move(board):
                return mated_score(ply) if board.is_check() else 0
            if is_draw(board):
                return 0
            return self.evaluator.evaluate(board)

        moves = list(board.legal_moves)
        if not moves:
            return mated_score(ply) if board.is_check() else 0
        if is_draw(board):
            return 0

        best = -INF
        for move in moves:
            board.push(move)
            score = -self.search(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()
            if score > best:
                best = score
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break  # beta cutoff: the opponent will never allow this position
        return best


def negamax(board: chess.Board, depth: int, evaluator: Evaluator) -> SearchResult:
    """Alpha-Beta search to a fixed depth. Score is from the side-to-move perspective."""
    if depth < 1:
        raise ValueError("depth must be at least 1")
    start = time.perf_counter()
    searcher = _AlphaBeta(evaluator)

    moves = list(board.legal_moves)
    if not moves:
        score = mated_score(0) if board.is_check() else 0
        return SearchResult(None, score, depth, 1, time.perf_counter() - start)

    best_move = moves[0]
    best = -INF
    alpha, beta = -INF, INF
    for move in moves:
        board.push(move)
        score = -searcher.search(board, depth - 1, -beta, -alpha, 1)
        board.pop()
        if score > best:
            best, best_move = score, move
        alpha = max(alpha, best)

    return SearchResult(
        best_move, best, depth, searcher.nodes + 1, time.perf_counter() - start, [best_move]
    )
