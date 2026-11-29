"""Move ordering: promotions, captures (MVV-LVA), checks, then quiet moves.

Phase 2, Step 1. See docs/notes/phase2.md.

Alpha-Beta cuts off as soon as it finds a move that is "good enough". If the best move is
tried FIRST at every node, the tree shrinks from about b^d to about b^(d/2) nodes. We cannot
know the best move in advance, so we guess: the most promising moves first.

MVV-LVA = Most Valuable Victim, Least Valuable Attacker. Pawn takes queen is tried before
queen takes pawn, because capturing a big piece with a small one almost always wins material.
"""

from __future__ import annotations

import chess

# Piece ranks for MVV-LVA (only the order matters, not the exact values).
RANK: dict[chess.PieceType, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 2,
    chess.BISHOP: 3,
    chess.ROOK: 4,
    chess.QUEEN: 5,
    chess.KING: 6,
}

TT_BONUS = 1_000_000  # a move remembered from an earlier search goes first (used from Step 4)
QUEEN_PROMOTION = 2_000
UNDER_PROMOTION = 200
CAPTURE_BASE = 1_000  # + 10 * victim rank - attacker rank
CHECK_BONUS = 500


def move_score(board: chess.Board, move: chess.Move, tt_move: chess.Move | None = None) -> int:
    """Higher = search earlier."""
    if tt_move is not None and move == tt_move:
        return TT_BONUS
    score = 0
    if board.is_capture(move):
        # En passant lands on an empty square, so the victim lookup returns None: a pawn.
        victim = board.piece_type_at(move.to_square) or chess.PAWN
        attacker = board.piece_type_at(move.from_square) or chess.PAWN
        score += CAPTURE_BASE + 10 * RANK[victim] - RANK[attacker]
    if move.promotion:
        score += QUEEN_PROMOTION if move.promotion == chess.QUEEN else UNDER_PROMOTION
    if board.gives_check(move):
        score += CHECK_BONUS
    return score


def order_moves(board: chess.Board, tt_move: chess.Move | None = None) -> list[chess.Move]:
    """Legal moves, best-looking first. Ties keep python-chess's generation order (stable)."""
    moves = list(board.legal_moves)
    moves.sort(key=lambda m: move_score(board, m, tt_move), reverse=True)
    return moves
