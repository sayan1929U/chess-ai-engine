"""Zobrist hashing: a 64-bit fingerprint of a position, updated incrementally per move.

Phase 2, Step 4. See docs/notes/phase2.md.

Idea: give every (piece, square) pair, every castling right, every en-passant file and the
side to move its own random 64-bit number. The position's key is the XOR of the numbers for
everything that is true in it. XOR is its own inverse, so making a move only needs to XOR
OUT what disappeared and XOR IN what appeared: O(1) instead of re-reading the whole board.
Two positions reached by different move orders (a "transposition") get the SAME key, which
is what a transposition table needs.

We use the standard Polyglot table of 781 constants (shipped with python-chess), so our keys
equal chess.polyglot.zobrist_hash: that is both our test oracle and what opening books use
(Phase 3). The hashing algorithm itself is written here.
Polyglot layout: [0..767] pieces (64 * kind + square, kind = 2 * (piece_type - 1) + is_white),
[768..771] castling (white short, white long, black short, black long), [772..779] en-passant
file, [780] white to move. En passant counts only when a legal en-passant capture exists,
because only then do two "identical" positions really differ.
"""

from __future__ import annotations

import chess
from chess.polyglot import POLYGLOT_RANDOM_ARRAY as KEYS

CASTLING = 768
EN_PASSANT = 772
WHITE_TO_MOVE = 780

# castling right -> (rook corner square, key index)
_RIGHTS = (
    (chess.H1, CASTLING),
    (chess.A1, CASTLING + 1),
    (chess.H8, CASTLING + 2),
    (chess.A8, CASTLING + 3),
)


def _piece_key(piece_type: chess.PieceType, color: chess.Color, square: chess.Square) -> int:
    kind = 2 * (piece_type - 1) + (1 if color == chess.WHITE else 0)
    return KEYS[64 * kind + square]


def _castling_key(rights: int) -> int:
    key = 0
    for corner, index in _RIGHTS:
        if rights & chess.BB_SQUARES[corner]:
            key ^= KEYS[index]
    return key


def zobrist_key(board: chess.Board) -> int:
    """Hash a position from scratch (used to start a search and to verify the incremental one)."""
    key = 0
    for square, piece in board.piece_map().items():
        key ^= _piece_key(piece.piece_type, piece.color, square)
    key ^= _castling_key(board.clean_castling_rights())
    if board.has_legal_en_passant():
        assert board.ep_square is not None
        key ^= KEYS[EN_PASSANT + chess.square_file(board.ep_square)]
    if board.turn == chess.WHITE:
        key ^= KEYS[WHITE_TO_MOVE]
    return key


def update_key(key: int, board: chess.Board, move: chess.Move) -> int:
    """Key of the position after `move`, computed from the key BEFORE it. Call before push()."""
    piece = board.piece_at(move.from_square)
    assert piece is not None, "no piece on the from-square"
    color, kind = piece.color, piece.piece_type

    # the mover leaves its square and lands on the target (as a new piece if it promotes)
    key ^= _piece_key(kind, color, move.from_square)
    key ^= _piece_key(move.promotion or kind, color, move.to_square)

    # a captured piece disappears (en passant: the pawn is NOT on the target square)
    if board.is_en_passant(move):
        captured_square = move.to_square + (-8 if color == chess.WHITE else 8)
        key ^= _piece_key(chess.PAWN, not color, captured_square)
    else:
        captured = board.piece_at(move.to_square)
        if captured is not None:
            key ^= _piece_key(captured.piece_type, captured.color, move.to_square)

    # castling also moves the rook
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        if chess.square_file(move.to_square) > chess.square_file(move.from_square):
            rook_from, rook_to = chess.square(7, rank), chess.square(5, rank)
        else:
            rook_from, rook_to = chess.square(0, rank), chess.square(3, rank)
        key ^= _piece_key(chess.ROOK, color, rook_from)
        key ^= _piece_key(chess.ROOK, color, rook_to)

    # castling rights: lost when the king or a rook moves, or when a rook is captured
    before = board.clean_castling_rights()
    after = before & ~chess.BB_SQUARES[move.from_square] & ~chess.BB_SQUARES[move.to_square]
    if kind == chess.KING:
        after &= ~(chess.BB_RANK_1 if color == chess.WHITE else chess.BB_RANK_8)
    key ^= _castling_key(before) ^ _castling_key(after)

    # en passant: remove the old file key, add the new one if the move creates a legal capture
    if board.has_legal_en_passant():
        assert board.ep_square is not None
        key ^= KEYS[EN_PASSANT + chess.square_file(board.ep_square)]
    if kind == chess.PAWN and abs(move.to_square - move.from_square) == 16:
        board.push(move)  # rare (double pawn push): ask the rules whether a capture is legal
        if board.has_legal_en_passant():
            assert board.ep_square is not None
            key ^= KEYS[EN_PASSANT + chess.square_file(board.ep_square)]
        board.pop()

    return key ^ KEYS[WHITE_TO_MOVE]  # side to move flips
