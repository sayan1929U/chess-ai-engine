"""Zobrist hashing (Polyglot keys)."""

from __future__ import annotations

import chess
from chess.polyglot import POLYGLOT_RANDOM_ARRAY as KEYS

CASTLING = 768
EN_PASSANT = 772
WHITE_TO_MOVE = 780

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
    piece = board.piece_at(move.from_square)
    assert piece is not None, "no piece on the from-square"
    color, kind = piece.color, piece.piece_type
    key ^= _piece_key(kind, color, move.from_square)
    key ^= _piece_key(move.promotion or kind, color, move.to_square)
    if board.is_en_passant(move):
        captured_square = move.to_square + (-8 if color == chess.WHITE else 8)
        key ^= _piece_key(chess.PAWN, not color, captured_square)
    else:
        captured = board.piece_at(move.to_square)
        if captured is not None:
            key ^= _piece_key(captured.piece_type, captured.color, move.to_square)
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        if chess.square_file(move.to_square) > chess.square_file(move.from_square):
            rook_from, rook_to = chess.square(7, rank), chess.square(5, rank)
        else:
            rook_from, rook_to = chess.square(0, rank), chess.square(3, rank)
        key ^= _piece_key(chess.ROOK, color, rook_from)
        key ^= _piece_key(chess.ROOK, color, rook_to)
    before = board.clean_castling_rights()
    after = before & ~chess.BB_SQUARES[move.from_square] & ~chess.BB_SQUARES[move.to_square]
    if kind == chess.KING:
        after &= ~(chess.BB_RANK_1 if color == chess.WHITE else chess.BB_RANK_8)
    key ^= _castling_key(before) ^ _castling_key(after)
    if board.has_legal_en_passant():
        assert board.ep_square is not None
        key ^= KEYS[EN_PASSANT + chess.square_file(board.ep_square)]
    if kind == chess.PAWN and abs(move.to_square - move.from_square) == 16:
        board.push(move)
        if board.has_legal_en_passant():
            assert board.ep_square is not None
            key ^= KEYS[EN_PASSANT + chess.square_file(board.ep_square)]
        board.pop()
    return key ^ KEYS[WHITE_TO_MOVE]


def null_key(key: int, board: chess.Board) -> int:
    """Key after a null move (the side to move passes). Call before pushing the null move."""
    if board.has_legal_en_passant():  # a null move clears the en-passant square
        assert board.ep_square is not None
        key ^= KEYS[EN_PASSANT + chess.square_file(board.ep_square)]
    return key ^ KEYS[WHITE_TO_MOVE]
