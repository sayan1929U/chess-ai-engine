"""Hand-crafted features for the tapered evaluator (Phase 4).

Every feature is a count taken as (White minus Black), so the evaluation is a weighted sum
of features and each weight can be tuned from data (Texel tuning, experiments/tuning/texel.py).
The last feature, tempo, is +1 when White is to move and -1 otherwise.
"""

from __future__ import annotations

import chess

NAMES = [
    "pawn",
    "knight",
    "bishop",
    "rook",
    "queen",
    "bishop_pair",
    "doubled_pawn",
    "isolated_pawn",
    "passed_pawn",
    "passed_rank",
    "rook_open_file",
    "rook_semi_open_file",
    "rook_on_7th",
    "king_pawn_shield",
    "king_open_file",
    "king_zone_attacks",
    "mobility_knight",
    "mobility_bishop",
    "mobility_rook",
    "mobility_queen",
    "tempo",
]
COUNT = len(NAMES)
INDEX = {name: i for i, name in enumerate(NAMES)}

_FILE_MASK = [chess.BB_FILES[f] for f in range(8)]
_ADJACENT = [
    (_FILE_MASK[f - 1] if f > 0 else 0) | (_FILE_MASK[f + 1] if f < 7 else 0) for f in range(8)
]
_MOBILITY_SLOT = {
    chess.KNIGHT: INDEX["mobility_knight"],
    chess.BISHOP: INDEX["mobility_bishop"],
    chess.ROOK: INDEX["mobility_rook"],
    chess.QUEEN: INDEX["mobility_queen"],
}
_MATERIAL_SLOT = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
}


def _front_mask(square: int, color: bool) -> int:
    """Squares in front of `square` (own direction) on its file and the two neighbouring files."""
    file = chess.square_file(square)
    rank = chess.square_rank(square)
    files = _FILE_MASK[file] | _ADJACENT[file]
    ranks = 0
    r_range = range(rank + 1, 8) if color == chess.WHITE else range(0, rank)
    for r in r_range:
        ranks |= chess.BB_RANKS[r]
    return files & ranks


_FRONT = {
    chess.WHITE: [_front_mask(s, chess.WHITE) for s in range(64)],
    chess.BLACK: [_front_mask(s, chess.BLACK) for s in range(64)],
}


def side_features(board: chess.Board, color: chess.Color, out: list[float], sign: int) -> None:
    """Add `sign` times this colour's features into `out`."""
    enemy = not color
    own_pawns = int(board.pieces_mask(chess.PAWN, color))
    enemy_pawns = int(board.pieces_mask(chess.PAWN, enemy))
    own_mask = int(board.occupied_co[color])

    for piece_type, slot in _MATERIAL_SLOT.items():
        out[slot] += sign * len(board.pieces(piece_type, color))
    if len(board.pieces(chess.BISHOP, color)) >= 2:
        out[INDEX["bishop_pair"]] += sign

    for file in range(8):
        on_file = own_pawns & _FILE_MASK[file]
        count = chess.popcount(on_file)
        if count > 1:
            out[INDEX["doubled_pawn"]] += sign * (count - 1)
        if count and not own_pawns & _ADJACENT[file]:
            out[INDEX["isolated_pawn"]] += sign * count

    for square in chess.scan_forward(own_pawns):
        if not enemy_pawns & _FRONT[color][square]:
            out[INDEX["passed_pawn"]] += sign
            rank = chess.square_rank(square)
            relative = rank if color == chess.WHITE else 7 - rank
            out[INDEX["passed_rank"]] += sign * max(0, relative - 1)

    for square in board.pieces(chess.ROOK, color):
        file_mask = _FILE_MASK[chess.square_file(square)]
        if not own_pawns & file_mask:
            name = "rook_semi_open_file" if enemy_pawns & file_mask else "rook_open_file"
            out[INDEX[name]] += sign
        if chess.square_rank(square) == (6 if color == chess.WHITE else 1):
            out[INDEX["rook_on_7th"]] += sign

    king = board.king(color)
    if king is not None:
        k_file = chess.square_file(king)
        k_rank = chess.square_rank(king)
        shield_ranks = (
            (k_rank + 1, k_rank + 2) if color == chess.WHITE else (k_rank - 1, k_rank - 2)
        )
        shield = 0
        for f in range(max(0, k_file - 1), min(7, k_file + 1) + 1):
            if not own_pawns & _FILE_MASK[f]:
                out[INDEX["king_open_file"]] += sign
            for r in shield_ranks:
                if 0 <= r < 8 and own_pawns & chess.BB_SQUARES[chess.square(f, r)]:
                    shield += 1
        out[INDEX["king_pawn_shield"]] += sign * shield
        attacks = 0
        for square in chess.scan_forward(chess.BB_KING_ATTACKS[king]):
            attacks += chess.popcount(int(board.attackers_mask(enemy, square)))
        out[INDEX["king_zone_attacks"]] += sign * attacks

    for piece_type, slot in _MOBILITY_SLOT.items():
        for square in board.pieces(piece_type, color):
            out[slot] += sign * chess.popcount(int(board.attacks_mask(square)) & ~own_mask)


def extract(board: chess.Board) -> list[float]:
    """Feature vector, White minus Black (tempo: +1 White to move, -1 Black to move)."""
    out = [0.0] * COUNT
    side_features(board, chess.WHITE, out, 1)
    side_features(board, chess.BLACK, out, -1)
    out[INDEX["tempo"]] = 1.0 if board.turn == chess.WHITE else -1.0
    return out
