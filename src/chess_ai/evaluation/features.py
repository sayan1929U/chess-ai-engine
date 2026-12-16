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


def _side_features_reference(
    board: chess.Board, color: chess.Color, out: list[float], sign: int
) -> None:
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


def extract_reference(board: chess.Board) -> list[float]:
    """Straightforward version, kept as the oracle for the fast `extract` (tests compare them)."""
    out = [0.0] * COUNT
    _side_features_reference(board, chess.WHITE, out, 1)
    _side_features_reference(board, chess.BLACK, out, -1)
    out[INDEX["tempo"]] = 1.0 if board.turn == chess.WHITE else -1.0
    return out


# ---- fast version (Phase 5): same numbers, fewer python-chess calls ----

_RANK1 = chess.BB_RANK_1
_FILES8 = [1 << f for f in range(8)]  # a file as one bit of an 8-bit "files" mask
_KING_FILES = [0] * 64  # 8-bit mask of the king's file and its neighbours
_KING_SHIELD = {chess.WHITE: [0] * 64, chess.BLACK: [0] * 64}
for _sq in range(64):
    _f, _r = chess.square_file(_sq), chess.square_rank(_sq)
    _KING_FILES[_sq] = sum(_FILES8[x] for x in range(max(0, _f - 1), min(7, _f + 1) + 1))
    for _c, _step in ((chess.WHITE, 1), (chess.BLACK, -1)):
        _m = 0
        for _x in range(max(0, _f - 1), min(7, _f + 1) + 1):
            for _d in (1, 2):
                if 0 <= _r + _step * _d < 8:
                    _m |= chess.BB_SQUARES[chess.square(_x, _r + _step * _d)]
        _KING_SHIELD[_c][_sq] = _m
_POPCOUNT = int.bit_count
_I = INDEX
_FILE_FLOOD_SHIFTS = (8, 16, 32)


def _file_set(pawns: int) -> int:
    """8-bit mask of the files that hold at least one of these pawns."""
    fill = pawns
    for shift in _FILE_FLOOD_SHIFTS:
        fill |= fill >> shift
    return fill & 0xFF


def extract(board: chess.Board) -> list[float]:
    """Feature vector, White minus Black (tempo: +1 White to move, -1 Black to move).

    Gives exactly the same numbers as `extract_reference`.
    """
    out = [0.0] * COUNT
    # (indexing by colour: chess.WHITE is True and chess.BLACK is False, so use dicts)
    kings = {c: board.king(c) for c in (chess.WHITE, chess.BLACK)}
    zones = {}  # squares around the ENEMY king: what this colour attacks to pressure it
    for c in (chess.WHITE, chess.BLACK):
        k = kings[not c]
        zones[c] = chess.BB_KING_ATTACKS[k] if k is not None else 0
    attack_on_zone = {chess.WHITE: 0, chess.BLACK: 0}  # attacks by that colour on that zone
    for color in (chess.WHITE, chess.BLACK):
        sign = 1 if color == chess.WHITE else -1
        enemy = not color
        own = int(board.occupied_co[color])
        pawns = int(board.pieces_mask(chess.PAWN, color))
        enemy_pawns = int(board.pieces_mask(chess.PAWN, enemy))
        zone = zones[color]
        zone_attacks = 0

        n_pawns = _POPCOUNT(pawns)
        out[0] += sign * n_pawns
        for pt, slot in ((chess.KNIGHT, 1), (chess.BISHOP, 2), (chess.ROOK, 3), (chess.QUEEN, 4)):
            mask = int(board.pieces_mask(pt, color))
            if not mask:
                continue
            out[slot] += sign * _POPCOUNT(mask)
            if pt == chess.BISHOP and _POPCOUNT(mask) >= 2:
                out[_I["bishop_pair"]] += sign
            mob = 0
            for sq in chess.scan_forward(mask):
                att = int(board.attacks_mask(sq))
                mob += _POPCOUNT(att & ~own)
                zone_attacks += _POPCOUNT(att & zone)
                if pt == chess.ROOK:
                    file_mask = _FILE_MASK[sq & 7]
                    if not pawns & file_mask:
                        name = (
                            "rook_semi_open_file" if enemy_pawns & file_mask else "rook_open_file"
                        )
                        out[_I[name]] += sign
                    if (sq >> 3) == (6 if color == chess.WHITE else 1):
                        out[_I["rook_on_7th"]] += sign
            out[_MOBILITY_SLOT[pt]] += sign * mob

        # pawns: their attacks on the enemy king zone, structure, passed pawns
        files = _file_set(pawns)
        out[_I["doubled_pawn"]] += sign * (n_pawns - _POPCOUNT(files))
        isolated_files = files & ~(((files << 1) & 0xFF) | (files >> 1))
        for f in range(8):
            if isolated_files >> f & 1:
                out[_I["isolated_pawn"]] += sign * _POPCOUNT(pawns & _FILE_MASK[f])
        front = _FRONT[color]
        for sq in chess.scan_forward(pawns):
            zone_attacks += _POPCOUNT(int(board.attacks_mask(sq)) & zone)
            if not enemy_pawns & front[sq]:
                out[_I["passed_pawn"]] += sign
                rank = sq >> 3
                relative = rank if color == chess.WHITE else 7 - rank
                out[_I["passed_rank"]] += sign * max(0, relative - 1)

        king = kings[color]
        if king is not None:
            out[_I["king_pawn_shield"]] += sign * _POPCOUNT(pawns & _KING_SHIELD[color][king])
            kf = _KING_FILES[king]
            out[_I["king_open_file"]] += sign * (_POPCOUNT(kf) - _POPCOUNT(files & kf))
            zone_attacks += _POPCOUNT(chess.BB_KING_ATTACKS[king] & zone)
        attack_on_zone[color] = zone_attacks

    # king_zone_attacks of colour c = attacks by the enemy on c's king zone
    out[_I["king_zone_attacks"]] = float(attack_on_zone[chess.BLACK] - attack_on_zone[chess.WHITE])
    out[_I["tempo"]] = 1.0 if board.turn == chess.WHITE else -1.0
    return out
