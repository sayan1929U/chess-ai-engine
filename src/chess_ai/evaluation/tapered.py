"""Tapered evaluation: blend a middlegame and an endgame score by game phase (Phase 4).

Why: a king belongs in the corner while queens are on the board and in the centre once they are
gone; a passed pawn is worth far more with few pieces left. One set of numbers cannot say both,
so there are two (middlegame, endgame) and the blend slides from one to the other:

    phase = knights + bishops + 2*rooks + 4*queens          (24 at the start, 0 with only pawns)
    score = (mg * phase + eg * (24 - phase)) / 24

mg and eg are each: piece-square tables (positional part only) + sum(weight * feature), with the
features from `features.py`. Material is just another weight, so Texel tuning can adjust it.
`TunedEvaluator` is the same evaluator with weights loaded from `tuned_weights.json`.
"""

from __future__ import annotations

import json
from operator import mul
from pathlib import Path

import chess

from chess_ai.evaluation import features
from chess_ai.evaluation.pst import _TABLES

MAX_PHASE = 24
_PHASE = {chess.KNIGHT: 1, chess.BISHOP: 1, chess.ROOK: 2, chess.QUEEN: 4}
WEIGHTS_FILE = Path(__file__).with_name("tuned_weights.json")

# fmt: off
_KING_ENDGAME = [
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10, 0, 0, -10, -20, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -30, 0, 0, 0, 0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
]
# fmt: on

# (middlegame, endgame) starting values, before any tuning
DEFAULT_WEIGHTS: dict[str, tuple[float, float]] = {
    "pawn": (100, 100),
    "knight": (320, 320),
    "bishop": (330, 330),
    "rook": (500, 500),
    "queen": (900, 900),
    "bishop_pair": (30, 40),
    "doubled_pawn": (-10, -20),
    "isolated_pawn": (-10, -15),
    "passed_pawn": (10, 20),
    "passed_rank": (0, 8),
    "rook_open_file": (20, 10),
    "rook_semi_open_file": (10, 10),
    "rook_on_7th": (20, 20),
    "king_pawn_shield": (10, 0),
    "king_open_file": (-15, 0),
    "king_zone_attacks": (-4, 0),
    "mobility_knight": (4, 4),
    "mobility_bishop": (4, 4),
    "mobility_rook": (2, 4),
    "mobility_queen": (1, 2),
    "tempo": (10, 10),
}


def _square_tables() -> tuple[dict[bool, list[list[int]]], dict[bool, list[list[int]]]]:
    """mg[color][piece_type][square], eg[...]: positional bonus only (no material)."""
    mg: dict[bool, list[list[int]]]
    eg: dict[bool, list[list[int]]]
    mg = {c: [[0] * 64 for _ in range(7)] for c in (chess.WHITE, chess.BLACK)}
    eg = {c: [[0] * 64 for _ in range(7)] for c in (chess.WHITE, chess.BLACK)}
    for piece_type, table in _TABLES.items():
        end = _KING_ENDGAME if piece_type == chess.KING else table
        for square in range(64):
            rank, file = divmod(square, 8)
            w, b = (7 - rank) * 8 + file, rank * 8 + file
            mg[chess.WHITE][piece_type][square] = table[w]
            mg[chess.BLACK][piece_type][square] = table[b]
            eg[chess.WHITE][piece_type][square] = end[w]
            eg[chess.BLACK][piece_type][square] = end[b]
    return mg, eg


_PST_MG, _PST_EG = _square_tables()


def terms_reference(board: chess.Board) -> tuple[float, float, int, list[float]]:
    """Straightforward `terms` (oracle for the fast one; tests compare them).

    (pst_mg, pst_eg, phase, features), all from White's point of view.

    Texel tuning needs these separately: the weights multiply the features, the rest is fixed.
    """
    pst_mg = pst_eg = 0
    phase = 0
    for square, piece in board.piece_map().items():
        sign = 1 if piece.color == chess.WHITE else -1
        pst_mg += sign * _PST_MG[piece.color][piece.piece_type][square]
        pst_eg += sign * _PST_EG[piece.color][piece.piece_type][square]
        phase += _PHASE.get(piece.piece_type, 0)
    return pst_mg, pst_eg, min(phase, MAX_PHASE), features.extract_reference(board)


_PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)


def terms(board: chess.Board) -> tuple[float, float, int, list[float]]:
    """(pst_mg, pst_eg, phase, features), all from White's point of view.

    Texel tuning needs these separately: the weights multiply the features, the rest is fixed.
    Same numbers as `terms_reference`, but walks bitboards instead of building piece_map().
    """
    pst_mg = pst_eg = 0
    phase = 0
    for color, sign in ((chess.WHITE, 1), (chess.BLACK, -1)):
        mg_tables = _PST_MG[color]
        eg_tables = _PST_EG[color]
        for pt in _PIECE_TYPES:
            mask = int(board.pieces_mask(pt, color))
            if not mask:
                continue
            mg_table, eg_table = mg_tables[pt], eg_tables[pt]
            for square in chess.scan_forward(mask):
                pst_mg += sign * mg_table[square]
                pst_eg += sign * eg_table[square]
            phase += _PHASE.get(pt, 0) * mask.bit_count()
    return pst_mg, pst_eg, min(phase, MAX_PHASE), features.extract(board)


def load_weights(path: Path = WEIGHTS_FILE) -> dict[str, tuple[float, float]]:
    """Tuned weights if the file exists (missing names fall back to the defaults)."""
    weights = dict(DEFAULT_WEIGHTS)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        for name, pair in data["weights"].items():
            if name in weights:
                weights[name] = (float(pair[0]), float(pair[1]))
    return weights


class TaperedEvaluator:
    """Centipawns from the side-to-move perspective, hand-set weights."""

    def __init__(self, weights: dict[str, tuple[float, float]] | None = None) -> None:
        weights = weights if weights is not None else DEFAULT_WEIGHTS
        self.mg = [weights[name][0] for name in features.NAMES]
        self.eg = [weights[name][1] for name in features.NAMES]

    def evaluate(self, board: chess.Board) -> int:
        pst_mg, pst_eg, phase, feats = terms(board)
        mg = pst_mg + sum(map(mul, self.mg, feats))
        eg = pst_eg + sum(map(mul, self.eg, feats))
        score = (mg * phase + eg * (MAX_PHASE - phase)) / MAX_PHASE
        value = round(score)
        return value if board.turn == chess.WHITE else -value


class TunedEvaluator(TaperedEvaluator):
    """The same evaluator with weights from tuned_weights.json (defaults if absent)."""

    def __init__(self) -> None:
        super().__init__(load_weights())
