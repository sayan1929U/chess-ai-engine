"""Transposition table: remember what the search already learned about a position.

Phase 2, Step 5. See docs/notes/phase2.md.

Different move orders reach the same position (a transposition). The table is keyed by the
Zobrist key and stores, per position: the depth searched, the score, what KIND of score it is,
and the best move. A score found inside an alpha-beta window is not always exact:
  EXACT: alpha < score < beta, the true value
  LOWER: the search failed high (score >= beta): the true value is AT LEAST this
  UPPER: the search failed low  (score <= alpha): the true value is AT MOST this
Mate scores are stored relative to the node, not the root (see score_to_tt), because the same
position can be reached at different distances from the root.
"""

from __future__ import annotations

from typing import NamedTuple

import chess

from chess_ai.types import MATE_BOUND

EXACT, LOWER, UPPER = 0, 1, 2
ENTRY_BYTES = 200  # rough size of one entry in Python, used to turn megabytes into a count


class Entry(NamedTuple):
    depth: int
    score: int
    flag: int
    move: chess.Move | None


def score_to_tt(score: int, ply: int) -> int:
    """Make a mate score independent of the root distance before storing it."""
    if score > MATE_BOUND:
        return score + ply
    if score < -MATE_BOUND:
        return score - ply
    return score


def score_from_tt(score: int, ply: int) -> int:
    """Undo score_to_tt for a node `ply` plies from the root."""
    if score > MATE_BOUND:
        return score - ply
    if score < -MATE_BOUND:
        return score + ply
    return score


class TranspositionTable:
    def __init__(self, size_mb: int = 64) -> None:
        self.max_entries = max(1024, size_mb * 1024 * 1024 // ENTRY_BYTES)
        self.table: dict[int, Entry] = {}
        self.probes = 0
        self.hits = 0

    def __len__(self) -> int:
        return len(self.table)

    def clear(self) -> None:
        self.table.clear()
        self.probes = 0
        self.hits = 0

    def probe(self, key: int) -> Entry | None:
        self.probes += 1
        entry = self.table.get(key)
        if entry is not None:
            self.hits += 1
        return entry

    def store(self, key: int, depth: int, score: int, flag: int, move: chess.Move | None) -> None:
        """Depth-preferred replacement: a shallower result never overwrites a deeper one."""
        old = self.table.get(key)
        if old is not None and old.depth > depth:
            return
        if old is None and len(self.table) >= self.max_entries:
            self.table.clear()  # simple and safe: start over when full
        self.table[key] = Entry(depth, score, flag, move)
