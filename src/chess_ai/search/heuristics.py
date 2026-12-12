"""Killer moves and the history heuristic: learn which QUIET moves tend to cause cutoffs.

Phase 2, Step 3. See docs/notes/phase2.md.

MVV-LVA orders captures well, but most moves are quiet and look identical to it. Two cheap
memories help:
  killer moves: a quiet move that caused a cutoff at ply p is probably also good in the
                sibling positions at the same ply (a "killer"). We keep the last 2 per ply.
  history:      a running score per (side, from-square, to-square), raised by depth^2 each
                time that quiet move causes a cutoff, anywhere in the tree.
Neither changes the result of the search, only the order moves are tried in.
"""

from __future__ import annotations

import chess

MAX_PLY = 128
KILLER_SLOTS = 2


class Heuristics:
    def __init__(self) -> None:
        self.killers: list[list[chess.Move]] = [[] for _ in range(MAX_PLY)]
        # history[color][from_square][to_square]
        self.history: list[list[list[int]]] = [[[0] * 64 for _ in range(64)] for _ in range(2)]

    def record_cutoff(self, board: chess.Board, move: chess.Move, depth: int, ply: int) -> None:
        """Call when `move` caused a beta cutoff. Only quiet moves are remembered."""
        if board.is_capture(move) or move.promotion:
            return
        if ply < MAX_PLY:
            slot = self.killers[ply]
            if move in slot:
                slot.remove(move)
            slot.insert(0, move)
            del slot[KILLER_SLOTS:]
        self.history[board.turn][move.from_square][move.to_square] += depth * depth

    def killers_at(self, ply: int) -> list[chess.Move]:
        return self.killers[ply] if ply < MAX_PLY else []

    def history_score(self, color: chess.Color, move: chess.Move) -> int:
        return self.history[color][move.from_square][move.to_square]
