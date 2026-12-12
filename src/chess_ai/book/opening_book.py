"""Opening book: play known theory instantly instead of searching.

Phase 3. See docs/notes/phase3.md.

Two sources, one interface:
  OpeningBook.from_lines(...)  a small built-in book made from mainline opening moves (no file
                               needed). Every position along a line remembers the move played;
                               a move that appears in several lines is more likely.
  book_move(board, path)       a real Polyglot .bin book file (chess.polyglot reader).
Both are keyed by the Zobrist hash, so transpositions (reaching a book position by another move
order) are found too.
"""

from __future__ import annotations

import random
from collections.abc import Iterable

import chess
import chess.polyglot

from chess_ai.search.zobrist import zobrist_key

# Mainline opening lines in UCI notation, each from the starting position.
DEFAULT_LINES = [
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7",  # Ruy Lopez
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d3 d7d6",  # Italian, Giuoco Pianissimo
    "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8c5 c2c3 d7d6",  # Italian, move-order twin
    "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 g8f6 d4c6 b7c6",  # Scotch
    "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6 e5f3 f6e4 d2d4 d6d5",  # Petroff
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6",  # Sicilian Najdorf
    "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 d7d6",  # Sicilian Classical
    "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5",  # Sicilian Sveshnikov
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6 c1g5 f8e7 e4e5 f6d7",  # French
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5 e4g3 f5g6",  # Caro-Kann
    "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5 d2d4 g8f6 g1f3 c7c6",  # Scandinavian
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7 e2e3 e8g8",  # Queen's Gambit Declined
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 d5c4 a2a4 c8f5",  # Slav
    "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6 e2e3 e7e6 f1c4 c7c5",  # Queen's Gambit Accepted
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 g1f3 e8g8",  # King's Indian
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8 f1d3 d7d5",  # Nimzo-Indian
    "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6 g2g3 c8b7 f1g2 f8e7",  # Queen's Indian
    "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5 c4d5 f6d5 e2e4 d5c3",  # Grunfeld
    "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6 g2g3 d7d5 c4d5 f6d5",  # English
    "c2c4 g8f6 b1c3 e7e6 e2e4 d7d5 e4e5 d5d4 e5f6 d4c3",  # English, sharp line
    "g1f3 d7d5 g2g3 g8f6 f1g2 e7e6 e1g1 f8e7 d2d3 e8g8",  # Reti
    "d2d4 d7d5 g1f3 g8f6 c1f4 e7e6 e2e3 c7c5 c2c3 b8c6",  # London
]


class OpeningBook:
    def __init__(self, seed: int = 0) -> None:
        self.entries: dict[int, dict[chess.Move, int]] = {}
        self.rng = random.Random(seed)

    @classmethod
    def from_lines(cls, lines: Iterable[str], seed: int = 0) -> OpeningBook:
        book = cls(seed)
        for line in lines:
            board = chess.Board()
            for uci in line.split():
                move = chess.Move.from_uci(uci)
                if move not in board.legal_moves:
                    raise ValueError(f"illegal book move {uci} in line: {line}")
                counts = book.entries.setdefault(zobrist_key(board), {})
                counts[move] = counts.get(move, 0) + 1
                board.push(move)
        return book

    def __len__(self) -> int:
        return len(self.entries)

    def pick(self, board: chess.Board) -> chess.Move | None:
        """A legal book move for this position (weighted by how many lines use it), or None."""
        counts = self.entries.get(zobrist_key(board))
        if not counts:
            return None
        moves = [m for m in counts if m in board.legal_moves]
        if not moves:
            return None
        return self.rng.choices(moves, weights=[counts[m] for m in moves])[0]


def default_book(seed: int = 0) -> OpeningBook:
    return OpeningBook.from_lines(DEFAULT_LINES, seed)


def book_move(board: chess.Board, path: str) -> chess.Move | None:
    """A move from a Polyglot .bin file, or None if the position is not in the book."""
    with chess.polyglot.open_reader(path) as reader:
        try:
            return reader.weighted_choice(board).move
        except IndexError:
            return None
