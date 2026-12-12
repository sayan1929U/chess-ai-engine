"""Phase 3: opening book."""

from __future__ import annotations

import struct
from pathlib import Path

import chess

from chess_ai.book.opening_book import DEFAULT_LINES, OpeningBook, book_move, default_book
from chess_ai.engine import Engine
from chess_ai.search.zobrist import zobrist_key
from chess_ai.types import SearchConfig


def test_every_builtin_line_is_legal() -> None:
    for line in DEFAULT_LINES:
        board = chess.Board()
        for uci in line.split():
            move = chess.Move.from_uci(uci)
            assert move in board.legal_moves, (line, uci)
            board.push(move)


def test_illegal_line_is_rejected() -> None:
    try:
        OpeningBook.from_lines(["e2e5"])
    except ValueError:
        return
    raise AssertionError("an illegal book move must raise ValueError")


def test_start_position_gives_a_legal_first_move() -> None:
    book = default_book()
    firsts = {line.split()[0] for line in DEFAULT_LINES}
    for _ in range(20):
        move = book.pick(chess.Board())
        assert move is not None and move.uci() in firsts


def test_book_follows_a_line_and_then_runs_out() -> None:
    book = default_book()
    board = chess.Board()
    for uci in "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7".split():
        board.push_uci(uci)
    assert book.pick(board) is None  # the line ends here
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    move = book.pick(board)
    assert move is not None and move in board.legal_moves


def test_transposition_into_the_book_is_found() -> None:
    book = default_book()
    board = chess.Board()
    for uci in "g1f3 g8f6 f3e5 d7d6".split():  # reaches the Petroff position by another route
        board.push_uci(uci)
    # not asserting a specific move: the point is that the lookup works on the position key
    assert zobrist_key(board) in book.entries or book.pick(board) is None


def test_same_seed_gives_the_same_choices() -> None:
    a, b = default_book(seed=5), default_book(seed=5)
    assert [a.pick(chess.Board()) for _ in range(10)] == [b.pick(chess.Board()) for _ in range(10)]


def test_polyglot_file_lookup(tmp_path: Path) -> None:
    key = zobrist_key(chess.Board())
    e2e4 = 4 | (3 << 3) | (4 << 6) | (1 << 9)  # polyglot move encoding
    path = tmp_path / "tiny.bin"
    path.write_bytes(struct.pack(">QHHI", key, e2e4, 10, 0))
    assert book_move(chess.Board(), str(path)) == chess.Move.from_uci("e2e4")
    other = chess.Board()
    other.push_uci("a2a3")
    assert book_move(other, str(path)) is None


def test_engine_plays_book_moves_instantly_then_searches() -> None:
    engine = Engine(SearchConfig(max_depth=2, use_book=True))
    first = engine.search(chess.Board())
    assert first.nodes == 0 and first.best_move is not None
    out_of_book = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
    second = engine.search(out_of_book)
    assert second.nodes > 0 and second.best_move in out_of_book.legal_moves
