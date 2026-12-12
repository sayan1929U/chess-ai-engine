"""Phase 2 Step 4: Zobrist hashing."""

from __future__ import annotations

import json
import random
from pathlib import Path

import chess
import chess.polyglot
import pytest

from chess_ai.search.zobrist import update_key, zobrist_key

POSITIONS = json.loads(
    (Path(__file__).parents[1] / "experiments/benchmarks/positions.json").read_text(
        encoding="utf-8-sig"
    )
)["positions"]
FENS = [p["fen"] for p in POSITIONS]


def random_game(seed: int, plies: int = 80) -> list[chess.Board]:
    """Boards along a random game (a copy before every move)."""
    rng = random.Random(seed)
    board = chess.Board()
    boards = []
    for _ in range(plies):
        moves = list(board.legal_moves)
        if not moves:
            break
        boards.append(board.copy())
        board.push(rng.choice(moves))
    return boards


def test_start_position_matches_known_polyglot_key() -> None:
    assert zobrist_key(chess.Board()) == 0x463B96181691FC9C


@pytest.mark.parametrize("fen", FENS)
def test_matches_polyglot_on_benchmark_positions(fen: str) -> None:
    board = chess.Board(fen)
    assert zobrist_key(board) == chess.polyglot.zobrist_hash(board)


def test_matches_polyglot_on_random_games() -> None:
    for seed in range(20):
        for board in random_game(seed):
            assert zobrist_key(board) == chess.polyglot.zobrist_hash(board)


def test_incremental_equals_full_on_random_games() -> None:
    for seed in range(12):
        for board in random_game(seed, 100):
            key = zobrist_key(board)
            for move in board.legal_moves:
                expected = board.copy()
                expected.push(move)
                assert update_key(key, board, move) == zobrist_key(expected), (board.fen(), move)


@pytest.mark.parametrize(
    "fen, uci",
    [
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),  # castling short
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1"),  # castling long
        ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8"),
        ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8"),
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),  # en passant capture
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"),  # promotion
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8n"),  # underpromotion
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "a1a8"),  # rook captures rook: rights change
        ("4k3/8/8/3p4/4P3/8/8/4K3 b - - 0 1", "d5e4"),
        ("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1", "e2e4"),  # double push creating legal ep
    ],
)
def test_special_moves_update_correctly(fen: str, uci: str) -> None:
    board = chess.Board(fen)
    move = chess.Move.from_uci(uci)
    assert move in board.legal_moves
    expected = board.copy()
    expected.push(move)
    assert update_key(zobrist_key(board), board, move) == zobrist_key(expected)


def test_update_leaves_the_board_unchanged() -> None:
    board = chess.Board(FENS[1])
    before, stack = board.fen(), list(board.move_stack)
    for move in board.legal_moves:
        update_key(zobrist_key(board), board, move)
    assert board.fen() == before and list(board.move_stack) == stack


def test_transposition_gives_the_same_key() -> None:
    a, b = chess.Board(), chess.Board()
    for uci in ["g1f3", "g8f6", "b1c3", "b8c6"]:
        a.push_uci(uci)
    for uci in ["b1c3", "b8c6", "g1f3", "g8f6"]:
        b.push_uci(uci)
    assert zobrist_key(a) == zobrist_key(b)


def test_side_to_move_changes_the_key() -> None:
    white = chess.Board(FENS[1])
    black = chess.Board(FENS[1])
    black.turn = chess.BLACK
    assert zobrist_key(white) != zobrist_key(black)


def test_en_passant_counts_only_when_a_capture_is_legal() -> None:
    nobody_can_capture = chess.Board("4k3/8/8/8/4P3/8/8/4K3 b - e3 0 1")
    same_without_flag = chess.Board("4k3/8/8/8/4P3/8/8/4K3 b - - 0 1")
    assert zobrist_key(nobody_can_capture) == zobrist_key(same_without_flag)
    can_capture = chess.Board("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1")
    cannot_flag_off = chess.Board("4k3/8/8/8/3pP3/8/8/4K3 b - - 0 1")
    assert zobrist_key(can_capture) != zobrist_key(cannot_flag_off)


def test_castling_rights_change_the_key() -> None:
    full = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    partial = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w Kkq - 0 1")
    assert zobrist_key(full) != zobrist_key(partial)


def test_no_collisions_among_distinct_positions() -> None:
    seen: dict[int, str] = {}
    for seed in range(30):
        for board in random_game(seed, 100):
            fen = " ".join(board.epd().split()[:4])
            key = zobrist_key(board)
            if key in seen:
                assert seen[key] == fen, "two different positions share a key"
            seen[key] = fen
    assert len(seen) > 1500
