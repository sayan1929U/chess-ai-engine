"""Command-line interface (Phase 1, Step 6)."""

import sys

import chess
import pytest

from chess_ai.interfaces import cli
from chess_ai.interfaces.cli import outcome_text, parse_move, render


def test_parse_move_accepts_san_and_uci() -> None:
    board = chess.Board()
    assert parse_move(board, "Nf3") == chess.Move.from_uci("g1f3")
    assert parse_move(board, "e2e4") == chess.Move.from_uci("e2e4")
    assert parse_move(board, " e4 ") == chess.Move.from_uci("e2e4")


def test_parse_move_rejects_garbage_and_illegal() -> None:
    board = chess.Board()
    assert parse_move(board, "hello") is None
    assert parse_move(board, "") is None
    assert parse_move(board, "e2e5") is None  # not legal from the start
    assert parse_move(board, "Qd4") is None  # no queen move to d4


def test_render_has_coordinates() -> None:
    text = render(chess.Board())
    assert text.splitlines()[0].startswith("8")
    assert text.splitlines()[-1].strip() == "a b c d e f g h"
    assert len(text.splitlines()) == 9


def test_outcome_text_checkmate() -> None:
    board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert outcome_text(board) == "Checkmate. Black wins."


def test_outcome_text_stalemate_and_insufficient() -> None:
    assert outcome_text(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")) == "Draw (stalemate)."
    kk = chess.Board("8/8/4k3/8/8/3K4/8/8 w - - 0 1")
    assert outcome_text(kk) == "Draw (insufficient material)."


def test_outcome_text_unfinished_game() -> None:
    assert outcome_text(chess.Board()) == "Game stopped."


def test_scripted_session(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A human types garbage, then e4, then quits; the engine must answer in between."""
    inputs = iter(["bogus", "e4", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    monkeypatch.setattr(sys, "argv", ["cli", "--depth", "1", "--color", "white"])
    cli.main()
    out = capsys.readouterr().out
    assert "Not a legal move" in out
    assert "Engine plays" in out
    assert "Game stopped." in out
