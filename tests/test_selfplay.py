"""Phase 7 demo: self-play writes valid PGN."""

from __future__ import annotations

import dataclasses
import importlib.util
import io
from pathlib import Path

import chess
import chess.pgn
import pytest

from chess_ai.engine import Engine
from chess_ai.interfaces.uci import default_config

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def selfplay():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("selfplay", ROOT / "experiments/selfplay.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_game_is_legal_and_round_trips_through_pgn(selfplay) -> None:  # type: ignore[no-untyped-def]
    engine = Engine(dataclasses.replace(default_config(hash_mb=4, use_book=False), max_depth=2))
    game = selfplay.play_game(engine, seed=3, movetime=0.05, depth=2, max_plies=40)
    text = str(game)
    parsed = chess.pgn.read_game(io.StringIO(text))
    assert parsed is not None
    board = parsed.board()
    for move in parsed.mainline_moves():
        assert move in board.legal_moves
        board.push(move)
    assert len(board.move_stack) == len(list(game.mainline_moves())) <= 40
    assert parsed.headers["Result"] in {"1-0", "0-1", "1/2-1/2", "*"}


def test_same_seed_gives_the_same_game_at_fixed_depth(selfplay) -> None:  # type: ignore[no-untyped-def]
    def moves(seed: int) -> list[str]:
        engine = Engine(dataclasses.replace(default_config(hash_mb=4, use_book=False), max_depth=2))
        game = selfplay.play_game(engine, seed, 0.0, 2, 24)
        return [m.uci() for m in game.mainline_moves()]

    assert moves(7) == moves(7) and moves(7) != moves(8)


def test_unfinished_games_are_marked_with_a_star(selfplay) -> None:  # type: ignore[no-untyped-def]
    engine = Engine(dataclasses.replace(default_config(hash_mb=4, use_book=False), max_depth=1))
    game = selfplay.play_game(engine, seed=1, movetime=0.0, depth=1, max_plies=6)
    assert game.headers["Result"] == "*" and len(list(game.mainline_moves())) == 6
