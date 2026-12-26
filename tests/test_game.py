"""Phase 9: GUI game logic (no window needed)."""

from __future__ import annotations

import dataclasses

import chess
import pytest

from chess_ai.engine import Engine
from chess_ai.interfaces.game import Game
from chess_ai.interfaces.uci import default_config
from chess_ai.types import MATE


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(dataclasses.replace(default_config(hash_mb=4, use_book=False), max_depth=3))


def new(engine: Engine, color: bool = chess.WHITE) -> Game:
    game = Game(engine, color, movetime=0.1)
    game.new_game()
    return game


def engine_reply(game: Game) -> chess.Move:
    move, result = game.compute_engine_move()
    game.apply_engine_move(move, result)
    return move


def test_start_state(engine: Engine) -> None:
    game = new(engine)
    assert game.status() == "Your move" and not game.over and not game.engine_to_move
    assert game.eval_text() == "-" and game.eval_fraction() == 0.5 and game.pv_text() == ""


def test_selecting_a_piece_shows_its_legal_targets(engine: Engine) -> None:
    game = new(engine)
    assert not game.click(chess.E2)
    assert game.selected == chess.E2 and game.targets == {chess.E3, chess.E4}
    game.click(chess.E5)  # an empty square that is not a target deselects
    assert game.selected is None and not game.targets
    game.click(chess.E7)  # the engine's piece cannot be selected
    assert game.selected is None


def test_playing_a_move_and_the_engine_reply(engine: Engine) -> None:
    game = new(engine)
    game.click(chess.E2)
    assert game.click(chess.E4)
    assert game.board.move_stack[-1] == chess.Move.from_uci("e2e4")
    assert game.engine_to_move and game.san == ["e4"]
    assert not game.click(chess.D2)  # not the human's turn
    reply = engine_reply(game)
    assert reply in game.board.move_stack and len(game.san) == 2
    assert game.last_move == reply and game.status() == "Your move"
    assert game.info is not None and game.eval_white is not None


def test_board_is_untouched_while_the_engine_searches(engine: Engine) -> None:
    game = new(engine)
    game.click(chess.D2)
    game.click(chess.D4)
    before = game.board.fen()
    move, _ = game.compute_engine_move()
    assert game.board.fen() == before and move in game.board.legal_moves


def test_pawn_reaching_the_last_rank_promotes_to_a_queen(engine: Engine) -> None:
    game = new(engine)
    game.board = chess.Board("8/P6k/8/8/8/8/8/K7 w - - 0 1")
    game.click(chess.A7)
    assert game.click(chess.A8)
    assert game.board.piece_at(chess.A8) == chess.Piece(chess.QUEEN, chess.WHITE)
    assert game.san[-1].startswith("a8=Q")


def test_human_can_play_black(engine: Engine) -> None:
    game = Game(engine, chess.BLACK, movetime=0.1)
    assert game.engine_to_move  # White (the engine) moves first
    assert not game.click(chess.E7)
    engine_reply(game)
    assert game.eval_white is not None and game.status() == "Your move"
    game.click(chess.E7)
    assert game.click(chess.E5)


def test_eval_is_reported_from_whites_point_of_view(engine: Engine) -> None:
    game = new(engine)
    move = chess.Move.from_uci("e2e4")
    game.board.push(move)  # Black (the engine) is about to move; pretend it is winning
    game.san.append("e4")
    fake = dataclasses.replace(engine.search(chess.Board(), depth=1), score=300)
    black_move = list(game.board.legal_moves)[0]
    game.apply_engine_move(black_move, fake)
    assert game.eval_white == -300  # +300 for Black is -300 for White
    assert game.eval_text() == "-3.00" and game.eval_fraction() < 0.5


def test_eval_fraction_is_monotonic_and_bounded(engine: Engine) -> None:
    game = new(engine)
    values = []
    for cp in (-2000, -300, 0, 300, 2000):
        game.eval_white = cp
        values.append(game.eval_fraction())
    assert values == sorted(values) and 0 < values[0] < 0.5 < values[-1] < 1
    game.eval_white = MATE - 3
    assert game.eval_text() == "mate"


def test_undo_takes_back_a_full_turn(engine: Engine) -> None:
    game = new(engine)
    assert not game.undo()
    game.click(chess.E2)
    game.click(chess.E4)
    assert game.undo() and not game.board.move_stack and game.san == []  # engine had not moved
    game.click(chess.E2)
    game.click(chess.E4)
    engine_reply(game)
    assert game.undo() and not game.board.move_stack
    assert game.info is None and game.last_move is None


def test_new_game_resets_and_can_switch_sides(engine: Engine) -> None:
    game = new(engine)
    game.click(chess.E2)
    game.click(chess.E4)
    game.new_game(chess.BLACK)
    assert game.human_color == chess.BLACK and game.board == chess.Board() and game.san == []
    assert game.engine_to_move


@pytest.mark.parametrize(
    ("fen", "expected"),
    [
        ("7k/5KQ1/8/8/8/8/8/8 b - - 0 1", "Checkmate: You win"),
        ("k7/8/8/8/8/8/8/K1q5 w - - 0 1", "Your move (check)"),
        ("7k/5K2/6Q1/8/8/8/8/8 b - - 0 1", "Draw (stalemate)"),
        ("8/8/8/8/8/8/8/K1k5 w - - 0 1", "Draw (insufficient material)"),
    ],
)
def test_game_over_statuses(engine: Engine, fen: str, expected: str) -> None:
    game = new(engine)
    game.board = chess.Board(fen)
    if "Checkmate" in expected:
        game.human_color = chess.WHITE
    assert game.status() == expected
    assert game.over == (not expected.startswith("Your move"))


def test_engine_wins_message(engine: Engine) -> None:
    game = new(engine)
    game.board = chess.Board("7k/5KQ1/8/8/8/8/8/8 b - - 0 1")
    game.human_color = chess.BLACK
    assert game.status() == "Checkmate: Engine wins"
    assert not game.click(chess.H8) and not game.engine_to_move


def test_stale_engine_move_is_ignored(engine: Engine) -> None:
    game = new(engine)
    game.thinking = True
    game.apply_engine_move(chess.Move.from_uci("e2e4"), engine.search(chess.Board(), depth=1))
    assert game.board.move_stack == [chess.Move.from_uci("e2e4")]  # legal, so it was played
    game.thinking = True
    game.apply_engine_move(chess.Move.from_uci("a1a8"), engine.search(chess.Board(), depth=1))
    assert len(game.board.move_stack) == 1  # illegal for the position now: ignored


def test_pv_text_is_san_from_before_the_engine_move(engine: Engine) -> None:
    game = new(engine)
    game.click(chess.E2)
    game.click(chess.E4)
    engine_reply(game)
    pv = game.pv_text()
    assert pv.split()[0] == game.san[-1]


def test_move_pairs(engine: Engine) -> None:
    game = new(engine)
    game.san = ["e4", "e5", "Nf3"]
    assert game.move_pairs() == [(1, "e4", "e5"), (2, "Nf3", "")]


def test_a_short_game_against_the_engine_stays_legal(engine: Engine) -> None:
    game = new(engine)
    for _ in range(4):
        human = next(iter(game.board.legal_moves))
        game.click(human.from_square)
        assert game.click(human.to_square)
        if game.over:
            break
        engine_reply(game)
    assert game.board.is_valid() and len(game.san) >= 7
