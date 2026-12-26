"""Phase 9: GUI drawing, rendered to an off-screen surface."""

from __future__ import annotations

import dataclasses
import os

import chess
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
pygame = pytest.importorskip("pygame")

from chess_ai.engine import Engine  # noqa: E402
from chess_ai.interfaces import gui  # noqa: E402
from chess_ai.interfaces.game import Game  # noqa: E402
from chess_ai.interfaces.uci import default_config  # noqa: E402


@pytest.fixture(scope="module")
def surface():  # type: ignore[no-untyped-def]
    pygame.init()
    screen = pygame.display.set_mode((gui.WIDTH, gui.HEIGHT))
    yield screen
    pygame.quit()


@pytest.fixture()
def game() -> Game:
    engine = Engine(dataclasses.replace(default_config(hash_mb=4, use_book=False), max_depth=2))
    return Game(engine, chess.WHITE, movetime=0.1)


@pytest.mark.parametrize("flipped", [False, True])
def test_square_and_pixel_conversion_are_inverse(flipped: bool) -> None:
    for square in chess.SQUARES:
        x, y = gui.square_to_xy(square, flipped)
        assert gui.xy_to_square(x + 5, y + 5, flipped) == square
        assert gui.xy_to_square(x + gui.SQUARE - 1, y + gui.SQUARE - 1, flipped) == square


def test_clicks_outside_the_board_are_ignored() -> None:
    assert gui.xy_to_square(gui.BOARD_PX + 10, 10, False) is None
    assert gui.xy_to_square(-1, 10, False) is None


def test_a1_is_bottom_left_and_dark_when_not_flipped() -> None:
    assert gui.square_to_xy(chess.A1, False) == (0, 7 * gui.SQUARE)
    assert gui.square_to_xy(chess.A1, True) == (7 * gui.SQUARE, 0)


def test_draws_a_frame_with_board_colours(surface, game: Game) -> None:  # type: ignore[no-untyped-def]
    fonts = gui.load_fonts(pygame)
    gui.draw(pygame, surface, fonts, game, False)
    assert surface.get_size() == (gui.WIDTH, gui.HEIGHT)
    corner = (4, 4 + 7 * gui.SQUARE)  # empty edge of a1 (dark square)
    assert tuple(surface.get_at(corner))[:3] == gui.DARK
    assert tuple(surface.get_at((gui.WIDTH - 2, 2)))[:3] == gui.BG


def test_selection_and_targets_are_highlighted(surface, game: Game) -> None:  # type: ignore[no-untyped-def]
    fonts = gui.load_fonts(pygame)
    game.click(chess.E2)
    gui.draw(pygame, surface, fonts, game, False)
    x, y = gui.square_to_xy(chess.E2, False)
    assert tuple(surface.get_at((x + 4, y + 4)))[:3] == gui.SELECT
    tx, ty = gui.square_to_xy(chess.E4, False)
    assert tuple(surface.get_at((tx + gui.SQUARE // 2, ty + gui.SQUARE // 2)))[:3] == gui.DOT


def test_check_is_highlighted(surface, game: Game) -> None:  # type: ignore[no-untyped-def]
    fonts = gui.load_fonts(pygame)
    game.board = chess.Board("3k4/8/8/8/8/8/4R3/4K3 w - - 0 1")
    game.board.push_uci("e2d2")
    gui.draw(pygame, surface, fonts, game, False)
    x, y = gui.square_to_xy(chess.D8, False)
    assert tuple(surface.get_at((x + 4, y + 4)))[:3] == gui.CHECK


def test_eval_bar_follows_the_evaluation(surface, game: Game) -> None:  # type: ignore[no-untyped-def]
    fonts = gui.load_fonts(pygame)
    bar_x = gui.BOARD_PX + gui.BAR_W // 2
    game.eval_white = 600
    gui.draw(pygame, surface, fonts, game, False)
    assert tuple(surface.get_at((bar_x, gui.HEIGHT - 5)))[:3] == (235, 235, 235)
    assert tuple(surface.get_at((bar_x, gui.HEIGHT - 100)))[:3] == (235, 235, 235)
    game.eval_white = -600
    gui.draw(pygame, surface, fonts, game, False)
    assert tuple(surface.get_at((bar_x, 5)))[:3] == (60, 60, 60)
    assert tuple(surface.get_at((bar_x, gui.HEIGHT - 100)))[:3] == (60, 60, 60)  # mostly Black


def test_fallback_pieces_draw_without_a_symbol_font(surface, game: Game) -> None:  # type: ignore[no-untyped-def]
    fonts = dataclasses.replace(gui.load_fonts(pygame), piece=None)
    gui.draw(pygame, surface, fonts, game, True)  # flipped, letters on discs: must not raise
    x, y = gui.square_to_xy(chess.E1, True)
    assert tuple(surface.get_at((x + gui.SQUARE // 2, y + 20)))[:3] != gui.LIGHT


def test_panel_text_after_a_move(surface, game: Game) -> None:  # type: ignore[no-untyped-def]
    fonts = gui.load_fonts(pygame)
    game.click(chess.E2)
    game.click(chess.E4)
    move, result = game.compute_engine_move()
    game.apply_engine_move(move, result)
    gui.draw(pygame, surface, fonts, game, False)  # exercises eval text, PV and move list
    assert game.san and game.pv_text()


def test_main_loop_handles_clicks_keys_and_quit(game: Game) -> None:
    """Drive the real loop: click e2 then e4, let the engine answer, flip, then quit."""
    import threading

    pygame.init()
    pygame.display.set_mode((gui.WIDTH, gui.HEIGHT))

    def click(square: int) -> None:
        x, y = gui.square_to_xy(square, False)
        pos = (x + 10, y + 10)
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=pos, button=1))

    click(chess.E2)
    click(chess.E4)
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_f))
    timer = threading.Timer(2.5, lambda: pygame.event.post(pygame.event.Event(pygame.QUIT)))
    timer.start()
    gui.run(game)
    timer.cancel()
    assert len(game.board.move_stack) >= 1 and game.board.move_stack[0].uci() == "e2e4"
    assert len(game.board.move_stack) == 2  # and the engine replied
