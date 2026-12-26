"""Graphical board: play against the engine, with an evaluation bar and the engine's analysis.

    python -m chess_ai.interfaces.gui                       # you play White, 1 s per move
    python -m chess_ai.interfaces.gui --color black --movetime 3
    python -m chess_ai.interfaces.gui --evaluator neural    # the (weaker) neural evaluator

Click a piece, then a highlighted square. Keys: N new game, U take back, F flip board,
C change colour (starts a new game), Esc quit. Needs pygame (pip install pygame).

The drawing is in `draw`, which works on any pygame surface, so a test can render a frame
without opening a window. All game rules live in game.py.
"""

from __future__ import annotations

import argparse
import dataclasses
import random
import threading

import chess

from chess_ai.engine import Engine
from chess_ai.interfaces.game import Game
from chess_ai.interfaces.uci import default_config

SQUARE = 80
BOARD_PX = 8 * SQUARE
BAR_W = 26
PANEL_W = 300
WIDTH = BOARD_PX + BAR_W + PANEL_W
HEIGHT = BOARD_PX

LIGHT = (240, 217, 181)
DARK = (181, 136, 99)
SELECT = (246, 246, 105)
LAST = (205, 210, 106)
CHECK = (232, 90, 80)
DOT = (80, 80, 80)
BG = (38, 36, 33)
TEXT = (230, 230, 230)
MUTED = (150, 150, 150)
GLYPHS = {
    chess.PAWN: "\u265f",
    chess.KNIGHT: "\u265e",
    chess.BISHOP: "\u265d",
    chess.ROOK: "\u265c",
    chess.QUEEN: "\u265b",
    chess.KING: "\u265a",
}
FONT_CANDIDATES = ["segoeuisymbol", "dejavusans", "freeserif", "arialunicodems", "notosanssymbols2"]


@dataclasses.dataclass
class Fonts:
    piece: object  # pygame.font.Font or None when no installed font has chess glyphs
    big: object
    small: object


def load_fonts(pygame) -> Fonts:  # type: ignore[no-untyped-def]
    piece = None
    for name in FONT_CANDIDATES:
        path = pygame.font.match_font(name)
        if path:
            font = pygame.font.Font(path, int(SQUARE * 0.78))
            if font.metrics("\u265a")[0] is not None:
                piece = font
                break
    return Fonts(
        piece, pygame.font.SysFont("arial", 22, bold=True), pygame.font.SysFont("arial", 16)
    )


def square_to_xy(square: int, flipped: bool) -> tuple[int, int]:
    file, rank = chess.square_file(square), chess.square_rank(square)
    if flipped:
        return (7 - file) * SQUARE, rank * SQUARE
    return file * SQUARE, (7 - rank) * SQUARE


def xy_to_square(x: int, y: int, flipped: bool) -> int | None:
    if not (0 <= x < BOARD_PX and 0 <= y < BOARD_PX):
        return None
    file, row = x // SQUARE, y // SQUARE
    if flipped:
        return chess.square(7 - file, row)
    return chess.square(file, 7 - row)


def draw_piece(pygame, screen, fonts: Fonts, piece: chess.Piece, x: int, y: int) -> None:  # type: ignore[no-untyped-def]
    white = piece.color == chess.WHITE
    if fonts.piece is not None:
        glyph = GLYPHS[piece.piece_type]
        fill, outline = (
            ((250, 250, 250), (20, 20, 20)) if white else ((30, 30, 30), (200, 200, 200))
        )
        centre = (x + SQUARE // 2, y + SQUARE // 2)
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            img = fonts.piece.render(glyph, True, outline)  # type: ignore[attr-defined]
            screen.blit(img, img.get_rect(center=(centre[0] + dx, centre[1] + dy)))
        img = fonts.piece.render(glyph, True, fill)  # type: ignore[attr-defined]
        screen.blit(img, img.get_rect(center=centre))
        return
    # fallback when no font has chess symbols: a disc with the piece letter
    colour, ink = ((245, 245, 245), (20, 20, 20)) if white else ((40, 40, 40), (240, 240, 240))
    centre = (x + SQUARE // 2, y + SQUARE // 2)
    pygame.draw.circle(screen, colour, centre, SQUARE // 2 - 12)
    pygame.draw.circle(screen, ink, centre, SQUARE // 2 - 12, 2)
    img = fonts.big.render(piece.symbol().upper(), True, ink)  # type: ignore[attr-defined]
    screen.blit(img, img.get_rect(center=centre))


def draw(pygame, screen, fonts: Fonts, game: Game, flipped: bool) -> None:  # type: ignore[no-untyped-def]
    """Draw one frame: board, eval bar and side panel."""
    screen.fill(BG)
    board = game.board
    check_square = board.king(board.turn) if board.is_check() else None
    for square in chess.SQUARES:
        x, y = square_to_xy(square, flipped)
        colour = LIGHT if (chess.square_file(square) + chess.square_rank(square)) % 2 else DARK
        if game.last_move and square in (game.last_move.from_square, game.last_move.to_square):
            colour = LAST
        if square == game.selected:
            colour = SELECT
        if square == check_square:
            colour = CHECK
        pygame.draw.rect(screen, colour, (x, y, SQUARE, SQUARE))
    for square in chess.SQUARES:
        x, y = square_to_xy(square, flipped)
        piece = board.piece_at(square)
        if piece:
            draw_piece(pygame, screen, fonts, piece, x, y)
        if square in game.targets:
            centre = (x + SQUARE // 2, y + SQUARE // 2)
            radius = SQUARE // 6 if not piece else SQUARE // 2 - 6
            pygame.draw.circle(screen, DOT, centre, radius, 0 if not piece else 4)
    for i in range(8):  # coordinates
        file_char = chess.FILE_NAMES[7 - i if flipped else i]
        rank_char = str(i + 1 if flipped else 8 - i)
        bottom = fonts.small.render(file_char, True, (90, 70, 50))  # type: ignore[attr-defined]
        screen.blit(bottom, (i * SQUARE + SQUARE - 12, BOARD_PX - 18))
        left = fonts.small.render(rank_char, True, (90, 70, 50))  # type: ignore[attr-defined]
        screen.blit(left, (3, i * SQUARE + 2))

    # evaluation bar (White at the bottom unless the board is flipped)
    bar_x = BOARD_PX
    white_px = int(HEIGHT * game.eval_fraction())
    white_rect = (bar_x + 3, HEIGHT - white_px if not flipped else 0, BAR_W - 6, white_px)
    pygame.draw.rect(screen, (60, 60, 60), (bar_x + 3, 0, BAR_W - 6, HEIGHT))
    pygame.draw.rect(screen, (235, 235, 235), white_rect)

    # side panel
    px = BOARD_PX + BAR_W + 14
    lines = [
        (fonts.big, TEXT, game.status()),
        (fonts.small, MUTED, f"You play {'White' if game.human_color == chess.WHITE else 'Black'}"),
        (fonts.small, MUTED, ""),
        (fonts.small, TEXT, f"Evaluation (White): {game.eval_text()}"),
    ]
    if game.info and game.info.nodes:
        info = game.info
        lines += [
            (fonts.small, TEXT, f"Depth {info.depth}   {info.nodes:,} nodes   {info.nps:,.0f} n/s"),
            (fonts.small, TEXT, "Line: " + game.pv_text()),
        ]
    elif game.info:
        lines.append((fonts.small, TEXT, "Engine played a book move"))
    y = 16
    for font, colour, text in lines:
        screen.blit(font.render(text[:38], True, colour), (px, y))  # type: ignore[attr-defined]
        y += 30 if font is fonts.big else 22
    y += 10
    screen.blit(fonts.small.render("Moves", True, MUTED), (px, y))  # type: ignore[attr-defined]
    y += 22
    pairs = game.move_pairs()[-14:]
    for number, white_move, black_move in pairs:
        row = f"{number:>3}. {white_move:<8}{black_move}"
        screen.blit(fonts.small.render(row, True, TEXT), (px, y))  # type: ignore[attr-defined]
        y += 20
    hint = "N new  U undo  F flip  C side"
    screen.blit(fonts.small.render(hint, True, MUTED), (px - 4, HEIGHT - 26))  # type: ignore[attr-defined]


def run(game: Game, flipped: bool | None = None) -> None:
    import pygame

    pygame.init()
    pygame.display.set_caption("Chess AI Engine")
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    fonts = load_fonts(pygame)
    clock = pygame.time.Clock()
    flipped = game.human_color == chess.BLACK if flipped is None else flipped
    pending: list[tuple[chess.Move, object]] = []

    def think() -> None:
        pending.append(game.compute_engine_move())

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_f:
                    flipped = not flipped
                elif event.key == pygame.K_u and not game.thinking:
                    game.undo()
                elif event.key in (pygame.K_n, pygame.K_c) and not game.thinking:
                    other = not game.human_color if event.key == pygame.K_c else None
                    game.new_game(other)
                    flipped = game.human_color == chess.BLACK
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mouse_x, mouse_y = event.pos
                square = xy_to_square(mouse_x, mouse_y, flipped)
                if square is not None:
                    game.click(square)
        if pending:
            move, result = pending.pop()
            game.apply_engine_move(move, result)  # type: ignore[arg-type]
        elif game.engine_to_move and not game.thinking:
            game.thinking = True
            threading.Thread(target=think, daemon=True).start()
        draw(pygame, screen, fonts, game, flipped)
        pygame.display.flip()
        clock.tick(30)
    pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--color", choices=["white", "black", "random"], default="white")
    parser.add_argument("--movetime", type=float, default=1.0, help="seconds per engine move")
    parser.add_argument("--evaluator", choices=["tuned", "pst", "neural"], default="tuned")
    parser.add_argument("--no-book", action="store_true", help="do not use the opening book")
    args = parser.parse_args()
    color = random.choice([chess.WHITE, chess.BLACK])
    if args.color != "random":
        color = chess.WHITE if args.color == "white" else chess.BLACK
    config = dataclasses.replace(
        default_config(use_book=not args.no_book), evaluator=args.evaluator
    )
    run(Game(Engine(config), color, args.movetime))


if __name__ == "__main__":
    main()
