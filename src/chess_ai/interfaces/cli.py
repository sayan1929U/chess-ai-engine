"""Terminal play: human vs engine.

Phase 1. See docs/notes/phase1.md.

Run:  python -m chess_ai.interfaces.cli --depth 3 --color white
Type moves in SAN (Nf3, e4, O-O) or UCI (g1f3, e2e4). Type 'quit' to stop.
"""

from __future__ import annotations

import argparse
import random

import chess

from chess_ai.engine import Engine
from chess_ai.types import SearchConfig


def parse_move(board: chess.Board, text: str) -> chess.Move | None:
    """Accept SAN or UCI; return a legal move, or None if the text is not one."""
    text = text.strip()
    for parse in (board.parse_san, board.parse_uci):
        try:
            return parse(text)
        except ValueError:
            continue
    return None


def render(board: chess.Board) -> str:
    rows = str(board).splitlines()
    lines = [f"{8 - i}  {row}" for i, row in enumerate(rows)]
    lines.append("   a b c d e f g h")
    return "\n".join(lines)


def outcome_text(board: chess.Board) -> str:
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return "Game stopped."
    if outcome.winner is None:
        return f"Draw ({outcome.termination.name.lower().replace('_', ' ')})."
    winner = "White" if outcome.winner == chess.WHITE else "Black"
    return f"Checkmate. {winner} wins." if board.is_checkmate() else f"{winner} wins."


def main() -> None:
    parser = argparse.ArgumentParser(description="Play chess against the engine.")
    parser.add_argument("--depth", type=int, default=3, help="search depth in plies")
    parser.add_argument("--color", choices=["white", "black", "random"], default="white")
    args = parser.parse_args()

    human = {"white": chess.WHITE, "black": chess.BLACK}.get(
        args.color, random.choice([True, False])
    )
    engine = Engine(SearchConfig(max_depth=args.depth))
    board = chess.Board()

    while not board.is_game_over(claim_draw=True):
        print()
        print(render(board))
        if board.turn == human:
            text = input("\nYour move: ")
            if text.strip().lower() in {"quit", "exit", "q"}:
                break
            move = parse_move(board, text)
            if move is None:
                print("Not a legal move. Try again (e.g. e4, Nf3, e2e4).")
                continue
            board.push(move)
        else:
            result = engine.search(board)
            assert result.best_move is not None
            san = board.san(result.best_move)
            print(
                f"\nEngine plays {san}  (score {result.score:+d} cp, depth {result.depth}, "
                f"{result.nodes:,} nodes, {result.time:.2f}s, {result.nps:,.0f} nps)"
            )
            board.push(result.best_move)

    print()
    print(render(board))
    print(outcome_text(board))


if __name__ == "__main__":
    main()
