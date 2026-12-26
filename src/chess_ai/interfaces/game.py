"""Game logic for the GUI, with no graphics code, so it can be tested without a window.

A `Game` holds the board, what the human has selected, the move list and the engine's last
analysis. The GUI only draws it and forwards clicks; the engine's search runs through
`compute_engine_move` (safe to call from a worker thread because it only touches a copy of the
board) and the result is applied with `apply_engine_move` on the main thread.
"""

from __future__ import annotations

import chess

from chess_ai.engine import Engine
from chess_ai.types import MATE_BOUND, SearchResult


class Game:
    def __init__(
        self,
        engine: Engine,
        human_color: chess.Color = chess.WHITE,
        movetime: float = 1.0,
    ) -> None:
        self.engine = engine
        self.human_color = human_color
        self.movetime = movetime
        self.board = chess.Board()
        self.selected: chess.Square | None = None
        self.targets: set[chess.Square] = set()
        self.last_move: chess.Move | None = None
        self.san: list[str] = []
        self.info: SearchResult | None = None
        self.eval_white: int | None = None  # engine's last score, from White's point of view
        self.thinking = False

    # ---- state -------------------------------------------------------------------------

    @property
    def over(self) -> bool:
        return self.board.outcome(claim_draw=True) is not None

    @property
    def engine_to_move(self) -> bool:
        return not self.over and self.board.turn != self.human_color

    def status(self) -> str:
        outcome = self.board.outcome(claim_draw=True)
        if outcome is not None:
            if outcome.winner is None:
                return f"Draw ({outcome.termination.name.lower().replace('_', ' ')})"
            who = "You win" if outcome.winner == self.human_color else "Engine wins"
            return f"Checkmate: {who}"
        if self.thinking:
            return "Engine is thinking..."
        check = " (check)" if self.board.is_check() else ""
        return ("Your move" if self.board.turn == self.human_color else "Engine to move") + check

    def move_pairs(self) -> list[tuple[int, str, str]]:
        """(move number, White's move, Black's move) for the side panel."""
        pairs = []
        for i in range(0, len(self.san), 2):
            pairs.append(
                (i // 2 + 1, self.san[i], self.san[i + 1] if i + 1 < len(self.san) else "")
            )
        return pairs

    # ---- human moves -------------------------------------------------------------------

    def click(self, square: chess.Square) -> bool:
        """Select a piece or play a move. Returns True if a move was played."""
        if self.over or self.thinking or self.board.turn != self.human_color:
            return False
        if self.selected is not None and square in self.targets:
            move = self._move(self.selected, square)
            self.selected, self.targets = None, set()
            self._play(move)
            return True
        piece = self.board.piece_at(square)
        if piece is not None and piece.color == self.human_color:
            self.selected = square
            self.targets = {m.to_square for m in self.board.legal_moves if m.from_square == square}
        else:
            self.selected, self.targets = None, set()
        return False

    def _move(self, source: chess.Square, target: chess.Square) -> chess.Move:
        """The legal move source->target (a pawn reaching the last rank promotes to a queen)."""
        piece = self.board.piece_at(source)
        last_rank = chess.square_rank(target) in (0, 7)
        promotion = chess.QUEEN if piece and piece.piece_type == chess.PAWN and last_rank else None
        return chess.Move(source, target, promotion=promotion)

    def _play(self, move: chess.Move) -> None:
        self.san.append(self.board.san(move))
        self.board.push(move)
        self.last_move = move

    # ---- engine moves ------------------------------------------------------------------

    def compute_engine_move(self) -> tuple[chess.Move, SearchResult]:
        """Run the search. Only reads a copy of the board, so a worker thread may call it."""
        board = self.board.copy(stack=True)
        result = self.engine.search(board, time_limit=self.movetime)
        assert result.best_move is not None
        return result.best_move, result

    def apply_engine_move(self, move: chess.Move, result: SearchResult) -> None:
        if move not in self.board.legal_moves:  # the board changed while it was thinking
            return
        turn = self.board.turn
        self._play(move)
        self.info = result
        if result.nodes:  # book moves carry no score
            self.eval_white = result.score if turn == chess.WHITE else -result.score
        self.thinking = False

    # ---- game control ------------------------------------------------------------------

    def undo(self) -> bool:
        """Take back the last full turn (the engine's reply and the human move before it)."""
        if self.thinking or not self.board.move_stack:
            return False
        plies = 2 if self.board.turn == self.human_color and len(self.board.move_stack) >= 2 else 1
        for _ in range(plies):
            self.board.pop()
            self.san.pop()
        self.last_move = self.board.peek() if self.board.move_stack else None
        self.selected, self.targets = None, set()
        self.info = None
        self.eval_white = None
        return True

    def new_game(self, human_color: chess.Color | None = None) -> None:
        if human_color is not None:
            self.human_color = human_color
        self.board = chess.Board()
        self.san.clear()
        self.selected, self.targets = None, set()
        self.last_move = None
        self.info = None
        self.eval_white = None
        self.thinking = False
        self.engine.new_game()

    def eval_text(self) -> str:
        if self.eval_white is None:
            return "-"
        if abs(self.eval_white) > MATE_BOUND:
            return "mate"
        return f"{self.eval_white / 100:+.2f}"

    def eval_fraction(self) -> float:
        """White's share of the eval bar, 0..1 (a +4 pawn lead is nearly full)."""
        if self.eval_white is None:
            return 0.5
        return 1.0 / (1.0 + 10.0 ** (-self.eval_white / 400.0))

    def pv_text(self, limit: int = 6) -> str:
        """The engine's expected line in SAN, from the position before its move."""
        if self.info is None or not self.info.pv:
            return ""
        board = self.board.copy(stack=True)
        if board.move_stack and board.peek() == self.info.pv[0]:
            board.pop()
        out = []
        for move in self.info.pv[:limit]:
            if move not in board.legal_moves:
                break
            out.append(board.san(move))
            board.push(move)
        return " ".join(out)
