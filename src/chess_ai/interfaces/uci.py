"""UCI protocol adapter so the engine runs in Cute Chess, Arena and cutechess-cli.

Phase 3. See docs/notes/phase3.md.

UCI is a text protocol over stdin/stdout. The GUI sends lines such as
    uci / isready / ucinewgame / position startpos moves e2e4 e7e5 / go movetime 1000 / quit
and the engine answers with lines such as
    uciok / readyok / info depth 6 score cp 32 nodes 12345 ... / bestmove g1f3
Run it with:  python -m chess_ai.interfaces.uci
"""

from __future__ import annotations

import sys
from typing import TextIO

import chess

from chess_ai.engine import Engine
from chess_ai.types import MATE, MATE_BOUND, SearchConfig, SearchResult

NAME = "ChessAI Engine"
AUTHOR = "Sayan Dey"
MAX_DEPTH = 40
DEFAULT_TIME = 1.0  # seconds, when the GUI gives no time information
MOVES_TO_GO = 30  # assumed number of moves left, to split the clock


def default_config(hash_mb: int = 64, use_book: bool = True) -> SearchConfig:
    """The strongest configuration the project has: every search feature on."""
    return SearchConfig(
        max_depth=MAX_DEPTH,
        evaluator="tuned",
        use_ordering=True,
        use_heuristics=True,
        use_iterative_deepening=True,
        use_eval_cache=True,
        use_tt=True,
        tt_size_mb=hash_mb,
        use_quiescence=True,
        use_pvs=True,
        use_null_move=True,
        use_lmr=True,
        use_book=use_book,
    )


def score_text(score: int) -> str:
    if abs(score) > MATE_BOUND:
        plies = MATE - abs(score)
        moves = (plies + 1) // 2
        return f"mate {moves if score > 0 else -moves}"
    return f"cp {score}"


class UCIEngine:
    def __init__(self) -> None:
        self.hash_mb = 64
        self.use_book = True
        self.engine = Engine(default_config(self.hash_mb, self.use_book))
        self.board = chess.Board()
        self.quit = False

    def _rebuild(self) -> None:
        self.engine = Engine(default_config(self.hash_mb, self.use_book))

    # -- commands ---------------------------------------------------------------------------
    def handle(self, line: str) -> list[str]:
        """Process one command line and return the lines to print."""
        parts = line.split()
        if not parts:
            return []
        command, args = parts[0], parts[1:]
        if command == "uci":
            return [
                f"id name {NAME}",
                f"id author {AUTHOR}",
                "option name Hash type spin default 64 min 1 max 1024",
                "option name OwnBook type check default true",
                "uciok",
            ]
        if command == "isready":
            return ["readyok"]
        if command == "ucinewgame":
            self.engine.new_game()
            self.board = chess.Board()
            return []
        if command == "setoption":
            return self._setoption(args)
        if command == "position":
            self._position(args)
            return []
        if command == "go":
            return self._go(args)
        if command == "quit":
            self.quit = True
        return []  # unknown commands and "stop" (searches are synchronous) are ignored

    def _setoption(self, args: list[str]) -> list[str]:
        if "name" not in args or "value" not in args:
            return []
        name = " ".join(args[args.index("name") + 1 : args.index("value")]).lower()
        value = " ".join(args[args.index("value") + 1 :]).lower()
        if name == "hash" and value.isdigit():
            self.hash_mb = max(1, min(1024, int(value)))
            self._rebuild()
        elif name == "ownbook":
            self.use_book = value == "true"
            self._rebuild()
        return []

    def _position(self, args: list[str]) -> None:
        if not args:
            return
        if args[0] == "startpos":
            board = chess.Board()
            rest = args[1:]
        elif args[0] == "fen":
            end = args.index("moves") if "moves" in args else len(args)
            board = chess.Board(" ".join(args[1:end]))
            rest = args[end:]
        else:
            return
        if rest and rest[0] == "moves":
            for uci in rest[1:]:
                board.push(chess.Move.from_uci(uci))
        self.board = board

    def _go(self, args: list[str]) -> list[str]:
        depth, seconds = self._limits(args)
        result = self.engine.search(self.board, depth=depth, time_limit=seconds)
        return self._report(result)

    def _limits(self, args: list[str]) -> tuple[int, float]:
        values: dict[str, int] = {}
        for i, token in enumerate(args[:-1]):
            if token in {"depth", "movetime", "wtime", "btime", "winc", "binc", "movestogo"}:
                if args[i + 1].lstrip("-").isdigit():
                    values[token] = int(args[i + 1])
        depth = values.get("depth", MAX_DEPTH)
        if "movetime" in values:
            seconds = values["movetime"] / 1000 * 0.9
        else:
            mine, inc = ("wtime", "winc") if self.board.turn == chess.WHITE else ("btime", "binc")
            if mine in values:
                left = max(values[mine], 0) / 1000
                share = left / values.get("movestogo", MOVES_TO_GO) + values.get(inc, 0) / 2000
                seconds = max(0.05, min(share, left * 0.5))
            elif "depth" in values:
                seconds = 3600.0  # a fixed-depth search is not limited by time
            else:
                seconds = DEFAULT_TIME
        return depth, seconds

    def _report(self, result: SearchResult) -> list[str]:
        if result.best_move is None:
            return ["bestmove 0000"]
        out = []
        if result.nodes:
            ms = int(result.time * 1000)
            nps = int(result.nps)
            out.append(
                f"info depth {result.depth} score {score_text(result.score)} nodes {result.nodes} "
                f"nps {nps} time {ms} pv {result.best_move.uci()}"
            )
        else:
            out.append("info string book move")
        out.append(f"bestmove {result.best_move.uci()}")
        return out


def run(stdin: TextIO, stdout: TextIO) -> None:
    uci = UCIEngine()
    for line in stdin:
        for reply in uci.handle(line.strip()):
            stdout.write(reply + "\n")
        stdout.flush()
        if uci.quit:
            break


def main() -> None:
    run(sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
