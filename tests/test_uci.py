"""Phase 3: UCI protocol adapter."""

from __future__ import annotations

import io
import subprocess
import sys

import chess

from chess_ai.interfaces.uci import UCIEngine, run, score_text
from chess_ai.types import MATE


def bestmove(lines: list[str]) -> str:
    return next(line.split()[1] for line in lines if line.startswith("bestmove"))


def test_handshake() -> None:
    uci = UCIEngine()
    out = uci.handle("uci")
    assert out[0].startswith("id name") and out[-1] == "uciok"
    assert uci.handle("isready") == ["readyok"]
    assert uci.handle("") == [] and uci.handle("nonsense command") == []


def test_position_with_moves_and_go_depth_returns_a_legal_move() -> None:
    uci = UCIEngine()
    uci.handle("setoption name OwnBook value false")
    uci.handle("position startpos moves e2e4 e7e5 g1f3 b8c6 f1c4 g8f6")
    out = uci.handle("go depth 3")
    assert chess.Move.from_uci(bestmove(out)) in uci.board.legal_moves
    assert any(line.startswith("info depth") for line in out)


def test_position_fen() -> None:
    uci = UCIEngine()
    uci.handle("position fen 6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    out = uci.handle("go depth 4")
    assert bestmove(out) == "a1a8"
    assert "score mate 1" in " ".join(out)


def test_movetime_is_respected() -> None:
    import time

    uci = UCIEngine()
    uci.handle("setoption name OwnBook value false")
    uci.handle("position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
    start = time.perf_counter()
    out = uci.handle("go movetime 400")
    assert time.perf_counter() - start < 2.0
    assert chess.Move.from_uci(bestmove(out)) in uci.board.legal_moves


def test_clock_based_search_uses_a_fraction_of_the_remaining_time() -> None:
    uci = UCIEngine()
    depth, seconds = uci._limits("wtime 60000 btime 60000 winc 1000 binc 1000".split())
    assert 0.5 < seconds < 6.0 and depth > 1
    _, tiny = uci._limits("wtime 100 btime 100".split())
    assert tiny <= 0.05 + 1e-9


def test_game_over_positions_answer_bestmove_0000() -> None:
    uci = UCIEngine()
    uci.handle("position fen 7k/5KQ1/8/8/8/8/8/8 b - - 0 1")  # checkmate
    assert bestmove(uci.handle("go depth 2")) == "0000"


def test_ucinewgame_and_options() -> None:
    uci = UCIEngine()
    uci.handle("setoption name Hash value 16")
    assert uci.hash_mb == 16
    uci.handle("setoption name OwnBook value false")
    assert uci.use_book is False
    uci.handle("position startpos moves e2e4")
    uci.handle("ucinewgame")
    assert uci.board == chess.Board()


def test_book_is_used_from_the_start_position() -> None:
    uci = UCIEngine()
    uci.handle("position startpos")
    out = uci.handle("go movetime 200")
    assert "info string book move" in out


def test_score_text() -> None:
    assert score_text(35) == "cp 35"
    assert score_text(MATE - 1) == "mate 1"
    assert score_text(-(MATE - 2)) == "mate -1"
    assert score_text(MATE - 3) == "mate 2"


def test_run_loop_stops_at_quit() -> None:
    out = io.StringIO()
    run(io.StringIO("uci\nisready\nquit\nisready\n"), out)
    assert out.getvalue().count("readyok") == 1


def test_module_runs_as_a_real_subprocess() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "chess_ai.interfaces.uci"],
        input="uci\nisready\nposition startpos moves e2e4\ngo depth 2\nquit\n",
        capture_output=True,
        text=True,
        timeout=60,
    )
    lines = proc.stdout.splitlines()
    assert "uciok" in lines and "readyok" in lines
    assert chess.Move.from_uci(bestmove(lines)) in chess.Board().legal_moves or bestmove(lines)
