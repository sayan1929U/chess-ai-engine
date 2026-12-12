"""Zobrist benchmark: correctness against the python-chess oracle, collisions, and speed.

Gates (exit code 1 on failure):
  1. our full key == chess.polyglot.zobrist_hash on every position
  2. incremental update == full recompute on every move of every position
  3. no two distinct positions share a key
Speed is printed for information (it depends on your machine).

Usage:
    python experiments/benchmarks/run_zobrist.py
    python experiments/benchmarks/run_zobrist.py --games 100
"""

from __future__ import annotations

import argparse
import random
import sys
import time

import chess
import chess.polyglot

from chess_ai.search.zobrist import update_key, zobrist_key


def sample_positions(games: int, plies: int) -> list[chess.Board]:
    boards: list[chess.Board] = []
    for seed in range(games):
        rng = random.Random(seed)
        board = chess.Board()
        for _ in range(plies):
            moves = list(board.legal_moves)
            if not moves:
                break
            boards.append(board.copy())
            board.push(rng.choice(moves))
    return boards


def verdict(bad: int) -> str:
    return f"{'PASS' if not bad else 'FAIL'} ({bad} mismatches)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--plies", type=int, default=100)
    args = parser.parse_args()

    boards = sample_positions(args.games, args.plies)
    print(f"positions sampled: {len(boards):,}\n")

    oracle_bad = sum(zobrist_key(b) != chess.polyglot.zobrist_hash(b) for b in boards)
    print(f"1. full key == chess.polyglot.zobrist_hash  {verdict(oracle_bad)}")

    moves_checked = incremental_bad = 0
    for board in boards:
        key = zobrist_key(board)
        for move in board.legal_moves:
            after = board.copy()
            after.push(move)
            incremental_bad += update_key(key, board, move) != zobrist_key(after)
            moves_checked += 1
    print(f"2. incremental == full ({moves_checked:,} moves)  {verdict(incremental_bad)}")

    seen: dict[int, str] = {}
    collisions = 0
    for board in boards:
        fen = " ".join(board.epd().split()[:4])
        key = zobrist_key(board)
        if key in seen and seen[key] != fen:
            collisions += 1
        seen[key] = fen
    print(f"3. {len(seen):,} distinct positions, no collisions  {verdict(collisions)}")

    sample = boards[:2000]
    start = time.perf_counter()
    for b in sample:
        zobrist_key(b)
    full = time.perf_counter() - start
    start = time.perf_counter()
    for b in sample:
        chess.polyglot.zobrist_hash(b)
    oracle = time.perf_counter() - start
    firsts = [(b, next(iter(b.legal_moves)), zobrist_key(b)) for b in sample]
    start = time.perf_counter()
    for b, m, k in firsts:
        update_key(k, b, m)
    inc = time.perf_counter() - start
    n = len(sample)
    print(f"\nspeed over {n} positions (microseconds per call, machine-dependent):")
    print(f"  full key (ours)         {full / n * 1e6:8.1f}")
    print(f"  full key (python-chess) {oracle / n * 1e6:8.1f}")
    print(f"  incremental update      {inc / n * 1e6:8.1f}")

    ok = not (oracle_bad or incremental_bad or collisions)
    print("\nPASS" if ok else "\nFAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
