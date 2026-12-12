"""Measure depth reached in a time budget and nodes/sec per phase, and fill the README table.

For each configuration the engine searches the benchmark positions with a time limit
(default 5 s) using iterative deepening. Phase 1 = plain Alpha-Beta; Phase 2 = move ordering
+ killers/history. Depth and speed depend on your machine, so run this on the machine you
want the README to describe.

Usage:
    python experiments/benchmarks/run_summary.py                    # measure and print
    python experiments/benchmarks/run_summary.py --write-readme     # ... and rewrite README.md
    python experiments/benchmarks/run_summary.py --seconds 2        # quicker, rougher
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import chess

from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.search.iterative import iterative_deepening

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
DEFAULT_NAMES = ["start", "kiwipete", "position3_endgame", "position5"]


@dataclass
class Row:
    label: str
    depths: list[int]
    nodes: int
    seconds: float
    notes: str

    @property
    def depth_text(self) -> str:
        mean = sum(self.depths) / len(self.depths)
        return f"{mean:.1f} ({min(self.depths)}-{max(self.depths)})"

    @property
    def nps(self) -> int:
        return round(self.nodes / self.seconds)


def measure(label: str, notes: str, fens: list[str], seconds: float, smart: bool) -> Row:
    ev = MaterialEvaluator()
    depths: list[int] = []
    nodes = 0
    elapsed = 0.0
    for fen in fens:
        r = iterative_deepening(
            chess.Board(fen),
            40,
            ev,
            order=smart,
            time_limit=seconds,
            use_heuristics=smart,
        )
        depths.append(r.depth)
        nodes += r.nodes
        elapsed += r.time
    return Row(label, depths, nodes, elapsed, notes)


STATIC = """## Results

Node counts below are deterministic (the same on every machine). Speed depends on the machine.

### Phase 1: Minimax vs Alpha-Beta (material evaluation, depth 3)

| Position | Minimax nodes | Alpha-Beta nodes | Reduction |
|----------|---------------|------------------|-----------|
| start | 9,323 | 581 | 16x |
| kiwipete | 99,950 | 11,503 | 8.7x |
| position5 | 63,910 | 10,298 | 6.2x |

Start position at depth 4: 206,604 vs 1,516 nodes (136x). The depth-3 engine beats a random
player 10 games out of 10 (W/D/L 10/0/0) and solves 10/10 tactics puzzles.

### Phase 2, Step 1: move ordering (Alpha-Beta, same scores)

| Depth | Nodes without | Nodes with | Reduction | First-move cutoffs |
|-------|---------------|-----------|-----------|--------------------|
| 3 | 22,709 | 5,055 | 4.5x | 90% |
| 4 | 289,188 | 12,082 | 23.9x | 99% |

### Phase 2, Step 2: iterative deepening (depth 4, total nodes over all iterations)

| Position | Plain | Ordered | Iterative + ordering |
|----------|-------|---------|----------------------|
| start | 1,516 | 1,495 | 2,157 |
| kiwipete | 150,230 | 6,123 | 8,563 |
| position3_endgame | 2,019 | 1,096 | 1,472 |
| position5 | 135,423 | 3,368 | 5,416 |

Same score as fixed depth everywhere. It costs about 1.4x the ordered fixed-depth search and
gives a best move at every depth, so a time limit never leaves the engine empty-handed.

### Phase 2, Step 3: killer moves and history (iterative deepening, depth 5)

| Position | Without | With | Reduction |
|----------|---------|------|-----------|
| start | 23,181 | 17,806 | 1.30x |
| kiwipete | 83,881 | 83,781 | 1.00x |
| position3_endgame | 5,366 | 6,713 | 0.80x |
| position5 | 60,939 | 30,530 | 2.00x |
| **Total** | **173,367** | **138,830** | **1.25x** |

The gain is statistical, not guaranteed per position, and it grows with depth: at depth 6
(start, kiwipete, position5) the total drops from 655,613 to 400,245 nodes (1.64x).

### Phase 2, Step 4: Zobrist hashing (checked against chess.polyglot.zobrist_hash)

| Check | Result |
|-------|--------|
| Full key equals python-chess key, 4,993 positions | 0 mismatches |
| Incremental update equals full recompute, 154,556 moves | 0 mismatches |
| 4,908 distinct positions | 0 collisions |

Speed (microseconds per call): full key 19.6, python-chess full key 12.1, incremental
update 2.2 (about 9x faster than recomputing).

### Speed and depth per phase (measured by experiments/benchmarks/run_summary.py)

"""

TAIL_ROWS = ["Phase 3", "Phase 4", "Phase 5", "Phase 6"]


def table(rows: list[Row], seconds: float) -> str:
    head = (
        f"Mean depth reached in {seconds:g} s per move over the benchmark positions "
        "(range in brackets), and nodes per second.\n\n"
        f"| Version | Depth @ {seconds:g}s | Nodes/sec | Elo (+/- error) | Notes |\n"
        "|---------|-----------|-----------|---------------|-------|\n"
    )
    body = "".join(
        f"| {r.label} | {r.depth_text} | {r.nps:,} | not measured yet (Phase 8) | {r.notes} |\n"
        for r in rows
    )
    body += "".join(f"| {name} | | | | |\n" for name in TAIL_ROWS)
    return head + body + "\n"


STATUS = (
    "**Status: Phase 1 complete, Phase 2 in progress** (move ordering, iterative deepening, "
    "killers/history and Zobrist hashing done; transposition table next)."
)


def write_readme(path: Path, rows: list[Row], seconds: float) -> None:
    text = path.read_text(encoding="utf-8-sig")
    start = text.find("## Results")
    end = text.find("## Tech Stack")
    if start == -1 or end == -1 or end < start:
        sys.exit("README.md has no '## Results' ... '## Tech Stack' region; nothing written")
    text = text[:start] + STATIC + table(rows, seconds) + text[end:]
    text, count = re.subn(r"\*\*(?:Current phase|Status):[^\n]*", STATUS, text, count=1)
    path.write_text(text, encoding="utf-8", newline="\n")
    note = "status line updated" if count else "status line not found, left alone"
    print(f"README written: {path} ({note})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--names", nargs="*", default=DEFAULT_NAMES)
    parser.add_argument("--write-readme", action="store_true")
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    args = parser.parse_args()

    data = json.loads((HERE / "positions.json").read_text(encoding="utf-8-sig"))["positions"]
    fens = [p["fen"] for p in data if p["name"] in args.names]
    if not fens:
        sys.exit("no positions selected")

    total = 2 * len(fens) * args.seconds
    print(
        f"Measuring {len(fens)} positions x 2 configurations x {args.seconds:g} s = ~{total:.0f} s"
    )
    rows = [
        measure("Phase 1", "Alpha-Beta, material eval", fens, args.seconds, smart=False),
        measure(
            "Phase 2 (steps 1-4)",
            "ordering, iterative deepening, killers/history",
            fens,
            args.seconds,
            smart=True,
        ),
    ]
    print()
    print(table(rows, args.seconds))
    if args.write_readme:
        write_readme(args.readme, rows, args.seconds)


if __name__ == "__main__":
    main()
