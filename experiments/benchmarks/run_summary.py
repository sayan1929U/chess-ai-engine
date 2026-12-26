"""Measure depth reached in a time budget and nodes/sec per phase, and fill the README table.

For each configuration the engine searches the benchmark positions with a time limit
(default 5 s) using iterative deepening. Phase 1 = plain Alpha-Beta; Phase 2 = every Phase 2
feature (ordering, killers/history, TT, quiescence, PST); Phase 3 = Phase 2 + PVS, null-move,
LMR. Depth and speed depend on your machine, so run this on the machine you want the README
to describe.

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

from chess_ai.evaluation.base import Evaluator
from chess_ai.evaluation.cache import CachedEvaluator
from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.evaluation.pst import PSTEvaluator
from chess_ai.evaluation.tapered import TunedEvaluator
from chess_ai.search.advanced import advanced_search
from chess_ai.search.iterative import iterative_deepening
from chess_ai.search.table import TranspositionTable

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


def measure(
    label: str,
    notes: str,
    fens: list[str],
    seconds: float,
    full: bool,
    pruning: bool = False,
    evaluator_name: str = "pst",
    cache: bool = False,
) -> Row:
    """full=False: plain Alpha-Beta + material. full=True: every Phase 2 feature + PST.
    pruning=True adds the Phase 3 features (PVS, null-move, LMR)."""
    evaluator: Evaluator = MaterialEvaluator()
    if full:
        if evaluator_name == "neural":
            from chess_ai.evaluation.neural import NeuralEvaluator

            evaluator = NeuralEvaluator()
        else:
            evaluator = TunedEvaluator() if evaluator_name == "tuned" else PSTEvaluator()
    if cache:
        evaluator = CachedEvaluator(evaluator)
    depths: list[int] = []
    nodes = 0
    elapsed = 0.0
    for fen in fens:
        if full:
            r = advanced_search(
                chess.Board(fen),
                40,
                evaluator,
                use_heuristics=True,
                tt=TranspositionTable(64),
                quiescence=True,
                pvs=pruning,
                null_move=pruning,
                lmr=pruning,
                time_limit=seconds,
            )
        else:
            r = iterative_deepening(
                chess.Board(fen), 40, evaluator, order=False, time_limit=seconds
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

### Phase 2, Step 5: transposition table (iterative deepening, depth 5, same score everywhere)

| Position | Neither | TT only | Killers/history only | Both |
|----------|---------|---------|----------------------|------|
| start | 23,181 | 17,172 | 17,806 | 16,046 |
| kiwipete | 83,881 | 64,869 | 83,781 | 64,769 |
| position3_endgame | 5,366 | 5,079 | 6,713 | 5,188 |
| position5 | 60,939 | 37,882 | 30,530 | 37,858 |
| **Total** | **173,367** | **125,002** | **138,830** | **123,861** |

The table alone saves 1.39x. It overlaps with killers/history (both improve move ordering), so
the two together are not much better than either alone. The gain grows with depth and in endgames
where many move orders reach the same position: position3_endgame at depth 7 drops from 70,638 to
37,783 nodes (1.87x).

### Phase 2, Step 6: quiescence search

Fixes the horizon effect: at depth 1 a plain search plays Qxd5 (winning a pawn, losing the
queen to the recapture); with quiescence it avoids it. All tactics puzzles are still solved.
It buys correctness at the leaves and costs nodes (depth 3): start 1.0x, kiwipete 5.2x,
position3_endgame 1.5x, position5 1.2x.

### Phase 2, Step 7: piece-square tables

Same search for both sides, only the evaluation differs: PST vs material-only over 8 seeded
games (colours alternating, depth 2) finished +5 =2 -1, a 75% score. Small sample, but the
direction is the point: knowing where pieces stand beats counting them.

### Phase 3: PVS, null-move pruning, late move reductions

Added to the Phase 2 search (PST, ordering, killers/history, TT, quiescence), depth 5, nodes:

| Position | Phase 2 | +PVS | +null | +LMR | All three | Reduction |
|----------|---------|------|-------|------|-----------|-----------|
| start | 11,727 | 10,878 | 9,266 | 5,017 | 3,762 | 3.12x |
| kiwipete | 151,718 | 128,858 | 142,533 | 97,722 | 85,709 | 1.77x |
| position3_endgame | 6,565 | 5,847 | 4,077 | 3,775 | 2,456 | 2.67x |
| position5 | 32,498 | 31,608 | 24,318 | 17,263 | 15,316 | 2.12x |
| **total** | 202,508 | 177,191 | 180,194 | 123,777 | 107,243 | **1.89x** |

PVS returns exactly the same score as plain Alpha-Beta; null-move and LMR are approximations,
so the best move was compared instead (it matched in 4 of 4 positions, and all 9 tactics puzzles
are solved). The gain grows with depth (about 2.6x at depth 6). LMR can miss a mate at a fixed
depth, so mate puzzles need one extra ply, which iterative deepening supplies. The engine also
has an opening book (22 lines, 144 positions, plus a Polyglot .bin reader) and speaks UCI, so
it can be loaded into a chess GUI.

### Phase 4: tapered evaluation and Texel tuning

The evaluator blends a middlegame and an endgame score by game phase, and adds 21 features
(material, bishop pair, pawn structure, rook files, king safety, mobility, tempo). Because the
score is a weighted sum of features, the weights were fitted to game results (Texel tuning):
16,210 quiet positions from 702 self-play games, labelled with the game result, validated on
games the tuner never saw. How well each evaluator predicts the result (mean squared error of
the win probability, lower is better; "always 0.5" scores 0.21718):

| Evaluator | Validation loss |
|-----------|-----------------|
| material | 0.09480 |
| piece-square tables (Phase 2) | 0.09275 |
| tapered, hand-set weights | 0.09138 |
| tapered, Texel-tuned | 0.09085 |

Each step helps, but the last one only a little: the data are depth-2 self-play games, so the
labels are noisy. A plain fit with no regularisation gave odd weights (a negative passed-pawn
bonus) and a worse validation score; a ridge penalty towards the starting weights fixed that.
Playing strength, tuned evaluator against the Phase 3 (PST) evaluator with the same search:
at equal depth 3 over 24 games it scored 62% (+12 =6 -6, Elo +89 +/- 144) and the hand-set
version 69% (+13 =7 -4), so the evaluation itself is better. At equal time per move it is not
clearly better: the evaluator is slower (about 7,700 vs 13,000 nodes/sec), so it searches
shallower, and short timed matches came out both above and below 50%. Speed is the job of
Phase 5.

### Phase 5: profiling and speed-ups

Profiling the Phase 4 engine (cProfile, kiwipete, depth 5) showed that about 60% of the time went
into the evaluator: building `piece_map()` and looping over squares asking python-chess who
attacks what. Two changes, neither of which changes a single score:

1. Bitboard versions of the feature extraction and the piece-square sums (`features.extract`,
   `tapered.terms`). The slow versions are kept as `extract_reference` / `terms_reference`, and
   the tests check that both give identical numbers on hundreds of random positions.
2. An evaluation cache keyed by piece layout and side to move (`use_eval_cache`). It hits on
   19-38% of evaluations because iterative deepening revisits the same leaves.

Same search to depth 5 on four positions (identical best move, score and node counts):

| Version | Time per evaluation | Total search time |
|---------|--------------------|-------------------|
| reference (Phase 4) | 118 us | 14.40 s |
| bitboard features | 55 us | 9.36 s |
| plus cache | | 8.57 s (1.68x faster) |

Timed matches at 0.1 s per move cannot show a speed-up of this size with only 20 games (the error
bar is about +/-150 Elo): Phase 5 scored 55% against Phase 3 and 42% against Phase 4. The Elo
effect will be measured properly with many more games in Phase 8. Python is the limit here; a
bigger step would need a native core, which this project leaves as future work.

### Phase 6: neural value network

A small network (768 inputs: which piece of mine/theirs stands on which square, seen from the
side to move; 64 and 32 hidden units; one output) plus an exact material term. It is trained
with hand-written backprop in numpy (checked against numerical gradients in the tests), on the
Texel positions with game results mixed with the classical evaluator's opinion, plus 150,000
unlabelled random-playout positions that only carry the classical opinion. Only numpy is needed
to play. (PyTorch was not available in the build environment, so the same architecture is
implemented directly in numpy; exporting it to PyTorch is straightforward.)

| Evaluator | Validation loss | Time per evaluation |
|-----------|-----------------|---------------------|
| piece-square tables | 0.09275 | 11 us |
| tapered, tuned | 0.09085 | 34 us |
| neural network | 0.09175 | 22 us |

As a predictor of game results the network is about as good as the hand-tuned evaluator and
slightly better than piece-square tables. It is not better, because it was trained to imitate
the tuned evaluator on a small data set; networks like NNUE are trained on hundreds of millions
of positions. In play it is clearly worse: at equal depth 3 over 16 games against the Phase 3
(PST) engine it scored 22% (+2 =3 -11). Its scores differ from the tuned evaluator by about 50
centipawns on a typical position, and a search happily exploits that noise. So the classical
tuned evaluator stays the default; the neural one is available as `evaluator="neural"`.
The honest result of this phase is the pipeline (encoding, training, evaluation, integration)
and the measurement, not a stronger engine.

### Play it, plug it into a GUI, watch it play itself

```
pip install pygame
python -m chess_ai.interfaces.gui                    # play against the engine (you are White)
python -m chess_ai.interfaces.gui --color black --movetime 3
python -m chess_ai.interfaces.uci                    # UCI engine for Arena / Cute Chess
python experiments/selfplay.py --games 6             # engine plays itself, games saved as PGN
```

The GUI shows an evaluation bar, the engine's depth, node count and expected line, and the move
list. Click a piece, then a highlighted square. Keys: N new game, U take back, F flip, C change
colour.

### What worked, what did not, what is next

Phase 2 (ordering, iterative deepening, transposition table, quiescence, piece-square tables)
is where the strength is: it beat the Phase 1 engine 57 games to 0. Phases 3 to 5 cut nodes and
raise search depth, but at 60 games per pair the Elo ladder cannot tell them apart; the neural
evaluator of Phase 6 is measurably weaker (-176 Elo, +/- 83). Strength was measured only against
earlier versions of this engine. The full write-up, including limitations and future work (a
compiled core, an MCTS self-play loop, more training data, tablebases), is in
[docs/report/REPORT.md](docs/report/REPORT.md). Charts:
`python experiments/benchmarks/plot_results.py` writes `docs/images/elo_ladder.png` and
`docs/images/eval_quality.png`.

![Evaluator quality](docs/images/eval_quality.png)
![Elo ladder](docs/images/elo_ladder.png)

### Speed and depth per phase (measured by experiments/benchmarks/run_summary.py)

"""

TAIL_ROWS: list[str] = []


LADDER = ROOT / "experiments" / "results" / "elo_ladder.json"


def load_ladder() -> dict | None:  # type: ignore[type-arg]
    """Results of run_ladder.py, if it has been run."""
    if not LADDER.exists():
        return None
    return json.loads(LADDER.read_text(encoding="utf-8-sig"))  # type: ignore[no-any-return]


def elo_text(label: str, ladder: dict | None) -> str:  # type: ignore[type-arg]
    if ladder and label in ladder["ratings"]:
        elo, err = ladder["ratings"][label]
        return f"{elo:+.0f} (+/- {err:.0f})"
    return "not measured yet (run_ladder.py)"


def ladder_section(ladder: dict | None) -> str:  # type: ignore[type-arg]
    if not ladder:
        return ""
    games = ladder["settings"]["games_per_pair"]
    text = (
        f"Elo is relative to Phase 1 (= 0), chained from {games} games per neighbouring pair "
        f"at {ladder['settings']['movetime']:g} s per move (run_ladder.py). The error bars add "
        "up along the chain, so only big gaps are meaningful.\n\n"
        "| Match | W | D | L | Elo difference |\n|-------|---|---|---|----------------|\n"
    )
    for pair in ladder["pairs"]:
        text += (
            f"| {pair['a']} vs {pair['b']} | {pair['wins']} | {pair['draws']} | "
            f"{pair['losses']} | {pair['elo']:+.0f} (+/- {pair['error']:.0f}) |\n"
        )
    return text + "\n"


def table(rows: list[Row], seconds: float, ladder: dict | None = None) -> str:  # type: ignore[type-arg]
    head = (
        f"Mean depth reached in {seconds:g} s per move over the benchmark positions "
        "(range in brackets), and nodes per second.\n\n"
        f"| Version | Depth @ {seconds:g}s | Nodes/sec | Elo (+/- error) | Notes |\n"
        "|---------|-----------|-----------|---------------|-------|\n"
    )
    body = "".join(
        f"| {r.label} | {r.depth_text} | {r.nps:,} | {elo_text(r.label, ladder)} | {r.notes} |\n"
        for r in rows
    )
    body += "".join(f"| {name} | | | | |\n" for name in TAIL_ROWS)
    return head + body + "\n" + ladder_section(ladder)


STATUS = (
    "**Status: all phases complete** (Phase 2: move ordering, iterative deepening, "
    "killers/history, Zobrist hashing, transposition table, quiescence, piece-square tables; "
    "Phase 3: PVS, "
    "null-move pruning, late move reductions, opening book, UCI; Phase 4: tapered evaluation, "
    "pawn structure, king safety, Texel tuning; Phase 5: profiling, evaluation speed-ups; "
    "Phase 6: neural value network). "
    "Phase 7 self-play demo, Phase 8 Elo tools, Phase 9 GUI and report."
)


def write_readme(path: Path, rows: list[Row], seconds: float) -> None:
    text = path.read_text(encoding="utf-8-sig")
    start = text.find("## Results")
    end = text.find("## Tech Stack")
    if start == -1 or end == -1 or end < start:
        sys.exit("README.md has no '## Results' ... '## Tech Stack' region; nothing written")
    text = text[:start] + STATIC + table(rows, seconds, load_ladder()) + text[end:]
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

    total = 6 * len(fens) * args.seconds
    print(
        f"Measuring {len(fens)} positions x 6 configurations x {args.seconds:g} s = ~{total:.0f} s"
    )
    rows = [
        measure("Phase 1", "Alpha-Beta, material eval", fens, args.seconds, full=False),
        measure(
            "Phase 2",
            "ordering, iterative deepening, killers/history, TT, quiescence, PST",
            fens,
            args.seconds,
            full=True,
        ),
        measure(
            "Phase 3",
            "Phase 2 + PVS, null-move pruning, LMR",
            fens,
            args.seconds,
            full=True,
            pruning=True,
        ),
        measure(
            "Phase 4",
            "Phase 3 + tapered, tuned evaluation",
            fens,
            args.seconds,
            full=True,
            pruning=True,
            evaluator_name="tuned",
        ),
        measure(
            "Phase 5",
            "Phase 4 + faster evaluation, evaluation cache",
            fens,
            args.seconds,
            full=True,
            pruning=True,
            evaluator_name="tuned",
            cache=True,
        ),
        measure(
            "Phase 6",
            "Phase 5 search with the neural value network",
            fens,
            args.seconds,
            full=True,
            pruning=True,
            evaluator_name="neural",
            cache=True,
        ),
    ]
    print()
    print(table(rows, args.seconds, load_ladder()))
    if args.write_readme:
        write_readme(args.readme, rows, args.seconds)


if __name__ == "__main__":
    main()
