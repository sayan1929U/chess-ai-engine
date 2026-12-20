"""Elo ladder: every phase's engine against the previous one, chained into one rating list.

Plays --games games for each neighbouring pair (p1-p2, p2-p3, ...), turns each into an Elo
difference with an error bar, and adds them up from p1 = 0. Errors add as the square root of the
sum of squares. The result is saved to experiments/results/elo_ladder.json, and
run_summary.py --write-readme puts it into the README table.

Usage:
    python experiments/benchmarks/run_ladder.py                     # 40 games per pair
    python experiments/benchmarks/run_ladder.py --games 100 --workers 6 --movetime 0.1
    python experiments/benchmarks/run_ladder.py --games 60 --workers 6 --resume   # only new pairs

A chain is only as good as its weakest link: with 40 games per pair each error bar is about
+/-100 Elo, so only large gaps are visible. Use SPRT (run_sprt.py) to settle a close pair.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

from elo import elo_from_wdl
from run_match import run_match

RESULTS = Path(__file__).resolve().parents[1] / "results" / "elo_ladder.json"
CHAIN = ["p1", "p2", "p3", "p4", "p5", "p6"]
PHASE = {
    "p1": "Phase 1",
    "p2": "Phase 2",
    "p3": "Phase 3",
    "p4": "Phase 4",
    "p5": "Phase 5",
    "p6": "Phase 6",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=40, help="games per neighbouring pair")
    parser.add_argument("--movetime", type=float, default=0.1)
    parser.add_argument("--max-plies", type=int, default=100)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep pairs already in the results file (same games and movetime), play only new ones",
    )
    args = parser.parse_args()
    games = args.games + args.games % 2

    print(
        f"Elo ladder: {games} games per pair, {args.movetime}s per move, {args.workers} workers\n"
    )
    print(f"{'pair':<10}{'W':>4}{'D':>4}{'L':>4}{'score':>8}{'Elo':>8}{'+/-':>7}{'minutes':>9}")
    pairs = []
    ratings = {CHAIN[0]: (0.0, 0.0)}
    old: dict[tuple[str, str], dict] = {}  # type: ignore[type-arg]
    if args.resume and args.out.exists():
        saved = json.loads(args.out.read_text(encoding="utf-8-sig"))
        same = saved["settings"] == {"games_per_pair": games, "movetime": args.movetime}
        if same:
            old = {(p["a"], p["b"]): p for p in saved["pairs"]}
        else:
            print("(settings differ from the saved file, so every pair is played again)\n")
    for weaker, stronger in zip(CHAIN, CHAIN[1:], strict=False):
        start = time.perf_counter()
        if (stronger, weaker) in old:
            w, d, lo = (old[(stronger, weaker)][k] for k in ("wins", "draws", "losses"))
            note = " (kept)"
        else:
            w, d, lo = run_match(
                stronger, weaker, games, args.movetime, args.max_plies, verbose=False,
                workers=args.workers,
            )  # fmt: skip
            note = ""
        elo, err = elo_from_wdl(w, d, lo)
        base, base_err = ratings[weaker]
        ratings[stronger] = (base + elo, math.hypot(base_err, err))
        pairs.append(
            {"a": stronger, "b": weaker, "wins": w, "draws": d, "losses": lo,
             "elo": round(elo, 1), "error": round(err, 1)}
        )  # fmt: skip
        score = (w + 0.5 * d) / games
        mins = (time.perf_counter() - start) / 60
        print(
            f"{stronger + '-' + weaker:<10}{w:>4}{d:>4}{lo:>4}{score:>8.0%}{elo:>+8.0f}{err:>7.0f}"
            f"{mins:>9.1f}{note}",
            flush=True,
        )

    print(f"\n{'version':<10}{'Elo':>8}{'+/-':>7}")
    for name in CHAIN:
        elo, err = ratings[name]
        print(f"{PHASE[name]:<10}{elo:>+8.0f}{err:>7.0f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "settings": {"games_per_pair": games, "movetime": args.movetime},
        "pairs": pairs,
        "ratings": {PHASE[n]: [round(e, 1), round(r, 1)] for n, (e, r) in ratings.items()},
    }
    args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="ascii", newline="\n")
    print(f"\nsaved: {args.out}")


if __name__ == "__main__":
    main()
