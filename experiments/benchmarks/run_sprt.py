"""SPRT: play games until there is statistical evidence about whether A is stronger than B.

A fixed number of games is wasteful: a big gain shows up in a few dozen games, a tiny one needs
thousands. The sequential probability ratio test plays in small batches and stops as soon as the
evidence is strong enough either way.

  H0: the true Elo difference (A over B) is --elo0 (default 0: no gain)
  H1: the true Elo difference is --elo1 (default 20)

After each batch the log-likelihood ratio (LLR) is compared with two bounds set by the error
rates --alpha (accept H1 wrongly) and --beta (accept H0 wrongly). With the default 5% / 5% the
bounds are -2.94 and +2.94.

Usage:
    python experiments/benchmarks/run_sprt.py --a p5 --b p4 --workers 6
    python experiments/benchmarks/run_sprt.py --a p3 --b p2 --elo0 0 --elo1 30 --max-games 200

Exit code: 0 = H1 accepted (A is better), 1 = H0 accepted (no evidence of the gain),
2 = no decision within --max-games. Games depend on machine speed, so a result is only
comparable between engines run on the same machine at the same time per move.
"""

from __future__ import annotations

import argparse
import os
import sys

from elo import elo_from_wdl, llr, sprt_bounds
from run_match import PRESETS, run_match


def sprt(
    a: str,
    b: str,
    elo0: float,
    elo1: float,
    alpha: float,
    beta: float,
    max_games: int,
    batch: int,
    movetime: float,
    max_plies: int,
    workers: int,
    depth: int | None = None,
) -> tuple[str, tuple[int, int, int], float]:
    """Run the test. Returns (verdict, (wins, draws, losses), final LLR)."""
    lower, upper = sprt_bounds(alpha, beta)
    w = d = lo = 0
    played = 0
    value = 0.0
    verdict = "undecided"
    print(f"SPRT {a} vs {b}: H0 Elo {elo0:+g}, H1 Elo {elo1:+g}, bounds [{lower:.2f}, {upper:.2f}]")
    print(f"{'games':>6}{'W':>5}{'D':>5}{'L':>5}{'score':>8}{'Elo':>8}{'LLR':>8}")
    while played < max_games and verdict == "undecided":
        n = min(batch, max_games - played)
        bw, bd, bl = run_match(
            a, b, n, movetime, max_plies, verbose=False, depth=depth,
            workers=workers, first_game=played,
        )  # fmt: skip
        w, d, lo = w + bw, d + bd, lo + bl
        played += n
        value = llr(w, d, lo, elo0, elo1)
        elo, _ = elo_from_wdl(w, d, lo)
        score = (w + 0.5 * d) / played
        print(f"{played:>6}{w:>5}{d:>5}{lo:>5}{score:>8.1%}{elo:>+8.0f}{value:>8.2f}", flush=True)
        if value >= upper:
            verdict = "H1"
        elif value <= lower:
            verdict = "H0"
    return verdict, (w, d, lo), value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", choices=PRESETS, default="p5")
    parser.add_argument("--b", choices=PRESETS, default="p4")
    parser.add_argument("--elo0", type=float, default=0.0)
    parser.add_argument("--elo1", type=float, default=20.0)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--max-games", type=int, default=300)
    parser.add_argument("--batch", type=int, default=0, help="games per batch (default: workers*2)")
    parser.add_argument("--movetime", type=float, default=0.1)
    parser.add_argument("--max-plies", type=int, default=100)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    batch = args.batch or max(2, args.workers * 2)
    batch += batch % 2  # whole colour pairs

    verdict, (w, d, lo), value = sprt(
        args.a, args.b, args.elo0, args.elo1, args.alpha, args.beta, args.max_games,
        batch, args.movetime, args.max_plies, args.workers, args.depth,
    )  # fmt: skip
    elo, err = elo_from_wdl(w, d, lo)
    print(f"\n{args.a} vs {args.b}: +{w} ={d} -{lo}  Elo {elo:+.0f} +/- {err:.0f}  LLR {value:.2f}")
    if verdict == "H1":
        print(f"H1 accepted: {args.a} is stronger than {args.b}")
        sys.exit(0)
    if verdict == "H0":
        print(f"H0 accepted: no evidence that {args.a} gains {args.elo1:g} Elo over {args.b}")
        sys.exit(1)
    print(f"no decision after {w + d + lo} games (LLR between the bounds); play more games")
    sys.exit(2)


if __name__ == "__main__":
    main()
