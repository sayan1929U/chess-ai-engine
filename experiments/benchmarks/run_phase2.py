"""Phase 2 report: every test and every benchmark gate in one PASS/FAIL table.

Usage:
    python experiments/benchmarks/run_phase2.py                  # about 5 minutes
    python experiments/benchmarks/run_phase2.py --skip-phase1    # leave out the Phase 1 regression
    python experiments/benchmarks/run_phase2.py --slow           # also the slow tests

Exit code 0 only if every check passes, so it can also run in CI.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = "experiments/benchmarks"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slow", action="store_true", help="also run the slow tests")
    parser.add_argument("--skip-phase1", action="store_true", help="skip the Phase 1 regression")
    args = parser.parse_args()

    py = sys.executable
    checks: list[tuple[str, list[str]]] = [
        ("tests (fast)", [py, "-m", "pytest", "-q", "-m", "not slow"]),
        (
            "move ordering: >=3x fewer nodes",
            [py, f"{BENCH}/run_ordering.py", "--min-reduction", "3", "--min-first-cutoff", "0.8"],
        ),
        ("iterative deepening: same score, time held", [py, f"{BENCH}/run_iterative.py"]),
        (
            "killers/history: fewer nodes in total",
            [py, f"{BENCH}/run_heuristics.py", "--depth", "5", "--min-reduction", "1.2"],
        ),
        ("zobrist: matches polyglot, no collisions", [py, f"{BENCH}/run_zobrist.py"]),
        (
            "TT + quiescence: same score, puzzles solved",
            [py, f"{BENCH}/run_features.py", "--min-tt-reduction", "1.2"],
        ),
        (
            "PST beats material in a match",
            [py, f"{BENCH}/run_pst.py", "--min-score", "0.5"],
        ),
    ]
    if not args.skip_phase1:
        checks.append(("phase 1 regression (all gates)", [py, f"{BENCH}/run_phase1.py"]))
    if args.slow:
        checks.append(("tests (slow)", [py, "-m", "pytest", "-q", "-m", "slow"]))

    print("Phase 2 report\n")
    print(f"{'check':<48}{'status':<8}{'time':>7}")
    print("-" * 63)

    failures: list[tuple[str, str]] = []
    for name, cmd in checks:
        script = cmd[1] if cmd[1].endswith(".py") else None
        if script and not (ROOT / script).exists():
            print(f"{name:<48}{'SKIP':<8}{'-':>7}  (missing {script})", flush=True)
            failures.append((name, f"script not found: {script}"))
            continue
        start = time.perf_counter()
        proc = subprocess.run(
            cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        elapsed = time.perf_counter() - start
        status = "PASS" if proc.returncode == 0 else "FAIL"
        print(f"{name:<48}{status:<8}{elapsed:>6.1f}s", flush=True)
        if proc.returncode != 0:
            failures.append((name, (proc.stdout + proc.stderr)[-1500:]))

    print()
    if failures:
        for name, tail in failures:
            print(f"--- {name} (last lines) ---\n{tail}\n")
        print("PHASE 2: FAILED")
        sys.exit(1)
    print("PHASE 2: ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
