"""Phase 1 report: run every test and every benchmark gate, print one PASS/FAIL summary.

Usage:
    python experiments/benchmarks/run_phase1.py            # about 1 minute
    python experiments/benchmarks/run_phase1.py --slow     # also the deeper tests (about 2 more)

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
    args = parser.parse_args()

    py = sys.executable
    checks: list[tuple[str, list[str]]] = [
        ("tests (fast)", [py, "-m", "pytest", "-q", "-m", "not slow"]),
        (
            "alpha-beta: same result, >=5x fewer nodes",
            [py, f"{BENCH}/run_depth.py", "--min-reduction", "5"],
        ),
        ("engine facade: same nodes, low overhead", [py, f"{BENCH}/bench_engine.py"]),
        ("tactics: every puzzle solved", [py, f"{BENCH}/run_tactics.py", "--min-solve", "1.0"]),
        (
            "play: depth 3 scores >=95% vs random",
            [py, f"{BENCH}/run_vs_random.py", "--min-score", "0.95"],
        ),
    ]
    if args.slow:
        checks.append(("tests (slow)", [py, "-m", "pytest", "-q", "-m", "slow"]))

    print("Phase 1 report\n")
    print(f"{'check':<44}{'status':<8}{'time':>7}")
    print("-" * 59)

    failures: list[tuple[str, str]] = []
    for name, cmd in checks:
        start = time.perf_counter()
        proc = subprocess.run(
            cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        elapsed = time.perf_counter() - start
        status = "PASS" if proc.returncode == 0 else "FAIL"
        print(f"{name:<44}{status:<8}{elapsed:>6.1f}s", flush=True)
        if proc.returncode != 0:
            failures.append((name, (proc.stdout + proc.stderr)[-1500:]))

    print()
    if failures:
        for name, tail in failures:
            print(f"--- {name} (last lines) ---\n{tail}\n")
        print("PHASE 1: FAILED")
        sys.exit(1)
    print("PHASE 1: ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
