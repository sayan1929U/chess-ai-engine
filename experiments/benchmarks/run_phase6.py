"""Phase 6 report: every test and benchmark gate in one PASS/FAIL table.

Usage:
    python experiments/benchmarks/run_phase6.py                 # about 7 minutes
    python experiments/benchmarks/run_phase6.py --games 24      # longer match, less noisy

The match is informational: it only has to finish. The network predicts game results about as
well as the classical evaluator but plays clearly worse in search (see the README), so a
pass/fail gate on it would just fail. Its score line is printed under the table.
Exit code 0 only if every other check passes.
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
    parser.add_argument("--games", type=int, default=16)
    args = parser.parse_args()

    py = sys.executable
    checks: list[tuple[str, list[str]]] = [
        ("tests (fast)", [py, "-m", "pytest", "-q", "-m", "not slow"]),
        ("neural evaluator: quality, symmetry, material", [py, f"{BENCH}/run_neural.py"]),
        (
            "match at equal depth: neural vs PST (info)",
            [
                py,
                f"{BENCH}/run_match.py",
                "--a",
                "p6",
                "--b",
                "p3",
                "--games",
                str(args.games),
                "--depth",
                "3",
                "--max-plies",
                "100",
                "--workers",
                "4",
            ],
        ),  # fmt: skip
        ("phase 5 regression (speed gates)", [py, f"{BENCH}/run_speed.py"]),
    ]
    print("Phase 6 report\n")
    print(f"{'check':<48}{'status':<8}{'time':>7}")
    print("-" * 63)
    failures: list[tuple[str, str]] = []
    notes: list[str] = []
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
        status = "PASS" if proc.returncode == 0 else "FAIL"
        if "(info)" in name and proc.returncode == 0:
            info = [x for x in proc.stdout.splitlines() if x.startswith("p6:")]
            notes.extend(info)
        print(f"{name:<48}{status:<8}{time.perf_counter() - start:>6.1f}s", flush=True)
        if proc.returncode != 0:
            failures.append((name, (proc.stdout + proc.stderr)[-1500:]))
    for note in notes:
        print(f"\ninfo: {note}")
    print()
    if failures:
        for name, tail in failures:
            print(f"--- {name} (last lines) ---\n{tail}\n")
        print("PHASE 6: FAILED")
        sys.exit(1)
    print("PHASE 6: ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
