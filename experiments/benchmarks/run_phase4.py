"""Phase 4 report: every test and benchmark gate in one PASS/FAIL table.

Usage:
    python experiments/benchmarks/run_phase4.py                 # about 8 minutes
    python experiments/benchmarks/run_phase4.py --games 24      # longer match, less noisy

The match uses a fixed depth, so it measures evaluation quality only. The new evaluator is slower,
so at equal time per move it has no clear edge yet (Phase 5 works on speed).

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
    parser.add_argument("--games", type=int, default=16)
    args = parser.parse_args()

    py = sys.executable
    checks: list[tuple[str, list[str]]] = [
        ("tests (fast)", [py, "-m", "pytest", "-q", "-m", "not slow"]),
        ("evaluation quality: tuned predicts results best", [py, f"{BENCH}/run_tuning.py"]),
        (
            "match at equal depth: tuned eval vs PST",
            [
                py,
                f"{BENCH}/run_match.py",
                "--a",
                "p4",
                "--b",
                "p3",
                "--games",
                str(args.games),
                "--depth",
                "3",
                "--max-plies",
                "100",
                "--min-score",
                "0.45",
            ],
        ),  # fmt: skip
        ("phase 3 regression (pruning gates)", [py, f"{BENCH}/run_pruning.py"]),
    ]
    print("Phase 4 report\n")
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
        status = "PASS" if proc.returncode == 0 else "FAIL"
        print(f"{name:<48}{status:<8}{time.perf_counter() - start:>6.1f}s", flush=True)
        if proc.returncode != 0:
            failures.append((name, (proc.stdout + proc.stderr)[-1500:]))
    print()
    if failures:
        for name, tail in failures:
            print(f"--- {name} (last lines) ---\n{tail}\n")
        print("PHASE 4: FAILED")
        sys.exit(1)
    print("PHASE 4: ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
