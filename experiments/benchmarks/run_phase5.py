"""Phase 5 report: every test and benchmark gate in one PASS/FAIL table.

Usage:
    python experiments/benchmarks/run_phase5.py                 # about 4 minutes

Speed-ups are judged by identical results plus lower time (run_speed.py), not by a short
match: with 20 games a match cannot resolve an effect this size (see the README).
Exit code 0 only if every check passes, so it can also run in CI.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = "experiments/benchmarks"


def main() -> None:
    py = sys.executable
    checks: list[tuple[str, list[str]]] = [
        ("tests (fast)", [py, "-m", "pytest", "-q", "-m", "not slow"]),
        ("speed: identical results, >=1.25x faster", [py, f"{BENCH}/run_speed.py"]),
        ("evaluation quality (phase 4 gates)", [py, f"{BENCH}/run_tuning.py"]),
        ("phase 3 regression (pruning gates)", [py, f"{BENCH}/run_pruning.py"]),
    ]
    print("Phase 5 report\n")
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
        print("PHASE 5: FAILED")
        sys.exit(1)
    print("PHASE 5: ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
