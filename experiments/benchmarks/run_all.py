"""Release check: lint, types, every test and every phase report in one table.

Usage:
    python experiments/benchmarks/run_all.py            # about 25 minutes
    python experiments/benchmarks/run_all.py --quick    # skip the slow Phase 2 regression

Exit code 0 only if everything passes. Run it before tagging a release.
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
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    py = sys.executable
    checks: list[tuple[str, list[str]]] = [
        (
            "ruff",
            [py, "-m", "ruff", "check", "--line-length", "100", "src", "tests", "experiments"],
        ),
        ("mypy", [py, "-m", "mypy", "src"]),
        ("all tests (including slow)", [py, "-m", "pytest", "-q"]),
    ]
    if not args.quick:
        checks.append(("phase 2 report", [py, f"{BENCH}/run_phase2.py"]))
    checks += [
        ("phase 3 report", [py, f"{BENCH}/run_phase3.py", "--skip-phase2"]),
        ("phase 4 report", [py, f"{BENCH}/run_phase4.py"]),
        ("phase 5 report", [py, f"{BENCH}/run_phase5.py"]),
        ("phase 6 report", [py, f"{BENCH}/run_phase6.py"]),
    ]
    print("Release check\n")
    print(f"{'check':<32}{'status':<8}{'time':>8}")
    print("-" * 48)
    failures: list[tuple[str, str]] = []
    for name, cmd in checks:
        start = time.perf_counter()
        proc = subprocess.run(
            cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        status = "PASS" if proc.returncode == 0 else "FAIL"
        print(f"{name:<32}{status:<8}{time.perf_counter() - start:>7.0f}s", flush=True)
        if proc.returncode != 0:
            failures.append((name, (proc.stdout + proc.stderr)[-1200:]))
    print()
    for name, tail in failures:
        print(f"--- {name} (last lines) ---\n{tail}\n")
    print("RELEASE CHECK: FAILED" if failures else "RELEASE CHECK: ALL PASSED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
