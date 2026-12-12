"""Phase 3 report: every test and benchmark gate in one PASS/FAIL table.

Usage:
    python experiments/benchmarks/run_phase3.py                 # about 4 minutes
    python experiments/benchmarks/run_phase3.py --skip-phase2   # leave out the Phase 2 regression
    python experiments/benchmarks/run_phase3.py --games 16      # longer match, less noisy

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

UCI_INPUT = "uci\nisready\nposition startpos moves e2e4 e7e5\ngo depth 3\nquit\n"


def uci_smoke() -> int:
    proc = subprocess.run(
        [sys.executable, "-m", "chess_ai.interfaces.uci"],
        input=UCI_INPUT,
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=120,
    )
    lines = proc.stdout.splitlines()
    ok = "uciok" in lines and "readyok" in lines and any(x.startswith("bestmove") for x in lines)
    return 0 if ok else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-phase2", action="store_true")
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--movetime", type=float, default=0.1)
    args = parser.parse_args()

    py = sys.executable
    checks: list[tuple[str, list[str] | None]] = [
        ("tests (fast)", [py, "-m", "pytest", "-q", "-m", "not slow"]),
        ("pruning: fewer nodes, PVS exact, puzzles", [py, f"{BENCH}/run_pruning.py"]),
        (
            "match: Phase 3 does not lose to Phase 2",
            [
                py,
                f"{BENCH}/run_match.py",
                "--a",
                "p3",
                "--b",
                "p2",
                "--games",
                str(args.games),
                "--movetime",
                str(args.movetime),
                "--min-score",
                "0.4",
            ],
        ),  # fmt: skip
        ("UCI: handshake and a move over stdin/stdout", None),
    ]
    if not args.skip_phase2:
        checks.append(("phase 2 regression (all gates)", [py, f"{BENCH}/run_phase2.py"]))

    print("Phase 3 report\n")
    print(f"{'check':<48}{'status':<8}{'time':>7}")
    print("-" * 63)
    failures: list[tuple[str, str]] = []
    for name, cmd in checks:
        start = time.perf_counter()
        if cmd is None:
            code, tail = uci_smoke(), "UCI handshake or bestmove missing"
        else:
            script = cmd[1] if cmd[1].endswith(".py") else None
            if script and not (ROOT / script).exists():
                print(f"{name:<48}{'SKIP':<8}{'-':>7}  (missing {script})", flush=True)
                failures.append((name, f"script not found: {script}"))
                continue
            proc = subprocess.run(
                cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace"
            )
            code, tail = proc.returncode, (proc.stdout + proc.stderr)[-1500:]
        status = "PASS" if code == 0 else "FAIL"
        print(f"{name:<48}{status:<8}{time.perf_counter() - start:>6.1f}s", flush=True)
        if code != 0:
            failures.append((name, tail))

    print()
    if failures:
        for name, tail in failures:
            print(f"--- {name} (last lines) ---\n{tail}\n")
        print("PHASE 3: FAILED")
        sys.exit(1)
    print("PHASE 3: ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
