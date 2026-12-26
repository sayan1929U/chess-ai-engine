"""Phase 8 tools: Elo arithmetic, SPRT and the match runner."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).parents[1] / "experiments" / "benchmarks"
sys.path.insert(0, str(BENCH))

import elo  # noqa: E402
import run_match  # noqa: E402


def test_elo_and_score_are_inverse() -> None:
    assert elo.score_to_elo(0.5) == pytest.approx(0.0)
    assert elo.score_to_elo(0.64) == pytest.approx(100, abs=0.1)
    for score in (0.1, 0.35, 0.5, 0.8):
        assert elo.expected_score(elo.score_to_elo(score)) == pytest.approx(score)
    assert elo.score_to_elo(0.7) == pytest.approx(-elo.score_to_elo(0.3))


def test_elo_from_wdl_is_symmetric_and_the_error_shrinks_with_games() -> None:
    a, err_a = elo.elo_from_wdl(30, 20, 10)
    b, _ = elo.elo_from_wdl(10, 20, 30)
    assert a == pytest.approx(-b) and a > 0
    _, err_big = elo.elo_from_wdl(300, 200, 100)
    assert err_big < err_a / 2.5
    assert elo.elo_from_wdl(0, 0, 0)[1] == math.inf
    elo0, err0 = elo.elo_from_wdl(0, 10, 0)  # all draws: Elo 0, but not certain
    assert elo0 == 0.0 and 20 < err0 < 200
    shutout, _ = elo.elo_from_wdl(10, 0, 0)
    assert math.isfinite(shutout) and shutout > 100


def test_sprt_bounds_and_llr_signs() -> None:
    lower, upper = elo.sprt_bounds(0.05, 0.05)
    assert upper == pytest.approx(-lower) and upper == pytest.approx(math.log(19))
    assert elo.llr(0, 0, 0, 0, 20) == 0.0
    assert elo.llr(60, 20, 20, 0, 20) > 0 > elo.llr(20, 20, 60, 0, 20)
    # a score exactly half way between the two hypotheses is neutral
    s0, s1 = elo.expected_score(0), elo.expected_score(20)
    mid = (s0 + s1) / 2
    n = 1000
    wins = round(n * mid * 0.7)  # arbitrary draw share
    draws = round(2 * (n * mid - wins))
    losses = n - wins - draws
    assert abs(elo.llr(wins, draws, losses, 0, 20)) < 0.5
    more = [elo.llr(40 + k, 20, 40 - k, 0, 20) for k in range(0, 30, 5)]
    assert more == sorted(more)


def simulate(true_elo: float, rng: random.Random, draw_rate: float = 0.35) -> str:
    """Play simulated games until the SPRT decides; return 'H1', 'H0' or 'none'."""
    lower, upper = elo.sprt_bounds(0.05, 0.05)
    score = elo.expected_score(true_elo)
    win = score - draw_rate / 2
    w = d = lo = 0
    for game in range(1, 6001):
        r = rng.random()
        if r < win:
            w += 1
        elif r < win + draw_rate:
            d += 1
        else:
            lo += 1
        if game % 10 == 0 and game >= 30:
            value = elo.llr(w, d, lo, 0, 20)
            if value >= upper:
                return "H1"
            if value <= lower:
                return "H0"
    return "none"


def test_sprt_error_rates_are_close_to_the_nominal_ones() -> None:
    rng = random.Random(1)
    runs = 150
    false_positive = sum(simulate(0, rng) == "H1" for _ in range(runs)) / runs
    power = sum(simulate(40, rng) == "H1" for _ in range(runs)) / runs
    assert false_positive < 0.12  # nominal 5%: the normal approximation is a little loose
    assert power > 0.85


def test_presets_all_build_an_engine() -> None:
    for name, preset in run_match.PRESETS.items():
        if preset["evaluator"] == "neural":
            pytest.importorskip("numpy")  # the network needs numpy; CI may not install it
        engine = run_match.make_engine(name, max_depth=2)
        assert engine.search(__import__("chess").Board(), depth=2).best_move is not None


def test_parallel_match_equals_sequential_match_at_fixed_depth() -> None:
    args = ("p3", "p1", 4, 0.0, 30)
    seq = run_match.run_match(*args, verbose=False, depth=2, workers=1)
    par = run_match.run_match(*args, verbose=False, depth=2, workers=2)
    assert seq == par and sum(seq) == 4
