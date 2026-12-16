"""Elo and SPRT arithmetic shared by the match scripts (Phase 8).

Elo model: expected score of A against B is 1 / (1 + 10^(-d/400)) for an Elo difference d.
Everything here works from win/draw/loss counts of engine A.
"""

from __future__ import annotations

import math


def expected_score(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def score_to_elo(score: float) -> float:
    score = min(max(score, 1e-6), 1 - 1e-6)
    return -400.0 * math.log10(1.0 / score - 1.0)


def _moments(wins: int, draws: int, losses: int) -> tuple[int, float, float]:
    """Games, mean score and variance of the score of ONE game."""
    n = wins + draws + losses
    if n == 0:
        return 0, 0.5, 0.0
    mean = (wins + 0.5 * draws) / n
    var = (wins * (1 - mean) ** 2 + draws * (0.5 - mean) ** 2 + losses * mean**2) / n
    return n, mean, var


def elo_from_wdl(wins: int, draws: int, losses: int) -> tuple[float, float]:
    """Elo difference of A over B and its 95% error bar (normal approximation).

    With few games the error bar is large; treat the number as a rough guide only.
    """
    n, mean, var = _moments(wins, draws, losses)
    if n == 0:
        return 0.0, float("inf")
    # keep the mean off 0 and 1 so the formula stays finite after a shut-out
    eps = 0.5 / n
    m = min(max(mean, eps), 1 - eps)
    elo = score_to_elo(m)
    # all games alike (a shut-out or all draws) gives zero spread; floor it as if one more game
    # had gone the other way, so the error bar stays honest instead of 0 or infinite
    var = max(var, 1.0 / (4 * (n + 1)))
    se = math.sqrt(var / n)
    err = 1.96 * se * 400.0 / (math.log(10) * m * (1 - m))
    return elo, err


def sprt_bounds(alpha: float = 0.05, beta: float = 0.05) -> tuple[float, float]:
    """(lower, upper) log-likelihood-ratio bounds: below lower accepts H0, above upper H1."""
    return math.log(beta / (1 - alpha)), math.log((1 - beta) / alpha)


def llr(wins: int, draws: int, losses: int, elo0: float, elo1: float) -> float:
    """Log-likelihood ratio of H1 (true Elo gain = elo1) against H0 (= elo0).

    Normal approximation on the per-game score (the "generalised SPRT" used by Fishtest-style
    testers): LLR = N * (s1 - s0) * (2*mean - s0 - s1) / (2 * var).
    """
    n, mean, var = _moments(wins, draws, losses)
    if n == 0 or var == 0:
        return 0.0
    s0, s1 = expected_score(elo0), expected_score(elo1)
    return n * (s1 - s0) * (2 * mean - s0 - s1) / (2 * var)
