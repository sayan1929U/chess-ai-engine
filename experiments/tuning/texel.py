"""Texel tuning: fit the evaluation weights to game results by gradient descent.

Idea (Texel's tuning method): a good evaluation should predict who wins. Map a score to a win
probability with p = 1 / (1 + exp(-K * score)) and minimise the mean squared error between p and
the real result (1, 0.5, 0) over many labelled positions. The evaluation is linear in the
weights (see features.py), so the gradient is cheap and plain Adam is enough.

Steps: 1) fit the scale K with the starting weights, 2) run Adam on all weights except the
middlegame pawn value (it fixes the scale), 3) keep the iteration with the lowest loss on a
validation set of games the optimiser never saw, 4) round to integers and write the weights.

Usage:
    python experiments/tuning/texel.py --data data/texel_positions.csv
    python experiments/tuning/texel.py --data data/texel_positions.csv --no-write

Needs numpy (pip install numpy). The result file is read by the "tuned" evaluator.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import chess
import numpy as np

from chess_ai.evaluation import features
from chess_ai.evaluation.tapered import DEFAULT_WEIGHTS, MAX_PHASE, WEIGHTS_FILE, terms

ROOT = Path(__file__).resolve().parents[2]


def load_csv(path: Path) -> tuple[list[int], list[float], list[str]]:
    games: list[int] = []
    results: list[float] = []
    fens: list[str] = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            games.append(int(row["game"]))
            results.append(float(row["result"]))
            fens.append(row["fen"])
    return games, results, fens


class Data:
    """Arrays for one set of positions (everything from White's point of view)."""

    def __init__(self, fens: list[str], results: list[float]) -> None:
        n = len(fens)
        self.pst_mg = np.zeros(n)
        self.pst_eg = np.zeros(n)
        self.phase = np.zeros(n)
        self.feats = np.zeros((n, features.COUNT))
        for i, fen in enumerate(fens):
            self.pst_mg[i], self.pst_eg[i], phase, row = terms(chess.Board(fen))
            self.phase[i] = phase
            self.feats[i] = row
        self.y = np.array(results)

    def __len__(self) -> int:
        return len(self.y)

    def scores(self, w_mg: np.ndarray, w_eg: np.ndarray) -> np.ndarray:
        mg = self.pst_mg + self.feats @ w_mg
        eg = self.pst_eg + self.feats @ w_eg
        return (mg * self.phase + eg * (MAX_PHASE - self.phase)) / MAX_PHASE


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def loss_of(scores: np.ndarray, y: np.ndarray, k: float) -> float:
    return float(np.mean((sigmoid(k * scores) - y) ** 2))


def fit_k(scores: np.ndarray, y: np.ndarray) -> float:
    """Best scale K for a set of scores (ternary search on a convex-enough interval)."""
    lo, hi = 1e-5, 0.05
    for _ in range(60):
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if loss_of(scores, y, a) < loss_of(scores, y, b):
            hi = b
        else:
            lo = a
    return (lo + hi) / 2


def default_vectors() -> tuple[np.ndarray, np.ndarray]:
    mg = np.array([DEFAULT_WEIGHTS[n][0] for n in features.NAMES], dtype=float)
    eg = np.array([DEFAULT_WEIGHTS[n][1] for n in features.NAMES], dtype=float)
    return mg, eg


def tune(
    train: Data,
    valid: Data,
    k: float,
    steps: int = 1500,
    lr: float = 0.5,
    seed_weights: tuple[np.ndarray, np.ndarray] | None = None,
    l2: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, float, float]]]:
    """Adam on all weights except the middlegame pawn. Returns the best-validation weights.

    l2 pulls every weight back towards its starting value (ridge penalty l2 * sum(dw^2)): with
    thousands of correlated positions the data alone cannot pin down 40 weights, and without a
    pull the odd ones drift to silly values.
    """
    w_mg, w_eg = (v.copy() for v in (seed_weights or default_vectors()))
    anchor = np.concatenate(seed_weights or default_vectors())
    m = np.zeros(2 * features.COUNT)
    v = np.zeros(2 * features.COUNT)
    frozen = np.zeros(2 * features.COUNT, dtype=bool)
    frozen[features.INDEX["pawn"]] = True
    best = (loss_of(valid.scores(w_mg, w_eg), valid.y, k), w_mg.copy(), w_eg.copy())
    history: list[tuple[int, float, float]] = []
    mg_share = train.phase / MAX_PHASE
    eg_share = 1.0 - mg_share
    for step in range(1, steps + 1):
        p = sigmoid(k * train.scores(w_mg, w_eg))
        common = 2.0 * (p - train.y) * p * (1.0 - p) * k / len(train)
        grad = np.concatenate(
            [train.feats.T @ (common * mg_share), train.feats.T @ (common * eg_share)]
        )
        grad += 2.0 * l2 * (np.concatenate([w_mg, w_eg]) - anchor)
        grad[frozen] = 0.0
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        m_hat = m / (1 - 0.9**step)
        v_hat = v / (1 - 0.999**step)
        update = lr * m_hat / (np.sqrt(v_hat) + 1e-12)
        w_mg -= update[: features.COUNT]
        w_eg -= update[features.COUNT :]
        if step % 25 == 0 or step == steps:
            tr = loss_of(train.scores(w_mg, w_eg), train.y, k)
            va = loss_of(valid.scores(w_mg, w_eg), valid.y, k)
            history.append((step, tr, va))
            if va < best[0]:
                best = (va, w_mg.copy(), w_eg.copy())
    return best[1], best[2], history


def split_by_game(
    games: list[int], results: list[float], fens: list[str], every: int = 5
) -> tuple[Data, Data]:
    """Every `every`-th game goes to validation, so no game is in both sets."""
    train_idx = [i for i, g in enumerate(games) if g % every != 0]
    valid_idx = [i for i, g in enumerate(games) if g % every == 0]
    train = Data([fens[i] for i in train_idx], [results[i] for i in train_idx])
    valid = Data([fens[i] for i in valid_idx], [results[i] for i in valid_idx])
    return train, valid


def write_weights(
    path: Path, w_mg: np.ndarray, w_eg: np.ndarray, info: dict[str, object]
) -> dict[str, tuple[int, int]]:
    weights = {
        name: (int(round(w_mg[i])), int(round(w_eg[i]))) for i, name in enumerate(features.NAMES)
    }
    text = json.dumps({"info": info, "weights": weights}, indent=2)
    path.write_text(text + "\n", encoding="ascii", newline="\n")
    return weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data/texel_positions.csv")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=WEIGHTS_FILE)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    if not args.data.exists():
        sys.exit(f"{args.data} not found; run experiments/tuning/generate.py first")

    games, results, fens = load_csv(args.data)
    train, valid = split_by_game(games, results, fens)
    print(f"{len(fens)} positions: {len(train)} train, {len(valid)} validation (split by game)")
    w0_mg, w0_eg = default_vectors()
    k = fit_k(train.scores(w0_mg, w0_eg), train.y)
    before_tr = loss_of(train.scores(w0_mg, w0_eg), train.y, k)
    before_va = loss_of(valid.scores(w0_mg, w0_eg), valid.y, k)
    print(f"K = {k:.5f}; loss before: train {before_tr:.5f}, validation {before_va:.5f}")

    print("\nridge strength (pull towards the starting weights), chosen on validation loss:")
    best_l2, best_loss = 0.0, float("inf")
    for l2 in (0.0, 1e-7, 1e-6, 1e-5, 1e-4):
        a_mg, a_eg, _ = tune(train, valid, k, args.steps, args.lr, l2=l2)
        va = loss_of(valid.scores(np.round(a_mg), np.round(a_eg)), valid.y, k)
        print(f"  l2 {l2:<8g} validation {va:.5f}")
        if va < best_loss - 1e-6:
            best_l2, best_loss = l2, va
    print(f"using l2 = {best_l2:g}\n")
    w_mg, w_eg, history = tune(train, valid, k, args.steps, args.lr, l2=best_l2)
    for step, tr, va in history[:: max(1, len(history) // 8)]:
        print(f"  step {step:>5}  train {tr:.5f}  validation {va:.5f}")
    r_mg, r_eg = np.round(w_mg), np.round(w_eg)  # evaluate exactly what will be written
    after_tr = loss_of(train.scores(r_mg, r_eg), train.y, k)
    after_va = loss_of(valid.scores(r_mg, r_eg), valid.y, k)
    print(f"loss after (rounded): train {after_tr:.5f}, validation {after_va:.5f}")

    print(f"\n{'feature':<22}{'start mg/eg':>14}{'tuned mg/eg':>14}")
    for i, name in enumerate(features.NAMES):
        d_mg, d_eg = DEFAULT_WEIGHTS[name]
        print(f"{name:<22}{d_mg:>8.0f}/{d_eg:<5.0f}{r_mg[i]:>8.0f}/{r_eg[i]:<5.0f}")
    if not args.no_write:
        info = {
            "positions": len(fens),
            "k": round(k, 6),
            "l2": best_l2,
            "validation_loss_before": round(before_va, 5),
            "validation_loss_after": round(after_va, 5),
        }
        write_weights(args.out, r_mg, r_eg, info)
        print(f"\nwritten: {args.out}")


if __name__ == "__main__":
    main()
