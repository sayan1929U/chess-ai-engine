"""Train the value network on the Texel position set (numpy only, no PyTorch needed).

Each position gets a target probability for "the side to move wins":
    target = lam * (game result)  +  (1 - lam) * (tuned classical evaluator's win probability)
lam = 1 learns from results only; lam < 1 also copies the classical evaluator ("distillation"),
which steadies a small data set. lam is chosen by the loss on validation games (games the
training never saw, split exactly as in Texel tuning), always measured against the real results.

The labelled set (16k positions) is small for a network with 25k weights, so --extra adds
unlabelled positions from random playouts. They have no game result, so their target is the
classical evaluator's probability alone ("distillation"); the labelled ones keep the mix above.

Usage:
    python experiments/training/train_value_net.py
    python experiments/training/train_value_net.py --extra 200000 --epochs 30 --no-write

Needs numpy. Writes models/value_net.npz (read by the "neural" evaluator).
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import chess
import numpy as np

from chess_ai.evaluation.neural import (
    CP_PER_UNIT,
    MODEL_FILE,
    K,
    Network,
    dense,
    encode_indices,
)
from chess_ai.evaluation.tapered import TunedEvaluator

ROOT = Path(__file__).resolve().parents[2]


def load(path: Path, every: int = 5):  # type: ignore[no-untyped-def]
    """Positions split by game: every `every`-th game is validation."""
    sets = {"train": ([], [], []), "valid": ([], [], [])}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            part = "valid" if int(row["game"]) % every == 0 else "train"
            board = chess.Board(row["fen"])
            white_result = float(row["result"])
            result = white_result if board.turn == chess.WHITE else 1.0 - white_result
            sets[part][0].append(board)
            sets[part][1].append(result)
    teacher = TunedEvaluator()
    out = {}
    for name, (boards, results, _) in sets.items():
        scores = np.array([teacher.evaluate(b) for b in boards], dtype=float)
        out[name] = {
            "x": encode_indices(boards),
            "result": np.array(results),
            "teacher": 1.0 / (1.0 + np.exp(-K * scores)),
            "teacher_cp": scores,
        }
    return out


def random_playout_positions(count: int, seed: int) -> list[chess.Board]:
    """Positions from random games (cheap, unlabelled, deliberately varied).

    Positions right after a capture are kept on purpose: quiescence search asks the network
    about exactly those, so it must have seen them."""
    rng = random.Random(seed)
    boards: list[chess.Board] = []
    while len(boards) < count:
        board = chess.Board()
        for ply in range(rng.randint(8, 100)):
            moves = list(board.legal_moves)
            if not moves:
                break
            move = rng.choice(moves)
            board.push(move)
            if ply >= 6 and ply % 3 == 0 and not board.is_check():
                boards.append(board.copy(stack=False))
    return boards[:count]


def add_extra(data: dict, count: int, seed: int) -> None:  # type: ignore[type-arg]
    """Append unlabelled positions to the training set (result = NaN, teacher only)."""
    boards = random_playout_positions(count, seed)
    teacher = TunedEvaluator()
    scores = np.array([teacher.evaluate(b) for b in boards], dtype=float)
    tr = data["train"]
    tr["x"] = np.concatenate([tr["x"], encode_indices(boards)])
    tr["result"] = np.concatenate([tr["result"], np.full(len(boards), np.nan)])
    tr["teacher"] = np.concatenate([tr["teacher"], 1.0 / (1.0 + np.exp(-K * scores))])


def prob(s: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(K * CP_PER_UNIT * s, -30, 30)))


def train(
    data: dict,  # type: ignore[type-arg]
    lam: float,
    hidden: tuple[int, int],
    epochs: int,
    lr: float,
    batch: int,
    weight_decay: float,
    seed: int,
) -> tuple[Network, list[tuple[int, float, float]]]:
    rng = np.random.default_rng(seed)
    net = Network.init(seed, hidden)
    tr, va = data["train"], data["valid"]
    labelled = ~np.isnan(tr["result"])
    target = np.where(
        labelled, lam * np.nan_to_num(tr["result"]) + (1 - lam) * tr["teacher"], tr["teacher"]
    )
    m = {k: np.zeros_like(v) for k, v in net.p.items()}
    v = {k: np.zeros_like(x) for k, x in net.p.items()}
    best = (float("inf"), {k: x.copy() for k, x in net.p.items()})
    history = []
    lab_idx = np.flatnonzero(labelled)[:3000]  # a fixed sample of labelled rows for the train loss
    lab_result = tr["result"][lab_idx]
    step = 0
    n = len(target)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        rate = lr * (0.5 * (1 + np.cos(np.pi * (epoch - 1) / epochs)))  # cosine decay
        for start in range(0, n, batch):
            idx = order[start : start + batch]
            _, grads = net.loss_and_grads(dense(tr["x"][idx]), target[idx], weight_decay)
            step += 1
            for name, g in grads.items():
                m[name] = 0.9 * m[name] + 0.1 * g
                v[name] = 0.999 * v[name] + 0.001 * g * g
                m_hat = m[name] / (1 - 0.9**step)
                v_hat = v[name] / (1 - 0.999**step)
                net.p[name] -= rate * m_hat / (np.sqrt(v_hat) + 1e-8)
        train_loss = float(np.mean((prob(net.forward(dense(tr["x"][lab_idx]))) - lab_result) ** 2))
        valid_loss = float(np.mean((prob(net.forward(dense(va["x"]))) - va["result"]) ** 2))
        history.append((epoch, train_loss, valid_loss))
        if valid_loss < best[0]:
            best = (valid_loss, {k: x.copy() for k, x in net.p.items()})
    net.p = best[1]
    return net, history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data/texel_positions.csv")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--extra", type=int, default=150_000, help="unlabelled playout positions")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--hidden", type=int, nargs=2, default=[64, 32])
    parser.add_argument("--lams", type=float, nargs="+", default=[0.3])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=MODEL_FILE)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    if not args.data.exists():
        sys.exit(f"{args.data} not found")

    data = load(args.data)
    tr, va = data["train"], data["valid"]
    labelled_count = len(tr["result"])
    if args.extra:
        add_extra(data, args.extra, args.seed + 1)
    print(
        f"{labelled_count} labelled + {len(tr['result']) - labelled_count} unlabelled train, "
        f"{len(va['result'])} validation positions"
    )
    teacher_loss = float(np.mean((va["teacher"] - va["result"]) ** 2))
    print(f"validation loss of the classical (tuned) evaluator at K={K}: {teacher_loss:.5f}\n")
    hidden = (args.hidden[0], args.hidden[1])

    print(f"{'lambda':>8}{'best valid loss':>18}{'epoch':>7}{'seconds':>9}")
    best = None
    for lam in args.lams:
        start = time.perf_counter()
        net, history = train(
            data, lam, hidden, args.epochs, args.lr, args.batch, args.weight_decay, args.seed
        )
        epoch, _, loss = min(history, key=lambda h: h[2])
        print(f"{lam:>8.1f}{loss:>18.5f}{epoch:>7}{time.perf_counter() - start:>9.1f}", flush=True)
        if best is None or loss < best[0]:
            best = (loss, lam, net, history)
    assert best is not None
    loss, lam, net, history = best
    print(f"\nchosen lambda = {lam}: validation loss {loss:.5f} (classical {teacher_loss:.5f})")
    for epoch, tr_loss, va_loss in history[:: max(1, len(history) // 8)]:
        print(f"  epoch {epoch:>3}  train {tr_loss:.5f}  validation {va_loss:.5f}")
    if not args.no_write:
        info = {
            "lambda": lam,
            "valid_loss": round(loss, 5),
            "positions": len(tr["result"]),
            "epochs": args.epochs,
        }
        net.save(args.out, info)
        print(f"\nwritten: {args.out}")


if __name__ == "__main__":
    main()
