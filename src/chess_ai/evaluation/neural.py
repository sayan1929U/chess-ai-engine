"""Neural value network: a small NNUE-style evaluator (Phase 6).

Input: 768 on/off features, "is there a <piece> of <mine/theirs> on <square>", seen from the
side to move (for Black the board is flipped vertically, so one network serves both colours).
Network: 768 -> 64 -> 32 -> 1 with ReLU. The first layer only needs the rows of the (at most
32) pieces on the board, so a forward pass is a handful of row additions, not a 768-wide
matrix product. An exact material count is added to the output as a fixed skip connection,
so the network only has to learn the positional part (without it the search could exploit
small material errors, which showed up as lost games). The output s is in units of 100
centipawns, and the win probability is sigmoid(K * 100 * s) with the same K as the Texel
tuning, so the net, the hand-made evaluator and the game results share one scale.

Training lives in experiments/training/train_value_net.py. Only numpy is needed to play.
"""

from __future__ import annotations

from pathlib import Path

import chess
import numpy as np

N_INPUT = 768
HIDDEN = (64, 32)
CP_PER_UNIT = 100.0
K = 0.00345  # centipawns -> win-probability scale (fitted by Texel tuning)
MODEL_FILE = Path(__file__).resolve().parents[3] / "models" / "value_net.npz"
_LIMIT = 3000


def active_features(board: chess.Board) -> list[int]:
    """Indices of the 768 features that are on, from the side to move's point of view."""
    stm = board.turn
    flip = 0 if stm == chess.WHITE else 56
    out: list[int] = []
    for color, base in ((stm, 0), (not stm, 384)):
        for piece_type in range(1, 7):
            offset = base + (piece_type - 1) * 64
            for square in chess.scan_forward(int(board.pieces_mask(piece_type, color))):
                out.append(offset + (square ^ flip))
    return out


def encode(boards: list[chess.Board]) -> np.ndarray:
    """Dense 0/1 matrix, one row per board (used for training)."""
    x = np.zeros((len(boards), N_INPUT), dtype=np.float32)
    for i, board in enumerate(boards):
        x[i, active_features(board)] = 1.0
    return x


MAX_ACTIVE = 32  # at most 32 pieces stand on a board
_PIECE_UNITS = (1.0, 3.2, 3.3, 5.0, 9.0, 0.0)  # pawn..king in units of 100 cp
MATERIAL = np.array(
    [_PIECE_UNITS[(i % 384) // 64] * (1.0 if i < 384 else -1.0) for i in range(N_INPUT)]
)  # +value for my pieces, -value for theirs: x @ MATERIAL is the material balance


def encode_indices(boards: list[chess.Board]) -> np.ndarray:
    """Compact form for big training sets: one row of active feature indices per board.

    Unused slots hold N_INPUT (an index that `dense` skips), so a row is always MAX_ACTIVE long.
    """
    out = np.full((len(boards), MAX_ACTIVE), N_INPUT, dtype=np.int16)
    for i, board in enumerate(boards):
        active = active_features(board)
        out[i, : len(active)] = active
    return out


def dense(indices: np.ndarray) -> np.ndarray:
    """Turn rows of `encode_indices` into the 0/1 matrix the network takes."""
    x = np.zeros((len(indices), N_INPUT + 1), dtype=np.float32)
    np.put_along_axis(x, indices.astype(np.int64), 1.0, axis=1)
    return x[:, :N_INPUT]


class Network:
    """Plain numpy MLP with hand-written backprop (small enough to read in one go)."""

    def __init__(self, params: dict[str, np.ndarray]) -> None:
        self.p = params

    @staticmethod
    def init(seed: int = 0, hidden: tuple[int, int] = HIDDEN) -> Network:
        rng = np.random.default_rng(seed)
        h1, h2 = hidden
        shapes = {"W1": (N_INPUT, h1), "W2": (h1, h2), "W3": (h2, 1)}
        params: dict[str, np.ndarray] = {}
        for i, (name, shape) in enumerate(shapes.items(), start=1):
            fan_in = 32 if i == 1 else shape[0]  # about 32 inputs are on at a time
            params[name] = rng.normal(0.0, np.sqrt(2.0 / fan_in), shape)
            params[f"b{i}"] = np.zeros(shape[1])
        return Network(params)

    def forward(self, x: np.ndarray, cache: bool = False):  # type: ignore[no-untyped-def]
        p = self.p
        z1 = x @ p["W1"] + p["b1"]
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ p["W2"] + p["b2"]
        a2 = np.maximum(z2, 0.0)
        s = (a2 @ p["W3"] + p["b3"])[:, 0] + x @ MATERIAL
        return (s, (x, z1, a1, z2, a2)) if cache else s

    def loss_and_grads(
        self, x: np.ndarray, target: np.ndarray, weight_decay: float = 0.0
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Mean squared error between predicted win probability and the target probability."""
        p = self.p
        s, (x, z1, a1, z2, a2) = self.forward(x, cache=True)
        c = K * CP_PER_UNIT
        prob = 1.0 / (1.0 + np.exp(-np.clip(c * s, -30, 30)))
        n = len(target)
        loss = float(np.mean((prob - target) ** 2))
        ds = (2.0 * (prob - target) * prob * (1.0 - prob) * c / n)[:, None]
        g: dict[str, np.ndarray] = {}
        g["W3"] = a2.T @ ds
        g["b3"] = ds.sum(0)
        d2 = (ds @ p["W3"].T) * (z2 > 0)
        g["W2"] = a1.T @ d2
        g["b2"] = d2.sum(0)
        d1 = (d2 @ p["W2"].T) * (z1 > 0)
        g["W1"] = x.T @ d1
        g["b1"] = d1.sum(0)
        if weight_decay:
            for name in ("W1", "W2", "W3"):
                g[name] = g[name] + weight_decay * p[name]
        return loss, g

    def save(self, path: Path, info: dict[str, float | int | str] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {f"info_{k}": np.array(v) for k, v in (info or {}).items()}
        arrays: dict[str, np.ndarray] = {**self.p, **extra}
        np.savez(path, **arrays)  # type: ignore[arg-type]

    @staticmethod
    def load(path: Path) -> Network:
        with np.load(path) as data:
            return Network(
                {k: data[k].astype(np.float64) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
            )


class NeuralEvaluator:
    """Centipawns from the side-to-move perspective."""

    def __init__(self, weights_path: str | Path | None = None) -> None:
        path = Path(weights_path) if weights_path else MODEL_FILE
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found; train it with experiments/training/train_value_net.py"
            )
        net = Network.load(path)
        self.w1, self.b1 = net.p["W1"], net.p["b1"]
        self.w2, self.b2 = net.p["W2"], net.p["b2"]
        self.w3, self.b3 = net.p["W3"][:, 0], float(net.p["b3"][0])

    def evaluate(self, board: chess.Board) -> int:
        active = active_features(board)
        a1 = np.maximum(self.w1[active].sum(axis=0) + self.b1, 0.0)
        a2 = np.maximum(a1 @ self.w2 + self.b2, 0.0)
        material = float(MATERIAL[active].sum())
        value = round((float(a2 @ self.w3 + self.b3) + material) * CP_PER_UNIT)
        return max(-_LIMIT, min(_LIMIT, value))
