"""Phase 6: board encoding, the numpy value network, and the neural evaluator."""

from __future__ import annotations

import random
from pathlib import Path

import chess
import pytest

np = pytest.importorskip("numpy")

from chess_ai.engine import EVALUATORS, Engine  # noqa: E402
from chess_ai.evaluation import neural  # noqa: E402
from chess_ai.evaluation.neural import (  # noqa: E402
    MODEL_FILE,
    N_INPUT,
    Network,
    NeuralEvaluator,
    active_features,
    dense,
    encode,
    encode_indices,
)
from chess_ai.types import SearchConfig  # noqa: E402

KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"


def random_boards(count: int, seed: int) -> list[chess.Board]:
    rng = random.Random(seed)
    boards = []
    for _ in range(count):
        board = chess.Board()
        for _ in range(rng.randint(0, 90)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        boards.append(board)
    return boards


def test_start_position_encoding() -> None:
    features = active_features(chess.Board())
    assert len(features) == 32 and len(set(features)) == 32
    assert all(0 <= f < N_INPUT for f in features)
    x = encode([chess.Board()])
    assert x.shape == (1, N_INPUT) and x.sum() == 32 and set(np.unique(x)) == {0.0, 1.0}


@pytest.mark.parametrize("board", random_boards(30, 1) + [chess.Board(KIWIPETE)])
def test_encoding_is_the_same_for_a_mirrored_position(board: chess.Board) -> None:
    """Features are 'mine/theirs' from the side to move, so colours do not matter."""
    assert sorted(active_features(board)) == sorted(active_features(board.mirror()))
    assert len(active_features(board)) == len(board.piece_map())


def test_compact_and_dense_encodings_agree() -> None:
    boards = random_boards(20, 2)
    assert np.array_equal(dense(encode_indices(boards)), encode(boards))


def test_forward_shape_and_determinism() -> None:
    net = Network.init(seed=3)
    x = encode(random_boards(7, 4))
    out = net.forward(x)
    assert out.shape == (7,)
    assert np.array_equal(out, Network.init(seed=3).forward(x))
    assert not np.array_equal(out, Network.init(seed=4).forward(x))


def test_backprop_matches_numerical_gradients() -> None:
    rng = np.random.default_rng(0)
    net = Network.init(seed=1, hidden=(5, 4))
    net.p = {k: v.astype(np.float64) for k, v in net.p.items()}
    x = (rng.random((12, N_INPUT)) < 0.04).astype(np.float64)
    target = rng.random(12)
    # large outputs would saturate the sigmoid and hide errors, so scale the weights up a bit
    for name in ("W1", "W2", "W3"):
        net.p[name] *= 4.0
    _, grads = net.loss_and_grads(x, target)
    checked = 0
    for name, flat_positions in (
        ("W3", [0, 1, 2]),
        ("W2", [0, 7, 11]),
        ("b2", [0, 2]),
        ("b1", [1]),
    ):
        for pos in flat_positions:
            array = net.p[name]
            idx = np.unravel_index(pos, array.shape)
            old = array[idx]
            eps = 1e-5
            array[idx] = old + eps
            up, _ = net.loss_and_grads(x, target)
            array[idx] = old - eps
            down, _ = net.loss_and_grads(x, target)
            array[idx] = old
            numeric = (up - down) / (2 * eps)
            assert grads[name][idx] == pytest.approx(numeric, rel=1e-4, abs=1e-9), (name, pos)
            checked += 1
    # first-layer weights: pick entries that are actually on in the batch
    cols = np.nonzero(x)[1]
    for c in cols[:4]:
        old = net.p["W1"][c, 0]
        net.p["W1"][c, 0] = old + 1e-5
        up, _ = net.loss_and_grads(x, target)
        net.p["W1"][c, 0] = old - 1e-5
        down, _ = net.loss_and_grads(x, target)
        net.p["W1"][c, 0] = old
        assert grads["W1"][c, 0] == pytest.approx((up - down) / 2e-5, rel=1e-4, abs=1e-9)
        checked += 1
    assert checked >= 10


def test_a_few_gradient_steps_lower_the_loss() -> None:
    net = Network.init(seed=0, hidden=(8, 4))
    boards = random_boards(80, 6)
    x = encode(boards)
    target = np.array([1.0 if len(b.piece_map()) % 2 else 0.0 for b in boards])
    first, _ = net.loss_and_grads(x, target)
    for _ in range(150):
        _, grads = net.loss_and_grads(x, target)
        for name, g in grads.items():
            net.p[name] -= 0.5 * g
    last, _ = net.loss_and_grads(x, target)
    assert last < first


def test_saved_network_loads_and_evaluates_identically(tmp_path: Path) -> None:
    net = Network.init(seed=5, hidden=(6, 3))
    path = tmp_path / "net.npz"
    net.save(path, {"lambda": 0.3})
    evaluator = NeuralEvaluator(path)
    for board in random_boards(10, 8):
        expected = round(float(net.forward(encode([board]))[0]) * neural.CP_PER_UNIT)
        assert evaluator.evaluate(board) == max(-3000, min(3000, expected))


def test_missing_weights_give_a_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="train_value_net"):
        NeuralEvaluator(tmp_path / "nope.npz")


needs_model = pytest.mark.skipif(not MODEL_FILE.exists(), reason="models/value_net.npz missing")


@needs_model
@pytest.mark.parametrize("board", random_boards(15, 9) + [chess.Board(KIWIPETE)])
def test_trained_evaluator_is_colour_symmetric(board: chess.Board) -> None:
    ev = NeuralEvaluator()
    assert ev.evaluate(board) == ev.evaluate(board.mirror())


@needs_model
def test_trained_evaluator_understands_material() -> None:
    ev = NeuralEvaluator()
    queen_up = chess.Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
    queen_down = chess.Board("4k3/8/8/8/8/8/8/3QK3 b - - 0 1")
    assert ev.evaluate(queen_up) > 300
    assert ev.evaluate(queen_down) < -300
    assert abs(ev.evaluate(chess.Board())) < 150


@needs_model
def test_engine_uses_the_neural_evaluator() -> None:
    assert "neural" in EVALUATORS
    board = chess.Board(KIWIPETE)
    cfg = SearchConfig(max_depth=2, evaluator="neural", use_ordering=True)
    assert Engine(cfg).search(board).best_move in board.legal_moves
    mate = chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    assert Engine(cfg).search(mate).best_move == chess.Move.from_uci("a1a8")
