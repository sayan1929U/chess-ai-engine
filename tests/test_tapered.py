"""Phase 4: features, tapered evaluation, Texel tuning."""

from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import chess
import pytest

from chess_ai.engine import EVALUATORS, Engine
from chess_ai.evaluation import features
from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.evaluation.tapered import (
    DEFAULT_WEIGHTS,
    TaperedEvaluator,
    TunedEvaluator,
    load_weights,
    terms,
)
from chess_ai.types import SearchConfig

ROOT = Path(__file__).parents[1]
KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
FENS = [
    chess.STARTING_FEN,
    KIWIPETE,
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "8/5k2/8/p1p5/P1P5/8/5K2/8 w - - 0 1",
]


def random_positions(count: int, seed: int = 1) -> list[chess.Board]:
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        board = chess.Board()
        for _ in range(rng.randint(4, 70)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        out.append(board)
    return out


def feat(fen: str, name: str) -> float:
    return features.extract(chess.Board(fen))[features.INDEX[name]]


@pytest.mark.parametrize("board", [chess.Board(f) for f in FENS] + random_positions(25))
def test_mirrored_position_has_the_same_value_and_opposite_features(board: chess.Board) -> None:
    mirror = board.mirror()
    ev = TaperedEvaluator()
    assert ev.evaluate(board) == ev.evaluate(mirror)
    assert [-x for x in features.extract(board)] == features.extract(mirror)


def test_start_position_is_balanced_apart_from_tempo() -> None:
    board = chess.Board()
    vector = features.extract(board)
    for i, name in enumerate(features.NAMES):
        assert vector[i] == (1.0 if name == "tempo" else 0.0), name
    assert TaperedEvaluator().evaluate(board) == DEFAULT_WEIGHTS["tempo"][0]


def test_phase_runs_from_24_to_0() -> None:
    assert terms(chess.Board())[2] == 24
    assert terms(chess.Board("8/5k2/8/p1p5/P1P5/8/5K2/8 w - - 0 1"))[2] == 0
    assert terms(chess.Board("4k3/8/8/8/8/8/8/R3K2R w - - 0 1"))[2] == 4


def test_king_wants_the_corner_with_queens_and_the_centre_without() -> None:
    ev = TaperedEvaluator()
    safe = chess.Board("rnbq1rk1/pppp1ppp/5n2/4p3/8/5N2/PPPPPPPP/RNBQ1RK1 w - - 0 1")
    exposed = chess.Board("rnbq1rk1/pppp1ppp/5n2/4p3/4K3/5N2/PPPPPPPP/RNBQ1R2 w - - 0 1")
    assert ev.evaluate(safe) > ev.evaluate(exposed)
    pawns_corner = chess.Board("4k3/8/8/p6p/P6P/8/8/K7 w - - 0 1")
    pawns_centre = chess.Board("4k3/8/8/p6p/P2K3P/8/8/8 w - - 0 1")
    assert ev.evaluate(pawns_centre) > ev.evaluate(pawns_corner)


def test_pawn_features() -> None:
    assert feat("4k3/8/8/8/8/P7/P7/4K3 w - - 0 1", "doubled_pawn") == 1
    assert feat("4k3/8/8/8/8/8/P1P1P3/4K3 w - - 0 1", "isolated_pawn") == 3
    assert feat("4k3/8/8/8/8/8/PP6/4K3 w - - 0 1", "isolated_pawn") == 0
    passed = "4k3/8/8/4P3/8/8/8/4K3 w - - 0 1"
    assert feat(passed, "passed_pawn") == 1 and feat(passed, "passed_rank") == 3
    blocked = "4k3/4p3/8/4P3/8/8/8/4K3 w - - 0 1"
    assert feat(blocked, "passed_pawn") == 0
    black_passed = "4k3/4p3/8/8/8/8/8/4K3 w - - 0 1"
    assert feat(black_passed, "passed_pawn") == -1


def test_piece_features() -> None:
    assert feat("4k3/8/8/8/8/8/8/2B1KB2 w - - 0 1", "bishop_pair") == 1
    assert feat("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "rook_open_file") == 1
    assert feat("4k3/p7/8/8/8/8/8/R3K3 w - - 0 1", "rook_semi_open_file") == 1
    assert feat("4k3/p7/8/8/8/8/P7/R3K3 w - - 0 1", "rook_open_file") == 0
    assert feat("4k3/R7/8/8/8/8/8/4K3 w - - 0 1", "rook_on_7th") == 1
    assert feat("4k3/8/8/8/8/8/8/4K2R w - - 0 1", "mobility_rook") == 9  # 7 along the rank + 2 up


def test_king_safety_features() -> None:
    castled = "4k3/8/8/3ppp2/8/8/5PPP/6K1 w - - 0 1"
    assert feat(castled, "king_pawn_shield") == 3
    assert feat(castled, "king_open_file") == 0
    stripped = "4k3/8/8/3ppp2/8/8/8/6K1 w - - 0 1"
    assert feat(stripped, "king_open_file") == 3
    attacked = "4k3/8/8/8/8/5n2/8/6K1 w - - 0 1"
    # a count of attacks ON White's king zone: positive here, and its weight is negative
    assert feat(attacked, "king_zone_attacks") > 0


def test_material_only_weights_reproduce_material() -> None:
    zero = dict.fromkeys(features.NAMES, (0.0, 0.0))
    for name in ("pawn", "knight", "bishop", "rook", "queen"):
        zero[name] = DEFAULT_WEIGHTS[name]
    ev = TaperedEvaluator(zero)
    board = chess.Board("4k3/8/8/8/8/8/PP6/R3K3 w - - 0 1")
    # positional tables still apply, so only the sign and rough size can be checked
    assert ev.evaluate(board) > 500
    assert MaterialEvaluator().evaluate(board) == 700


def test_weights_file_roundtrip_and_fallback(tmp_path: Path) -> None:
    assert load_weights(tmp_path / "missing.json") == DEFAULT_WEIGHTS
    path = tmp_path / "w.json"
    path.write_text(
        json.dumps({"info": {}, "weights": {"bishop_pair": [7, 9], "unknown": [1, 1]}}),
        encoding="utf-8",
    )
    weights = load_weights(path)
    assert weights["bishop_pair"] == (7.0, 9.0)
    assert weights["queen"] == DEFAULT_WEIGHTS["queen"] and "unknown" not in weights


def test_shipped_tuned_weights_cover_every_feature() -> None:
    path = ROOT / "src/chess_ai/evaluation/tuned_weights.json"
    if not path.exists():
        pytest.skip("no tuned weights yet")
    data = json.loads(path.read_text(encoding="utf-8-sig"))["weights"]
    assert set(data) == set(features.NAMES)
    assert data["pawn"][0] == 100  # the anchor of the scale


def test_engine_registry_and_search() -> None:
    assert {"tapered", "tuned"} <= set(EVALUATORS)
    board = chess.Board(KIWIPETE)
    for name in ("tapered", "tuned"):
        cfg = SearchConfig(max_depth=2, evaluator=name, use_ordering=True)
        assert Engine(cfg).search(board).best_move in board.legal_moves
    assert isinstance(Engine(SearchConfig(evaluator="tuned")).evaluator, TunedEvaluator)


def test_mate_is_still_found_with_the_new_evaluator() -> None:
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    cfg = SearchConfig(max_depth=3, evaluator="tapered", use_ordering=True)
    assert Engine(cfg).search(board).best_move == chess.Move.from_uci("a1a8")


# ---- Texel tuning (needs numpy) ----


@pytest.fixture(scope="module")
def texel():  # type: ignore[no-untyped-def]
    pytest.importorskip("numpy")
    spec = importlib.util.spec_from_file_location("texel", ROOT / "experiments/tuning/texel.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def labelled(count: int):  # type: ignore[no-untyped-def]
    boards = random_positions(count, seed=7)
    ev = MaterialEvaluator()
    fens, results = [], []
    for b in boards:
        score = ev.evaluate(b.copy()) * (1 if b.turn == chess.WHITE else -1)
        fens.append(b.fen())
        results.append(1.0 if score > 100 else 0.0 if score < -100 else 0.5)
    return fens, results


def test_tuning_lowers_the_loss_and_keeps_the_anchor(texel) -> None:  # type: ignore[no-untyped-def]
    fens, results = labelled(160)
    train = texel.Data(fens[:120], results[:120])
    valid = texel.Data(fens[120:], results[120:])
    w_mg, w_eg = texel.default_vectors()
    k = texel.fit_k(train.scores(w_mg, w_eg), train.y)
    assert 0 < k < 0.05
    before = texel.loss_of(train.scores(w_mg, w_eg), train.y, k)
    t_mg, t_eg, history = texel.tune(train, valid, k, steps=200)
    after = texel.loss_of(train.scores(t_mg, t_eg), train.y, k)
    assert after < before
    assert t_mg[features.INDEX["pawn"]] == 100
    assert history and history[-1][0] == 200


def test_split_by_game_never_shares_a_game(texel) -> None:  # type: ignore[no-untyped-def]
    games = [g for g in range(20) for _ in range(3)]
    fens = [chess.STARTING_FEN] * len(games)
    train, valid = texel.split_by_game(games, [0.5] * len(games), fens, every=5)
    assert len(train) == 48 and len(valid) == 12


def test_written_weights_load_back(texel, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    w_mg, w_eg = texel.default_vectors()
    path = tmp_path / "w.json"
    written = texel.write_weights(path, w_mg + 0.4, w_eg - 0.4, {"positions": 1})
    loaded = load_weights(path)
    assert {k: (float(a), float(b)) for k, (a, b) in written.items()} == loaded
