# Advanced Chess AI Engine

A research-grade chess engine built phase by phase: **adversarial search, search engineering, professional pruning, tuned evaluation, native performance, neural evaluation, self-play RL with MCTS.** Every claim is backed by benchmarks and statistically tested Elo.

> Minimax and Alpha-Beta are classical search, not machine learning. The neural evaluator (Phase 6) and the AlphaZero-style network (Phase 7) are what make this a hybrid AI engine.

## Phases

| Phase | Name | What you build |
|-------|------|----------------|
| 0 | Foundations | Repo, CI, perft tests, theory notes |
| 1 | Core Engine | Minimax, Negamax, Alpha-Beta, material evaluation, CLI |
| 2 | Search Engineering | Iterative deepening, move ordering, Zobrist hashing, transposition table, quiescence |
| 3 | Professional Search | PVS, null-move, LMR, SEE, opening book, tablebases, UCI |
| 4 | Strong Evaluation | Tapered eval, king safety, pawn structure, Texel tuning |
| 5 | Performance | Profiling, native or Numba core, multi-threaded search |
| 6 | Neural Evaluation | PyTorch value net, NNUE-style evaluation |
| 7 | Self-Play RL and MCTS | Policy/value network, PUCT, self-play loop |
| 8 | Testing and Elo | cutechess-cli, SPRT, Elo with confidence intervals |
| 9 | Product and Research | GUI, dashboard, Lichess bot, technical report |

Full checklists and exit criteria: [docs/ROADMAP.md](docs/ROADMAP.md). **Status: Phase 5 complete** (Phase 2: move ordering, iterative deepening, killers/history, Zobrist hashing, transposition table, quiescence, piece-square tables; Phase 3: PVS, null-move pruning, late move reductions, opening book, UCI; Phase 4: tapered evaluation, pawn structure, king safety, Texel tuning; Phase 5: profiling, evaluation speed-ups; Phase 6: neural value network). Phase 8 tools (Elo match runner, SPRT, Elo ladder) are in. Next: self-play demo and GUI.

## Quick Start

```bash
git clone https://github.com/sayan1929U/chess-ai-engine.git
cd chess-ai-engine

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest                             # run the tests
python -m chess_ai.perft --depth 4 # validate move generation
```

Later phases add `python -m chess_ai.interfaces.cli` (play) and `python -m chess_ai.interfaces.uci` (chess GUIs).

## Project Structure

```
chess-ai-engine/
├── README.md, LICENSE, pyproject.toml, requirements.txt, .pre-commit-config.yaml
├── .github/workflows/ci.yml      # lint, type check, tests
│
├── docs/
│   ├── PRD.md  ARCHITECTURE.md  ROADMAP.md  RESEARCH.md  BENCHMARKING.md  TESTING.md
│   ├── notes/                    # phase0.md ... phase9.md: learn / build / exit / your notes
│   ├── report/                   # final technical report
│   └── images/                   # charts, diagrams, demo GIF
│
├── src/chess_ai/
│   ├── perft.py                  # P0  move-generation check (done)
│   ├── types.py                  # P1  SearchConfig, SearchResult, score constants (done)
│   ├── engine.py                 # P1  Engine facade
│   ├── search/                   # minimax, negamax, iterative, ordering, quiescence,
│   │                             #   zobrist, table, pvs, see, smp
│   ├── evaluation/               # base, material, pst, features, tapered, pawn_hash,
│   │                             #   neural, nnue
│   ├── book/                     # opening_book, syzygy
│   ├── learning/                 # encoding, dataset, model, train, policy_value, mcts, selfplay
│   ├── interfaces/               # cli, uci, gui, lichess
│   └── native/                   # P5  Numba or C++/Rust hot paths
│
├── experiments/                  # everything that produces numbers
│   ├── benchmarks/               # positions.json, openings.pgn, suites/,
│   │                             #   run_depth / run_match / run_sprt / run_all
│   ├── tuning/                   # texel.py
│   └── results/                  # CSV, JSON, charts (gitignored)
│
├── tests/                        # one test file per module; unimplemented phases are skipped
├── data/                         # training data (gitignored)
└── models/                       # trained weights (gitignored)
```

Rule of thumb: **`src/` is the engine, `experiments/` is the evidence, `docs/` is the explanation.**

## Documentation

| File | Contents |
|------|----------|
| [docs/ROADMAP.md](docs/ROADMAP.md) | Phase 0 to 9 plan |
| [docs/notes/](docs/notes/) | Per-phase learning guide, checklist and your notes (phase0 to phase9) |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, data flow, interfaces |
| [docs/PRD.md](docs/PRD.md) | Requirements and success metrics |
| [docs/RESEARCH.md](docs/RESEARCH.md) | Theory, experiments, report outline |
| [docs/BENCHMARKING.md](docs/BENCHMARKING.md) | Metrics, SPRT, Elo |
| [docs/TESTING.md](docs/TESTING.md) | Test strategy |

## Results

Node counts below are deterministic (the same on every machine). Speed depends on the machine.

### Phase 1: Minimax vs Alpha-Beta (material evaluation, depth 3)

| Position | Minimax nodes | Alpha-Beta nodes | Reduction |
|----------|---------------|------------------|-----------|
| start | 9,323 | 581 | 16x |
| kiwipete | 99,950 | 11,503 | 8.7x |
| position5 | 63,910 | 10,298 | 6.2x |

Start position at depth 4: 206,604 vs 1,516 nodes (136x). The depth-3 engine beats a random
player 10 games out of 10 (W/D/L 10/0/0) and solves 10/10 tactics puzzles.

### Phase 2, Step 1: move ordering (Alpha-Beta, same scores)

| Depth | Nodes without | Nodes with | Reduction | First-move cutoffs |
|-------|---------------|-----------|-----------|--------------------|
| 3 | 22,709 | 5,055 | 4.5x | 90% |
| 4 | 289,188 | 12,082 | 23.9x | 99% |

### Phase 2, Step 2: iterative deepening (depth 4, total nodes over all iterations)

| Position | Plain | Ordered | Iterative + ordering |
|----------|-------|---------|----------------------|
| start | 1,516 | 1,495 | 2,157 |
| kiwipete | 150,230 | 6,123 | 8,563 |
| position3_endgame | 2,019 | 1,096 | 1,472 |
| position5 | 135,423 | 3,368 | 5,416 |

Same score as fixed depth everywhere. It costs about 1.4x the ordered fixed-depth search and
gives a best move at every depth, so a time limit never leaves the engine empty-handed.

### Phase 2, Step 3: killer moves and history (iterative deepening, depth 5)

| Position | Without | With | Reduction |
|----------|---------|------|-----------|
| start | 23,181 | 17,806 | 1.30x |
| kiwipete | 83,881 | 83,781 | 1.00x |
| position3_endgame | 5,366 | 6,713 | 0.80x |
| position5 | 60,939 | 30,530 | 2.00x |
| **Total** | **173,367** | **138,830** | **1.25x** |

The gain is statistical, not guaranteed per position, and it grows with depth: at depth 6
(start, kiwipete, position5) the total drops from 655,613 to 400,245 nodes (1.64x).

### Phase 2, Step 4: Zobrist hashing (checked against chess.polyglot.zobrist_hash)

| Check | Result |
|-------|--------|
| Full key equals python-chess key, 4,993 positions | 0 mismatches |
| Incremental update equals full recompute, 154,556 moves | 0 mismatches |
| 4,908 distinct positions | 0 collisions |

Speed (microseconds per call): full key 19.6, python-chess full key 12.1, incremental
update 2.2 (about 9x faster than recomputing).

### Phase 2, Step 5: transposition table (iterative deepening, depth 5, same score everywhere)

| Position | Neither | TT only | Killers/history only | Both |
|----------|---------|---------|----------------------|------|
| start | 23,181 | 17,172 | 17,806 | 16,046 |
| kiwipete | 83,881 | 64,869 | 83,781 | 64,769 |
| position3_endgame | 5,366 | 5,079 | 6,713 | 5,188 |
| position5 | 60,939 | 37,882 | 30,530 | 37,858 |
| **Total** | **173,367** | **125,002** | **138,830** | **123,861** |

The table alone saves 1.39x. It overlaps with killers/history (both improve move ordering), so
the two together are not much better than either alone. The gain grows with depth and in endgames
where many move orders reach the same position: position3_endgame at depth 7 drops from 70,638 to
37,783 nodes (1.87x).

### Phase 2, Step 6: quiescence search

Fixes the horizon effect: at depth 1 a plain search plays Qxd5 (winning a pawn, losing the
queen to the recapture); with quiescence it avoids it. All tactics puzzles are still solved.
It buys correctness at the leaves and costs nodes (depth 3): start 1.0x, kiwipete 5.2x,
position3_endgame 1.5x, position5 1.2x.

### Phase 2, Step 7: piece-square tables

Same search for both sides, only the evaluation differs: PST vs material-only over 8 seeded
games (colours alternating, depth 2) finished +5 =2 -1, a 75% score. Small sample, but the
direction is the point: knowing where pieces stand beats counting them.

### Phase 3: PVS, null-move pruning, late move reductions

Added to the Phase 2 search (PST, ordering, killers/history, TT, quiescence), depth 5, nodes:

| Position | Phase 2 | +PVS | +null | +LMR | All three | Reduction |
|----------|---------|------|-------|------|-----------|-----------|
| start | 11,727 | 10,878 | 9,266 | 5,017 | 3,762 | 3.12x |
| kiwipete | 151,718 | 128,858 | 142,533 | 97,722 | 85,709 | 1.77x |
| position3_endgame | 6,565 | 5,847 | 4,077 | 3,775 | 2,456 | 2.67x |
| position5 | 32,498 | 31,608 | 24,318 | 17,263 | 15,316 | 2.12x |
| **total** | 202,508 | 177,191 | 180,194 | 123,777 | 107,243 | **1.89x** |

PVS returns exactly the same score as plain Alpha-Beta; null-move and LMR are approximations,
so the best move was compared instead (it matched in 4 of 4 positions, and all 9 tactics puzzles
are solved). The gain grows with depth (about 2.6x at depth 6). LMR can miss a mate at a fixed
depth, so mate puzzles need one extra ply, which iterative deepening supplies. The engine also
has an opening book (22 lines, 144 positions, plus a Polyglot .bin reader) and speaks UCI, so
it can be loaded into a chess GUI.

### Phase 4: tapered evaluation and Texel tuning

The evaluator blends a middlegame and an endgame score by game phase, and adds 21 features
(material, bishop pair, pawn structure, rook files, king safety, mobility, tempo). Because the
score is a weighted sum of features, the weights were fitted to game results (Texel tuning):
16,210 quiet positions from 702 self-play games, labelled with the game result, validated on
games the tuner never saw. How well each evaluator predicts the result (mean squared error of
the win probability, lower is better; "always 0.5" scores 0.21718):

| Evaluator | Validation loss |
|-----------|-----------------|
| material | 0.09480 |
| piece-square tables (Phase 2) | 0.09275 |
| tapered, hand-set weights | 0.09138 |
| tapered, Texel-tuned | 0.09085 |

Each step helps, but the last one only a little: the data are depth-2 self-play games, so the
labels are noisy. A plain fit with no regularisation gave odd weights (a negative passed-pawn
bonus) and a worse validation score; a ridge penalty towards the starting weights fixed that.
Playing strength, tuned evaluator against the Phase 3 (PST) evaluator with the same search:
at equal depth 3 over 24 games it scored 62% (+12 =6 -6, Elo +89 +/- 144) and the hand-set
version 69% (+13 =7 -4), so the evaluation itself is better. At equal time per move it is not
clearly better: the evaluator is slower (about 7,700 vs 13,000 nodes/sec), so it searches
shallower, and short timed matches came out both above and below 50%. Speed is the job of
Phase 5.

### Phase 5: profiling and speed-ups

Profiling the Phase 4 engine (cProfile, kiwipete, depth 5) showed that about 60% of the time went
into the evaluator: building `piece_map()` and looping over squares asking python-chess who
attacks what. Two changes, neither of which changes a single score:

1. Bitboard versions of the feature extraction and the piece-square sums (`features.extract`,
   `tapered.terms`). The slow versions are kept as `extract_reference` / `terms_reference`, and
   the tests check that both give identical numbers on hundreds of random positions.
2. An evaluation cache keyed by piece layout and side to move (`use_eval_cache`). It hits on
   19-38% of evaluations because iterative deepening revisits the same leaves.

Same search to depth 5 on four positions (identical best move, score and node counts):

| Version | Time per evaluation | Total search time |
|---------|--------------------|-------------------|
| reference (Phase 4) | 118 us | 14.40 s |
| bitboard features | 55 us | 9.36 s |
| plus cache | | 8.57 s (1.68x faster) |

Timed matches at 0.1 s per move cannot show a speed-up of this size with only 20 games (the error
bar is about +/-150 Elo): Phase 5 scored 55% against Phase 3 and 42% against Phase 4. The Elo
effect will be measured properly with many more games in Phase 8. Python is the limit here; a
bigger step would need a native core, which this project leaves as future work.

### Phase 6: neural value network

A small network (768 inputs: which piece of mine/theirs stands on which square, seen from the
side to move; 64 and 32 hidden units; one output) plus an exact material term. It is trained
with hand-written backprop in numpy (checked against numerical gradients in the tests), on the
Texel positions with game results mixed with the classical evaluator's opinion, plus 150,000
unlabelled random-playout positions that only carry the classical opinion. Only numpy is needed
to play. (PyTorch was not available in the build environment, so the same architecture is
implemented directly in numpy; exporting it to PyTorch is straightforward.)

| Evaluator | Validation loss | Time per evaluation |
|-----------|-----------------|---------------------|
| piece-square tables | 0.09275 | 11 us |
| tapered, tuned | 0.09085 | 34 us |
| neural network | 0.09175 | 22 us |

As a predictor of game results the network is about as good as the hand-tuned evaluator and
slightly better than piece-square tables. It is not better, because it was trained to imitate
the tuned evaluator on a small data set; networks like NNUE are trained on hundreds of millions
of positions. In play it is clearly worse: at equal depth 3 over 16 games against the Phase 3
(PST) engine it scored 22% (+2 =3 -11). Its scores differ from the tuned evaluator by about 50
centipawns on a typical position, and a search happily exploits that noise. So the classical
tuned evaluator stays the default; the neural one is available as `evaluator="neural"`.
The honest result of this phase is the pipeline (encoding, training, evaluation, integration)
and the measurement, not a stronger engine.

### Speed and depth per phase (measured by experiments/benchmarks/run_summary.py)

Mean depth reached in 5 s per move over the benchmark positions (range in brackets), and nodes per second.

| Version | Depth @ 5s | Nodes/sec | Elo (+/- error) | Notes |
|---------|-----------|-----------|---------------|-------|
| Phase 1 | 4.8 (4-6) | 20,642 | +0 (+/- 0) | Alpha-Beta, material eval |
| Phase 2 | 5.5 (4-7) | 8,857 | +636 (+/- 196) | ordering, iterative deepening, killers/history, TT, quiescence, PST |
| Phase 3 | 7.2 (4-11) | 11,018 | +665 (+/- 209) | Phase 2 + PVS, null-move pruning, LMR |
| Phase 4 | 7.0 (4-10) | 8,679 | +654 (+/- 220) | Phase 3 + tapered, tuned evaluation |
| Phase 5 | 7.8 (5-11) | 13,740 | +660 (+/- 233) | Phase 4 + faster evaluation, evaluation cache |
| Phase 6 | 7.2 (5-10) | 11,221 | +484 (+/- 247) | Phase 5 search with the neural value network |

Elo is relative to Phase 1 (= 0), chained from 60 games per neighbouring pair at 0.1 s per move (run_ladder.py). The error bars add up along the chain, so only big gaps are meaningful.

| Match | W | D | L | Elo difference |
|-------|---|---|---|----------------|
| p2 vs p1 | 57 | 3 | 0 | +636 (+/- 196) |
| p3 vs p2 | 22 | 21 | 17 | +29 (+/- 71) |
| p4 vs p3 | 18 | 22 | 20 | -12 (+/- 70) |
| p5 vs p4 | 22 | 17 | 21 | +6 (+/- 74) |
| p6 vs p5 | 9 | 14 | 37 | -176 (+/- 83) |

## Docker
```
docker build -t chess-ai-engine .
docker run -i --rm chess-ai-engine
docker run --rm --entrypoint pytest chess-ai-engine -m "not slow"
```
Runs the UCI engine on stdin/stdout, or the test suite inside the container.

## Tech Stack

Python, python-chess, NumPy, PyTorch, Pygame, Matplotlib, pytest, ruff, mypy, cutechess-cli, GitHub Actions. Native core (C++/Rust or Numba) in Phase 5.

`python-chess` handles rules and legality. Search, hashing, evaluation and learning are written from scratch.

## Author

**Sayan Dey** — [GitHub](https://github.com/sayan1929U) · [LinkedIn](https://linkedin.com/in/sayandey1111)

## License

MIT
