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

Full checklists and exit criteria: [docs/ROADMAP.md](docs/ROADMAP.md). **Status: Phase 1 complete, Phase 2 in progress** (move ordering, iterative deepening, killers/history and Zobrist hashing done; transposition table next).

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

### Speed and depth per phase (measured by experiments/benchmarks/run_summary.py)

Mean depth reached in 5 s per move over the benchmark positions (range in brackets), and nodes per second.

| Version | Depth @ 5s | Nodes/sec | Elo (+/- error) | Notes |
|---------|-----------|-----------|---------------|-------|
| Phase 1 | 4.8 (4-6) | 20,646 | not measured yet (Phase 8) | Alpha-Beta, material eval |
| Phase 2 (steps 1-4) | 5.8 (5-7) | 12,465 | not measured yet (Phase 8) | ordering, iterative deepening, killers/history |
| Phase 3 | | | | |
| Phase 4 | | | | |
| Phase 5 | | | | |
| Phase 6 | | | | |

## Tech Stack

Python, python-chess, NumPy, PyTorch, Pygame, Matplotlib, pytest, ruff, mypy, cutechess-cli, GitHub Actions. Native core (C++/Rust or Numba) in Phase 5.

`python-chess` handles rules and legality. Search, hashing, evaluation and learning are written from scratch.

## Author

**Sayan Dey** — [GitHub](https://github.com/sayan1929U) · [LinkedIn](https://linkedin.com/in/sayandey1111)

## License

MIT
