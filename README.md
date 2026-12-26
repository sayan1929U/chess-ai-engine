# Advanced Chess AI Engine

A chess engine in Python, built phase by phase and benchmarked at every step: alpha-beta search,
search engineering, pruning, a Texel-tuned evaluation, evaluation speed-ups, and a numpy neural
evaluator. Every claim below comes from a script in `experiments/` that you can re-run.

**Status: all phases complete** (Phase 2: move ordering, iterative deepening, killers/history, Zobrist hashing, transposition table, quiescence, piece-square tables; Phase 3: PVS, null-move pruning, late move reductions, opening book, UCI; Phase 4: tapered evaluation, pawn structure, king safety, Texel tuning; Phase 5: profiling, evaluation speed-ups; Phase 6: neural value network). Phase 7 self-play demo, Phase 8 Elo tools, Phase 9 GUI and report.

![Elo ladder](docs/images/elo_ladder.png)

> Strength was measured against earlier versions of this engine, not against outside engines.
> Most of the gain comes from Phase 2 (move ordering, transposition table, quiescence). The
> later phases improve speed and depth, but their Elo gains are within noise at 60 games per
> pair. The neural evaluator (Phase 6) plays weaker than the tuned one, and the report explains why.

---

## What is built

| Phase | Name | What is in it |
|-------|------|---------------|
| 0 | Foundations | Repo, CI, perft tests, notes |
| 1 | Core engine | Minimax, negamax, alpha-beta, material evaluation, terminal CLI |
| 2 | Search engineering | Move ordering, iterative deepening, killers and history, Zobrist hashing, transposition table, quiescence, piece-square tables |
| 3 | Pruning | PVS, null-move pruning, late move reductions, opening book, UCI interface |
| 4 | Evaluation | Tapered evaluation with 21 features (pawn structure, king safety, mobility), Texel tuning |
| 5 | Speed | Bitboard feature extraction, evaluation cache (1.68x faster, identical results) |
| 6 | Neural evaluation | numpy value network (768-64-32-1) with hand-written backprop |
| 7 | Self-play | Self-play game generator that writes PGN (small demo) |
| 8 | Measurement | Elo with error bars, SPRT, Elo ladder, parallel match runner |
| 9 | Product | pygame GUI, charts, technical report, Docker |

**Not built:** Lazy SMP, Syzygy tablebases, SEE, aspiration windows, incremental NNUE, MCTS and
reinforcement learning, a Lichess bot, a native (C++/Rust) core. Some files for these exist as
empty placeholders. They are listed as future work in the report.

Docs: [docs/](docs/) has the roadmap, architecture notes and the report in
[docs/report/REPORT.md](docs/report/REPORT.md).

## Quick start

```bash
git clone https://github.com/sayan1929U/chess-ai-engine.git
cd chess-ai-engine

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m chess_ai.interfaces.cli --depth 4      # play in the terminal
python -m chess_ai.interfaces.uci                # UCI engine for any chess GUI
```

Graphical board (needs `pip install pygame`):

```bash
python -m chess_ai.interfaces.gui                          # you play White, 1 s per move
python -m chess_ai.interfaces.gui --color black --movetime 3 --evaluator tuned
```

Click a piece, then a square. Keys: N new game, U undo, F flip board, C change colour, Esc quit.

### Docker

```bash
docker build -t chess-ai-engine .
docker run -i --rm chess-ai-engine                                   # UCI engine on stdin/stdout
docker run --rm --entrypoint pytest chess-ai-engine -m "not slow"   # run the tests
```

## Usage

```python
import chess
from chess_ai.engine import Engine
from chess_ai.interfaces.uci import default_config

engine = Engine(default_config())      # the strongest settings (tuned evaluator, all pruning)
result = engine.search(chess.Board())
print(result.best_move, result.score, result.depth, result.nodes, result.pv)
```

### Configuration (`SearchConfig`)

Every optimisation has its own flag, so you can switch each one off and measure the difference.

| Option | Default | Description |
|--------|---------|-------------|
| `max_depth` | 4 | Maximum search depth |
| `time_limit` | None | Seconds per move |
| `evaluator` | `"material"` | `"material"`, `"pst"`, `"tapered"`, `"tuned"`, `"neural"` (needs numpy) |
| `search` | `"negamax"` | `"minimax"` or `"negamax"` |
| `use_tt`, `tt_size_mb` | False, 64 | Transposition table |
| `use_ordering`, `use_heuristics` | False | Move ordering, killers and history |
| `use_iterative_deepening` | False | Iterative deepening with a time limit |
| `use_quiescence` | False | Quiescence search |
| `use_pvs`, `use_null_move`, `use_lmr` | False | Phase 3 pruning |
| `use_book` | False | Opening book |
| `use_eval_cache` | False | Evaluation cache |

## Experiments

```bash
python experiments/benchmarks/run_phase5.py          # one report per phase (run_phase2 ... run_phase6)
python experiments/benchmarks/run_ladder.py          # Elo ladder, every version against the previous
python experiments/benchmarks/run_sprt.py --help     # SPRT between two versions
python experiments/benchmarks/plot_results.py        # charts in docs/images/
python experiments/selfplay.py --help                # self-play games as PGN
python experiments/benchmarks/run_all.py --quick     # the whole release check
pytest -m "not slow"                                 # tests
```

## Project structure

```
chess-ai-engine/
├── src/chess_ai/
│   ├── engine.py            # Engine API: config in, SearchResult out
│   ├── types.py             # SearchConfig, SearchResult
│   ├── search/              # minimax, negamax, iterative deepening, ordering, quiescence,
│   │                        # PVS / null-move / LMR (advanced.py), Zobrist, transposition table
│   ├── evaluation/          # material, PST, tapered, tuned weights, cache, neural
│   ├── book/                # opening book (Polyglot)
│   └── interfaces/          # cli, uci, game logic, pygame gui
├── experiments/
│   ├── benchmarks/          # phase reports, Elo / SPRT / ladder, charts
│   ├── tuning/              # Texel data generation and tuning
│   ├── training/            # neural network training
│   └── selfplay.py          # self-play PGN demo
├── models/                  # trained value network
├── data/                    # tuning positions
├── tests/                   # pytest suites
├── docs/                    # notes, report, images
├── Dockerfile
└── pyproject.toml
```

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

### Play it, plug it into a GUI, watch it play itself

```
pip install pygame
python -m chess_ai.interfaces.gui                    # play against the engine (you are White)
python -m chess_ai.interfaces.gui --color black --movetime 3
python -m chess_ai.interfaces.uci                    # UCI engine for Arena / Cute Chess
python experiments/selfplay.py --games 6             # engine plays itself, games saved as PGN
```

The GUI shows an evaluation bar, the engine's depth, node count and expected line, and the move
list. Click a piece, then a highlighted square. Keys: N new game, U take back, F flip, C change
colour.

### What worked, what did not, what is next

Phase 2 (ordering, iterative deepening, transposition table, quiescence, piece-square tables)
is where the strength is: it beat the Phase 1 engine 57 games to 0. Phases 3 to 5 cut nodes and
raise search depth, but at 60 games per pair the Elo ladder cannot tell them apart; the neural
evaluator of Phase 6 is measurably weaker (-176 Elo, +/- 83). Strength was measured only against
earlier versions of this engine. The full write-up, including limitations and future work (a
compiled core, an MCTS self-play loop, more training data, tablebases), is in
[docs/report/REPORT.md](docs/report/REPORT.md). Charts:
`python experiments/benchmarks/plot_results.py` writes `docs/images/elo_ladder.png` and
`docs/images/eval_quality.png`.

![Evaluator quality](docs/images/eval_quality.png)
![Elo ladder](docs/images/elo_ladder.png)

### Speed and depth per phase (measured by experiments/benchmarks/run_summary.py)

Mean depth reached in 5 s per move over the benchmark positions (range in brackets), and nodes per second.

| Version | Depth @ 5s | Nodes/sec | Elo (+/- error) | Notes |
|---------|-----------|-----------|---------------|-------|
| Phase 1 | 4.8 (4-6) | 20,657 | +0 (+/- 0) | Alpha-Beta, material eval |
| Phase 2 | 5.5 (4-7) | 8,883 | +636 (+/- 196) | ordering, iterative deepening, killers/history, TT, quiescence, PST |
| Phase 3 | 7.5 (5-11) | 12,956 | +665 (+/- 209) | Phase 2 + PVS, null-move pruning, LMR |
| Phase 4 | 6.8 (4-10) | 7,774 | +654 (+/- 220) | Phase 3 + tapered, tuned evaluation |
| Phase 5 | 7.5 (5-10) | 12,180 | +660 (+/- 233) | Phase 4 + faster evaluation, evaluation cache |
| Phase 6 | 7.2 (5-10) | 11,234 | +484 (+/- 247) | Phase 5 search with the neural value network |

Elo is relative to Phase 1 (= 0), chained from 60 games per neighbouring pair at 0.1 s per move (run_ladder.py). The error bars add up along the chain, so only big gaps are meaningful.

| Match | W | D | L | Elo difference |
|-------|---|---|---|----------------|
| p2 vs p1 | 57 | 3 | 0 | +636 (+/- 196) |
| p3 vs p2 | 22 | 21 | 17 | +29 (+/- 71) |
| p4 vs p3 | 18 | 22 | 20 | -12 (+/- 70) |
| p5 vs p4 | 22 | 17 | 21 | +6 (+/- 74) |
| p6 vs p5 | 9 | 14 | 37 | -176 (+/- 83) |

## Tech Stack

Python 3.10+, python-chess (rules and move generation), numpy (neural evaluator), pygame (GUI),
matplotlib (charts), pytest, ruff, mypy, GitHub Actions, Docker. Search, hashing, evaluation,
tuning, the neural network and the Elo tools are implemented in this repo.

## Author

**Sayan Dey** - [GitHub](https://github.com/sayan1929U) | [LinkedIn](https://linkedin.com/in/sayandey1111)

## License

MIT
