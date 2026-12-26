# Advanced Chess AI Engine: technical report

Sayan Dey. Python 3.10+, python-chess for the board and move generation, everything else written
from scratch: search, evaluation, tuning, a neural network in numpy, a UCI interface and a GUI.

## 1. What was built

| Phase | Added | Evidence |
|-------|-------|----------|
| 0-1 | Board wrapper, perft, minimax, Alpha-Beta with mate-distance scoring | perft matches published counts; Alpha-Beta returns the same score as minimax |
| 2 | Move ordering, iterative deepening, killers and history, Zobrist hashing, transposition table, quiescence search, piece-square tables | ordering: 4.5x fewer nodes at depth 3 and 23.9x at depth 4; PST beat material 5 wins to 1 over 8 games |
| 3 | Principal variation search, null-move pruning, late move reductions, opening book, UCI | 1.89x fewer nodes at depth 5 (about 2.6x at depth 6); PVS returns exactly the same score as plain Alpha-Beta |
| 4 | Tapered evaluation, pawn structure, king safety, mobility, Texel tuning | tuned weights predict game results better than hand-set ones on games never used for tuning |
| 5 | Profiling, bitboard feature extraction, evaluation cache | 1.68x faster search with identical node counts, scores and moves |
| 6 | Neural value network (numpy, hand-written backprop) | predicts results about as well as the tuned evaluator, but plays worse |
| 7 | Self-play demo (PGN output) | games parse back and replay legally |
| 8 | Match runner, SPRT, Elo ladder | simulated SPRT error rates close to the nominal 5% |
| 9 | Pygame GUI, charts, this report | GUI logic and drawing are tested without a window |

## 2. Method

Every step shipped with a test and a benchmark gate that exits with an error when a claim does not
hold. Baselines were never changed: each new feature sits behind a flag that defaults to off,
so any version can be rebuilt and compared. Speed-ups are accepted only if node counts, scores and
best moves stay identical (`run_speed.py`). Strength is measured by matches (`run_match.py`),
and close calls are settled with a sequential probability ratio test (`run_sprt.py`).

## 3. Results

Strength ladder (0.1 s per move, 60 games per neighbouring pair, Elo relative to Phase 1; the
error bars add up along the chain):

| Version | Elo | Pair result |
|---------|-----|-------------|
| Phase 1: Alpha-Beta, material | 0 | |
| Phase 2: ordering, iterative deepening, TT, quiescence, PST | +636 | +636 (+/- 196), 57 wins, 3 draws, 0 losses |
| Phase 3: PVS, null-move, LMR | +665 | +29 (+/- 71) |
| Phase 4: tapered, tuned evaluation | +654 | -12 (+/- 70) |
| Phase 5: faster evaluation, cache | +660 | +6 (+/- 74) |
| Phase 6: neural evaluator | +484 | -176 (+/- 83) |

Search speed in a 5 second budget: mean depth 4.8 (Phase 1), 5.5 (Phase 2), 7.5 (Phase 3),
7.0 (Phase 4), 7.5 (Phase 5).

## 4. What worked

* Phase 2 is where the strength is. Ordered moves, a transposition table and quiescence search
  turned a 4.8-ply searcher into one that wins 57 of 60 games against it.
* Testing against an oracle. Zobrist keys are checked against `chess.polyglot`, the fast feature
  extraction against the slow reference, PVS against plain Alpha-Beta, backprop against numerical
  gradients. Most bugs were found this way (for example a colour-indexing mistake in the fast
  king-safety code and a weight-decay setting that stopped the network learning).
* Measuring honestly. Several early claims were corrected by the measurements: the transposition
  table helps by 1.4x rather than being "the biggest gain", and a short timed match first
  suggested the tuned evaluator was weaker, which turned out to be speed, not quality.

## 5. What did not work, and why

* Phases 3 to 5 improve node counts and depth, but the Elo ladder cannot distinguish them from each
  other at 60 games and 0.1 s per move: each pair has an error bar of about 70 Elo, which hides a
  gain of 30. Settling this needs several hundred games per pair (`run_sprt.py`).
* The neural evaluator is not better than the hand-tuned one. It was trained on 16,000 labelled
  positions plus 150,000 unlabelled ones imitating the classical evaluator; real NNUE-style
  networks use hundreds of millions. Its scores differ from the classical ones by about 50
  centipawns on a typical position, the search exploits that noise, and it lost 37 of 60 games
  against Phase 5.
* Python is the speed limit: about 10,000 to 14,000 nodes per second, against millions for a
  compiled engine.

## 6. Limitations

* Strength was measured only against earlier versions of this engine, never against an outside
  engine, so there is no absolute Elo rating. Loading the UCI interface into a GUI that can run a
  rated engine (for example Stockfish with a skill limit) would give one.
* Match results depend on machine speed because games are played with a clock; fixed-depth matches
  are deterministic.
* Opening book of 22 lines; no endgame tablebases.
* The Texel data come from depth-2 self-play of this engine, which biases the tuned weights toward
  its own style.

## 7. Future work

1. A compiled core (C++ or Rust through a Python extension) for roughly a 50x speed-up, which
   would make the pruning gains visible in Elo.
2. A real self-play learning loop: MCTS with a policy and value network, trained on its own games
   and gated by SPRT against the previous version (the match runner and SPRT already exist).
3. Many more training positions for the network, or an incrementally updated first layer as in
   NNUE, so a larger network costs no more per evaluation.
4. Endgame tablebases (Syzygy) and a larger opening book.
5. Playing on lichess as a bot (`interfaces/lichess.py` is a stub).

## 8. Reproducing

```
pip install -e ".[dev]"
python experiments/benchmarks/run_all.py          # lint, types, tests, every phase report
python experiments/benchmarks/run_ladder.py --games 60 --workers 6
python experiments/benchmarks/plot_results.py     # charts for the README (needs matplotlib)
python -m chess_ai.interfaces.gui                 # play against it (needs pygame)
```
