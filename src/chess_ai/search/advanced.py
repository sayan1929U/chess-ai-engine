"""Alpha-Beta with every search feature behind a flag: the engine's real search.

Phase 2, Steps 5 and 6, and Phase 3. See docs/notes/phase2.md and phase3.md.

negamax.py stays the simple baseline (its node counts are the reference for every test).
This class adds, each switchable so ablations are one argument:
  - move ordering with TT move, MVV-LVA, killers and history (always on here)
  - transposition table (Step 5)
  - quiescence search at the leaves (Step 6)
  - principal variation search (Phase 3): search the first move with the full window and every
    other move with a null window (alpha, alpha+1), which is cheaper; if a later move turns out
    better, search it again with the full window. With good ordering this rarely happens.
  - null-move pruning (Phase 3): if passing the turn still scores >= beta after a shallower
    search, the position is so good that the real moves will fail high too: cut off. Skipped
    in check and with only pawns and king (zugzwang makes passing look better than it is).
  - late move reductions (Phase 3): moves tried late in a well-ordered list are probably bad,
    so search them one ply shallower; if one beats alpha anyway, search it again at full depth.
and runs inside iterative deepening so the table and history carry over between depths.

Quiescence: at depth 0 a plain search stops mid-exchange and may think "I just won a pawn"
when the pawn is recaptured next move (the horizon effect). Quiescence keeps searching
captures and promotions until the position is quiet, using the static evaluation as a floor
("stand pat"): the side to move is never forced to capture. In check there is no standing pat,
every evasion is searched.
"""

from __future__ import annotations

import time

import chess

from chess_ai.evaluation.base import Evaluator
from chess_ai.search.heuristics import Heuristics
from chess_ai.search.negamax import CHECK_EVERY, SearchTimeout
from chess_ai.search.ordering import capture_moves, order_moves
from chess_ai.search.table import (
    EXACT,
    LOWER,
    UPPER,
    TranspositionTable,
    score_from_tt,
    score_to_tt,
)
from chess_ai.search.terminal import has_legal_move, is_draw, mated_score
from chess_ai.search.zobrist import null_key, update_key, zobrist_key
from chess_ai.types import INF, MATE_BOUND, SearchResult

MAX_QPLY = 8  # safety cap on quiescence depth
NULL_REDUCTION = 2  # extra plies cut from the null-move search (3 at depth >= 6)
LMR_FROM_INDEX = 3  # moves before this index are never reduced


class AdvancedSearch:
    def __init__(
        self,
        evaluator: Evaluator,
        heuristics: Heuristics | None = None,
        tt: TranspositionTable | None = None,
        quiescence: bool = False,
        exact_tt: bool = False,
        deadline: float | None = None,
        pvs: bool = False,
        null_move: bool = False,
        lmr: bool = False,
    ) -> None:
        self.evaluator = evaluator
        self.heuristics = heuristics
        self.tt = tt
        self.quiescence = quiescence
        self.exact_tt = exact_tt  # only reuse entries of EXACTLY the same depth (test oracle)
        self.deadline = deadline
        self.pvs = pvs
        self.null_move = null_move
        self.lmr = lmr
        self.nodes = 0
        self.qnodes = 0
        self.cutoffs = 0
        self.first_move_cutoffs = 0

    def _tick(self) -> None:
        self.nodes += 1
        if (
            self.deadline is not None
            and self.nodes % CHECK_EVERY == 0
            and time.perf_counter() > self.deadline
        ):
            raise SearchTimeout

    def quiesce(self, board: chess.Board, alpha: int, beta: int, ply: int, qply: int) -> int:
        self._tick()
        self.qnodes += 1
        in_check = board.is_check()
        if not has_legal_move(board):
            return mated_score(ply) if in_check else 0
        if is_draw(board):
            return 0
        if qply >= MAX_QPLY:
            return self.evaluator.evaluate(board)
        if in_check:
            best = -INF
            moves = order_moves(board)
        else:
            best = self.evaluator.evaluate(board)  # stand pat
            if best >= beta:
                return best
            alpha = max(alpha, best)
            moves = capture_moves(board)
        for move in moves:
            board.push(move)
            score = -self.quiesce(board, -beta, -alpha, ply + 1, qply + 1)
            board.pop()
            if score > best:
                best = score
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    def search(
        self,
        board: chess.Board,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        key: int,
        allow_null: bool = True,
    ) -> int:
        if depth <= 0:
            if self.quiescence:
                return self.quiesce(board, alpha, beta, ply, 0)
            self._tick()
            if not has_legal_move(board):
                return mated_score(ply) if board.is_check() else 0
            if is_draw(board):
                return 0
            return self.evaluator.evaluate(board)

        self._tick()
        if not has_legal_move(board):
            return mated_score(ply) if board.is_check() else 0
        if is_draw(board):
            return 0

        alpha_orig = alpha
        tt_move: chess.Move | None = None
        if self.tt is not None:
            entry = self.tt.probe(key)
            if entry is not None:
                tt_move = entry.move
                if entry.depth == depth or (not self.exact_tt and entry.depth > depth):
                    score = score_from_tt(entry.score, ply)
                    if entry.flag == EXACT:
                        return score
                    if entry.flag == LOWER:
                        alpha = max(alpha, score)
                    else:
                        beta = min(beta, score)
                    if alpha >= beta:
                        return score

        in_check = board.is_check()
        if (
            self.null_move
            and allow_null
            and not in_check
            and depth >= 3
            and beta < MATE_BOUND
            and board.occupied_co[board.turn] & ~(board.pawns | board.kings)
        ):
            reduction = NULL_REDUCTION + (1 if depth >= 6 else 0)
            child_key = null_key(key, board) if self.tt is not None else 0
            board.push(chess.Move.null())
            score = -self.search(
                board, depth - 1 - reduction, -beta, -beta + 1, ply + 1, child_key, False
            )
            board.pop()
            if score >= beta:
                return beta if score >= MATE_BOUND else score

        best = -INF
        best_move: chess.Move | None = None
        for index, move in enumerate(order_moves(board, tt_move, self.heuristics, ply)):
            child_key = update_key(key, board, move) if self.tt is not None else 0
            reduce = 0
            if (
                self.lmr
                and index >= LMR_FROM_INDEX
                and depth >= 3
                and not in_check
                and not board.is_capture(move)
                and not move.promotion
                and not board.gives_check(move)
            ):
                reduce = 2 if index >= 8 and depth >= 5 else 1
            board.push(move)
            if index == 0 or (not self.pvs and reduce == 0):
                score = -self.search(board, depth - 1, -beta, -alpha, ply + 1, child_key)
            else:
                # cheap null-window probe: is this move better than what we already have?
                score = -self.search(
                    board, depth - 1 - reduce, -alpha - 1, -alpha, ply + 1, child_key
                )
                if score > alpha and reduce:
                    score = -self.search(board, depth - 1, -alpha - 1, -alpha, ply + 1, child_key)
                if alpha < score < beta:
                    score = -self.search(board, depth - 1, -beta, -alpha, ply + 1, child_key)
            board.pop()
            if score > best:
                best, best_move = score, move
            if best > alpha:
                alpha = best
            if alpha >= beta:
                self.cutoffs += 1
                if index == 0:
                    self.first_move_cutoffs += 1
                if self.heuristics is not None:
                    self.heuristics.record_cutoff(board, move, depth, ply)
                break

        if self.tt is not None:
            flag = UPPER if best <= alpha_orig else LOWER if best >= beta else EXACT
            self.tt.store(
                key, depth, score_to_tt(best, ply), flag, best_move if flag != UPPER else None
            )
        return best

    def root(self, board: chess.Board, depth: int, root_move: chess.Move | None) -> SearchResult:
        start = time.perf_counter()
        moves = order_moves(board, root_move, self.heuristics, 0)
        if not moves:
            score = mated_score(0) if board.is_check() else 0
            return SearchResult(None, score, depth, 1, time.perf_counter() - start)
        key = zobrist_key(board) if self.tt is not None else 0
        best_move = moves[0]
        best = -INF
        alpha, beta = -INF, INF
        base = len(board.move_stack)
        for index, move in enumerate(moves):
            child_key = update_key(key, board, move) if self.tt is not None else 0
            board.push(move)
            try:
                if index == 0 or not self.pvs:
                    score = -self.search(board, depth - 1, -beta, -alpha, 1, child_key)
                else:
                    score = -self.search(board, depth - 1, -alpha - 1, -alpha, 1, child_key)
                    if score > alpha:
                        score = -self.search(board, depth - 1, -beta, -alpha, 1, child_key)
            except SearchTimeout:
                while len(board.move_stack) > base:  # never leave the caller's board mutated
                    board.pop()
                raise
            board.pop()
            if score > best:
                best, best_move = score, move
            alpha = max(alpha, best)
        return SearchResult(
            best_move,
            best,
            depth,
            self.nodes + 1,
            time.perf_counter() - start,
            [best_move],
            self.cutoffs,
            self.first_move_cutoffs,
        )


def advanced_search(
    board: chess.Board,
    max_depth: int,
    evaluator: Evaluator,
    use_heuristics: bool = False,
    tt: TranspositionTable | None = None,
    quiescence: bool = False,
    exact_tt: bool = False,
    iterative: bool = True,
    time_limit: float | None = None,
    pvs: bool = False,
    null_move: bool = False,
    lmr: bool = False,
) -> SearchResult:
    """Search to max_depth (iterative: depths 1..max_depth, keeping the deepest finished one)."""
    if max_depth < 1:
        raise ValueError("depth must be at least 1")
    start = time.perf_counter()
    deadline = None if time_limit is None else start + time_limit
    heuristics = Heuristics() if use_heuristics else None

    result: SearchResult | None = None
    total_nodes = total_cutoffs = total_first = 0
    for depth in range(1 if iterative else max_depth, max_depth + 1):
        searcher = AdvancedSearch(
            evaluator,
            heuristics,
            tt,
            quiescence,
            exact_tt,
            deadline if result is not None else None,  # the first iteration always finishes
            pvs,
            null_move,
            lmr,
        )
        try:
            current = searcher.root(board, depth, result.best_move if result else None)
        except SearchTimeout:
            break
        total_nodes += current.nodes
        total_cutoffs += current.cutoffs
        total_first += current.first_move_cutoffs
        result = current
        if current.best_move is None or current.score > MATE_BOUND:
            break

    assert result is not None
    result.nodes = total_nodes
    result.cutoffs = total_cutoffs
    result.first_move_cutoffs = total_first
    result.time = time.perf_counter() - start
    return result
