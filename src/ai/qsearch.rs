use super::*;

#[derive(Clone, Copy, Default)]
pub(super) struct CompactQEntry {
    tag: u64,
    generation: u32,
    score: f32,
}

impl CompactQEntry {
    fn new(key: u64, generation: u32, score: f32, alpha: f32, beta: f32, ply: u16) -> Self {
        let bound = if score >= beta {
            2
        } else if score <= alpha {
            3
        } else {
            1
        };
        Self {
            tag: (key & !3) | bound,
            generation,
            score: score_to_tt(score, ply),
        }
    }

    fn probe(self, key: u64, generation: u32, alpha: f32, beta: f32, ply: u16) -> Option<f32> {
        // In a single-entry set the slot index uniquely determines the two
        // omitted low bits given the high half of the key.
        if self.tag & !3 != key & !3 || generation != self.generation {
            return None;
        }
        let score = score_from_tt(self.score, ply);
        match self.tag & 3 {
            1 => Some(score),
            2 if score >= beta => Some(score),
            3 if score <= alpha => Some(score),
            _ => None,
        }
    }
}

/// Describes why a training qsearch trace stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsearchLeafKind {
    /// A normal stand-pat or no-tactical-move evaluation.
    StaticEvaluation,
    /// A raw evaluation taken at the deterministic qsearch ply cap.
    MaxPlyEvaluation,
    /// A checkmated terminal position. No raw evaluation gradient exists.
    Mate,
    /// A history-dependent repetition score. No raw evaluation gradient exists.
    Repetition,
    /// A fail-hard alpha-beta bound rather than an exact leaf value.
    FailHardBound,
}

/// Training-only qsearch result that retains the exact principal leaf.
///
/// Normal game search continues to expose the historical empty qsearch PV.
#[derive(Clone)]
pub struct QsearchLeafTrace {
    pub score: f32,
    pub pv: Vec<Move>,
    pub leaf: Option<Position>,
    pub kind: QsearchLeafKind,
}

impl QsearchLeafTrace {
    fn evaluated(score: f32, position: &Position, kind: QsearchLeafKind) -> Self {
        Self {
            score,
            pv: Vec::new(),
            leaf: Some(position.clone()),
            kind,
        }
    }

    fn terminal(score: f32, kind: QsearchLeafKind) -> Self {
        Self {
            score,
            pv: Vec::new(),
            leaf: None,
            kind,
        }
    }

    pub fn has_exact_evaluation_leaf(&self) -> bool {
        matches!(
            self.kind,
            QsearchLeafKind::StaticEvaluation | QsearchLeafKind::MaxPlyEvaluation
        ) && self.leaf.is_some()
    }
}

impl<E: Evaluator, const HISTORY_CAPACITY: usize> ShogiAI<E, HISTORY_CAPACITY> {
    pub fn quiescence_search(
        &mut self,
        position: &mut Position,
        alpha: f32,
        beta: f32,
    ) -> Option<(f32, Vec<Move>)> {
        self.quiescence_search_internal(position, alpha, beta, 0, 0, None)
    }

    /// Forces one legal root move and returns the qsearch principal leaf.
    ///
    /// This is a training API. It does not reset counters or game history, and
    /// always restores `position` and the incremental evaluation context.
    pub fn forced_move_qsearch_leaf_trace(
        &mut self,
        position: &mut Position,
        root_move: Move,
    ) -> Option<QsearchLeafTrace> {
        self.forced_move_qsearch_leaf_trace_with_limit(position, root_move, None)
    }

    /// Forces one legal root move and bounds the additional qsearch work.
    ///
    /// `None` preserves the historical unbounded training probe.  A finite
    /// limit is useful for large offline jobs: a pathological tactical root is
    /// skipped rather than allowing one Rayon worker to occupy the run
    /// indefinitely.  The limit is relative to this independent probe, not to
    /// the evaluator's cumulative node counter.
    pub fn forced_move_qsearch_leaf_trace_with_limit(
        &mut self,
        position: &mut Position,
        root_move: Move,
        qsearch_node_limit: Option<u64>,
    ) -> Option<QsearchLeafTrace> {
        if !position.legal_moves().contains(&root_move) {
            return None;
        }
        self.begin_eval_context(position);
        // A preceding bounded alpha-beta search may have left its node/time
        // guard at the cap.  The leaf probe is an explicitly separate,
        // bounded training operation, so it must not inherit that guard.
        let previous_limits = (
            self.start_time,
            self.time_limit,
            self.node_limit,
            self.next_time_check_nodes,
        );
        self.start_time = None;
        self.time_limit = None;
        let node_limit_base = self.nodes_searched;
        self.node_limit = qsearch_node_limit.and_then(|limit| node_limit_base.checked_add(limit));
        self.next_time_check_nodes = 0;
        let moved_by = position.side_to_move();
        self.make_move(position, root_move);
        self.sennichite_detector
            .record_position_after_move(position, moved_by);
        let result = if let Some(score) = self.sennichite_score(position) {
            Some(QsearchLeafTrace::terminal(
                score,
                QsearchLeafKind::Repetition,
            ))
        } else {
            self.quiescence_search_trace_internal(
                position,
                f32::NEG_INFINITY,
                f32::INFINITY,
                1,
                0,
                None,
            )
        };
        self.sennichite_detector.unrecord_last_position();
        self.undo_move(position, root_move);

        (
            self.start_time,
            self.time_limit,
            self.node_limit,
            self.next_time_check_nodes,
        ) = previous_limits;
        result.map(|mut trace| {
            trace.score = -trace.score;
            trace.pv.insert(0, root_move);
            trace
        })
    }

    fn filter_quiescence_moves_from_legal(
        position: &Position,
        mut moves: LegalMoves,
        include_checking_drops: bool,
    ) -> (LegalMoves, usize) {
        let generated = moves.len();
        moves.retain(|m| {
            if let Move::Normal { to, .. } = *m {
                position.piece_at(to).is_some() || position.is_check_move(*m)
            } else {
                include_checking_drops && position.is_check_move(*m)
            }
        });
        (moves, generated)
    }

    fn skip_quiescence_capture(&self, position: &Position, mv: Move) -> bool {
        if self.selective_search {
            return position.capture_exchange_at_least(mv, -100, get_piece_value) == Some(false)
                && !position.is_check_move(mv);
        }
        let gain = self.see(position, mv);
        if gain >= 0 {
            return false;
        }
        #[cfg(feature = "halfkp64")]
        if self.evaluator.allow_quiescence_capture(position, mv, -gain) {
            return false;
        }
        true
    }

    fn obtain_quiescence_moves(
        &self,
        position: &Position,
        precomputed: Option<LegalMoves>,
        _quiescence_ply: u8,
    ) -> (LegalMoves, usize) {
        if self.selective_search && _quiescence_ply >= 1 {
            return position.legal_capture_moves_with_generated_count();
        }
        #[cfg(feature = "halfkp64")]
        let include_checking_drops = self
            .evaluator
            .allow_quiescence_checking_drops(_quiescence_ply);
        #[cfg(not(feature = "halfkp64"))]
        let include_checking_drops = true;

        if let Some(moves) = precomputed {
            return Self::filter_quiescence_moves_from_legal(
                position,
                moves,
                include_checking_drops,
            );
        }
        if self.selective_search {
            return position.legal_tactical_moves_fast(include_checking_drops);
        }
        if !include_checking_drops {
            return Self::filter_quiescence_moves_from_legal(
                position,
                position.legal_moves(),
                false,
            );
        }
        position.legal_quiescence_moves_with_generated_count()
    }

    pub(super) fn quiescence_search_internal(
        &mut self,
        position: &mut Position,
        alpha: f32,
        beta: f32,
        ply_from_root: u16,
        quiescence_ply: u8,
        precomputed_moves: Option<LegalMoves>,
    ) -> Option<(f32, Vec<Move>)> {
        self.quiescence_score(
            position,
            alpha,
            beta,
            ply_from_root,
            quiescence_ply,
            precomputed_moves,
        )
        .map(|score| (score, Vec::new()))
    }

    fn quiescence_score(
        &mut self,
        position: &mut Position,
        alpha: f32,
        beta: f32,
        ply_from_root: u16,
        quiescence_ply: u8,
        precomputed_moves: Option<LegalMoves>,
    ) -> Option<f32> {
        if self.compact_q_table.is_empty() || self.null_search || precomputed_moves.is_some() {
            return self.quiescence_uncached(
                position,
                alpha,
                beta,
                ply_from_root,
                quiescence_ply,
                precomputed_moves,
            );
        }
        // The last square affects the set of allowed recaptures. Match the
        // quiescence ply and whether the move was a check evasion as well.
        let last_square = position
            .last_move()
            .map_or(0, |mv| u64::from(mv.to().index()));
        let was_evasion = u64::from(position.last_move_answered_check());
        let signature = u64::from(quiescence_ply) + 16 * last_square + 2048 * was_evasion;
        let key = self.cache_position_key(position) ^ signature.wrapping_mul(0x9e3779b97f4a7c15);
        let slot = (key ^ (key >> 32)) as usize & (self.compact_q_table.len() - 1);
        let generation = self.search_generation;
        let cached = self.compact_q_table[slot].probe(key, generation, alpha, beta, ply_from_root);
        if let Some(score) =
            cached.filter(|_| !self.sennichite_detector.has_prior_occurrence(position))
        {
            if self.is_time_up() {
                return None;
            }
            self.nodes_searched += 1;
            self.quiescence_nodes_searched += 1;
            return Some(score);
        }
        let score =
            self.quiescence_uncached(position, alpha, beta, ply_from_root, quiescence_ply, None)?;
        if !is_history_dependent_score(score)
            && !self.sennichite_detector.has_prior_occurrence(position)
        {
            self.compact_q_table[slot] =
                CompactQEntry::new(key, generation, score, alpha, beta, ply_from_root);
        }
        Some(score)
    }

    fn quiescence_uncached(
        &mut self,
        position: &mut Position,
        mut alpha: f32,
        beta: f32,
        ply_from_root: u16,
        quiescence_ply: u8,
        precomputed_moves: Option<LegalMoves>,
    ) -> Option<f32> {
        assert!(
            alpha < beta,
            "invalid quiescence window: alpha={alpha}, beta={beta}"
        );
        if self.is_time_up() {
            return None;
        }
        self.nodes_searched += 1;
        self.quiescence_nodes_searched += 1;

        let in_check = position.in_check();
        let stand_pat_score = if in_check {
            None
        } else {
            let score = self.raw_search_evaluation(position);
            if score >= beta {
                return Some(beta);
            }
            alpha = alpha.max(score);
            Some(score)
        };
        let (moves, generated_moves) = if in_check {
            let moves = precomputed_moves.unwrap_or_else(|| position.legal_moves());
            let generated = moves.len();
            (moves, generated)
        } else {
            let (mut moves, mut generated) =
                self.obtain_quiescence_moves(position, precomputed_moves, quiescence_ply);
            // Consider safe quiet promotions on the first two plies. The
            // margin covers the promotion gain plus a positional allowance.
            if self.selective_search
                && quiescence_ply <= 1
                && stand_pat_score.is_some_and(|v| v + 625.0 > alpha)
            {
                let extra = position.quiet_promotions();
                generated += extra.len();
                for mv in extra {
                    if !position.move_exchange_loses(mv, 0, get_piece_value) {
                        moves.push(mv);
                    }
                }
            }
            if self.selective_search && quiescence_ply >= 3 {
                if let Some(last) = position.last_move() {
                    moves.retain(|mv| mv.to() == last.to() || position.is_check_move(*mv));
                }
            }
            (moves, generated)
        };

        self.quiescence_moves_generated += generated_moves as u64;
        self.quiescence_moves_discarded += (generated_moves - moves.len()) as u64;
        if moves.is_empty() {
            if in_check {
                self.quiescence_terminal_mates += 1;
                return Some(mate_loss_score(ply_from_root));
            }
            return stand_pat_score;
        }
        self.quiescence_moves_considered += moves.len() as u64;

        let mut best_score = stand_pat_score.unwrap_or(-f32::INFINITY);
        let score_moves = || {
            moves.iter().map(|&mv| {
                (
                    mv,
                    self.move_ordering.score_move_without_counter(&mv, position),
                )
            })
        };
        let mut local = ArrayVec::<(Move, i32), 32>::new();
        let mut heap;
        let scored_moves: &mut [(Move, i32)] = if moves.len() <= local.capacity() {
            local.extend(score_moves());
            &mut local
        } else {
            heap = score_moves().collect::<Vec<_>>();
            &mut heap
        };
        scored_moves.sort_unstable_by_key(|a| -a.1);

        for &(mv, _) in scored_moves.iter() {
            // Limit costly noncapturing checks only in a narrow window
            // at the entry to quiescence. Never skip a check evasion.
            if self.selective_search
                && !in_check
                && alpha.abs() < SELECTIVE_SCORE_LIMIT
                && beta - alpha <= 1.0
                && quiescence_ply == 0
                && position.piece_at(mv.to()).is_none()
                && !matches!(mv, Move::Normal { promote: true, .. })
                && position.move_exchange_loses(mv, -180, get_piece_value)
            {
                continue;
            }
            if self.selective_search && quiescence_ply >= 1 && alpha.abs() < SELECTIVE_SCORE_LIMIT {
                if let (Some(static_score), Some(victim)) =
                    (stand_pat_score, position.piece_at(mv.to()))
                {
                    let kind = victim.piece_kind();
                    let material =
                        get_piece_value(kind) + get_piece_value(kind.unpromote().unwrap_or(kind));
                    let promotion = if matches!(mv, Move::Normal { promote: true, .. }) {
                        380
                    } else {
                        0
                    };
                    if static_score + (material + promotion + 245) as f32 <= alpha
                        && !position.is_check_move(mv)
                    {
                        self.quiescence_see_skips += 1;
                        continue;
                    }
                }
            }
            if !in_check && self.skip_quiescence_capture(position, mv) {
                self.quiescence_see_skips += 1;
                continue;
            }

            self.quiescence_moves_searched += 1;
            let moved_by = position.side_to_move();
            self.make_move(position, mv);
            self.sennichite_detector
                .record_position_after_move(position, moved_by);
            let score_result = if let Some(score) = self.sennichite_score(position) {
                Some(score)
            } else if quiescence_ply >= MAX_QUIESCENCE_PLY {
                if position.in_check() && !position.has_legal_evasion() {
                    Some(mate_loss_score(ply_from_root.saturating_add(1)))
                } else {
                    Some(self.raw_search_evaluation(position))
                }
            } else {
                self.quiescence_score(
                    position,
                    -beta,
                    -alpha,
                    ply_from_root.saturating_add(1),
                    quiescence_ply.saturating_add(1),
                    None,
                )
            };
            self.sennichite_detector.unrecord_last_position();
            self.undo_move(position, mv);

            let negated_score = -score_result?;
            if negated_score > best_score {
                best_score = negated_score;
            }
            alpha = alpha.max(negated_score);
            if alpha >= beta {
                break;
            }
        }
        Some(best_score)
    }

    fn quiescence_search_trace_internal(
        &mut self,
        position: &mut Position,
        mut alpha: f32,
        beta: f32,
        ply_from_root: u16,
        quiescence_ply: u8,
        precomputed_moves: Option<LegalMoves>,
    ) -> Option<QsearchLeafTrace> {
        assert!(
            alpha < beta,
            "invalid quiescence window: alpha={alpha}, beta={beta}"
        );
        if self.is_time_up() {
            return None;
        }
        self.nodes_searched += 1;
        self.quiescence_nodes_searched += 1;

        let in_check = position.in_check();
        let stand_pat = if in_check {
            None
        } else {
            let score = self.evaluate_position(position);
            if score >= beta {
                return Some(QsearchLeafTrace::terminal(
                    beta,
                    QsearchLeafKind::FailHardBound,
                ));
            }
            alpha = alpha.max(score);
            Some(QsearchLeafTrace::evaluated(
                score,
                position,
                QsearchLeafKind::StaticEvaluation,
            ))
        };
        let (moves, generated_moves) = if in_check {
            let moves = precomputed_moves.unwrap_or_else(|| position.legal_moves());
            let generated = moves.len();
            (moves, generated)
        } else {
            self.obtain_quiescence_moves(position, precomputed_moves, quiescence_ply)
        };

        self.quiescence_moves_generated += generated_moves as u64;
        self.quiescence_moves_discarded += (generated_moves - moves.len()) as u64;
        if moves.is_empty() {
            if in_check {
                self.quiescence_terminal_mates += 1;
                return Some(QsearchLeafTrace::terminal(
                    mate_loss_score(ply_from_root),
                    QsearchLeafKind::Mate,
                ));
            }
            return stand_pat;
        }
        self.quiescence_moves_considered += moves.len() as u64;

        let mut best = stand_pat;
        let mut best_score = best.as_ref().map_or(-f32::INFINITY, |trace| trace.score);
        let mut scored_moves: Vec<(Move, i32)> = moves
            .iter()
            .map(|&mv| {
                (
                    mv,
                    self.move_ordering.score_move_without_counter(&mv, position),
                )
            })
            .collect();
        scored_moves.sort_unstable_by_key(|a| -a.1);

        for (mv, _) in scored_moves {
            if !in_check && self.skip_quiescence_capture(position, mv) {
                self.quiescence_see_skips += 1;
                continue;
            }

            self.quiescence_moves_searched += 1;
            let moved_by = position.side_to_move();
            self.make_move(position, mv);
            self.sennichite_detector
                .record_position_after_move(position, moved_by);
            let score_result = if let Some(score) = self.sennichite_score(position) {
                Some(QsearchLeafTrace::terminal(
                    score,
                    QsearchLeafKind::Repetition,
                ))
            } else if quiescence_ply >= MAX_QUIESCENCE_PLY {
                if position.in_check() && !position.has_legal_evasion() {
                    Some(QsearchLeafTrace::terminal(
                        mate_loss_score(ply_from_root.saturating_add(1)),
                        QsearchLeafKind::Mate,
                    ))
                } else {
                    Some(QsearchLeafTrace::evaluated(
                        self.evaluate_position(position),
                        position,
                        QsearchLeafKind::MaxPlyEvaluation,
                    ))
                }
            } else {
                self.quiescence_search_trace_internal(
                    position,
                    -beta,
                    -alpha,
                    ply_from_root.saturating_add(1),
                    quiescence_ply.saturating_add(1),
                    None,
                )
            };
            self.sennichite_detector.unrecord_last_position();
            self.undo_move(position, mv);

            let mut child = score_result?;
            let negated_score = -child.score;
            if negated_score > best_score {
                best_score = negated_score;
                child.score = negated_score;
                child.pv.insert(0, mv);
                best = Some(child);
            }
            alpha = alpha.max(negated_score);
            if alpha >= beta {
                if let Some(trace) = best.as_mut() {
                    trace.kind = QsearchLeafKind::FailHardBound;
                    trace.leaf = None;
                }
                break;
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::position_from_sfen_or_usi;
    use shogi_core::Color;

    #[derive(Clone, Copy)]
    struct MaxPlyFixtureEvaluator;

    impl Evaluator for MaxPlyFixtureEvaluator {
        fn evaluate(&self, position: &Position) -> f32 {
            if position.side_to_move() == Color::Black {
                0.0
            } else {
                -100.0
            }
        }
    }

    #[test]
    fn disabling_checking_drops_keeps_tactical_board_moves_in_order() {
        let position = position_from_sfen_or_usi("8k/9/9/4p4/4G4/9/9/9/K8 b R 1").unwrap();
        let (full, _) = position.legal_quiescence_moves_with_generated_count();
        assert!(full.iter().any(|mv| mv.from().is_none()));

        let (limited, _) =
            ShogiAI::<MaxPlyFixtureEvaluator, 256>::filter_quiescence_moves_from_legal(
                &position,
                position.legal_moves(),
                false,
            );
        assert!(!limited.is_empty());
        assert!(limited
            .iter()
            .eq(full.iter().filter(|mv| mv.from().is_some())));
    }

    #[test]
    fn qsearch_trace_classifies_the_deterministic_max_ply_leaf() {
        let mut position = position_from_sfen_or_usi("9/9/4k4/4r4/4P4/9/9/9/4K4 b - 1")
            .expect("valid capture fixture");
        let root_sfen = position.to_sfen_owned();
        let mut ai = ShogiAI::<_, 256>::new(MaxPlyFixtureEvaluator);
        ai.begin_eval_context(&position);

        let trace = ai
            .quiescence_search_trace_internal(
                &mut position,
                f32::NEG_INFINITY,
                f32::INFINITY,
                0,
                MAX_QUIESCENCE_PLY,
                None,
            )
            .expect("qsearch");

        assert_eq!(QsearchLeafKind::MaxPlyEvaluation, trace.kind);
        assert!(trace.has_exact_evaluation_leaf());
        assert!(!trace.pv.is_empty());
        assert_eq!(root_sfen, position.to_sfen_owned());
    }
}
