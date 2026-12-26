use super::*;

const NULL_MOVE_HASH_SALT: u64 = 0xCF4D_CE35_ADA7_6C59;
struct MoveSort {
    killer_index: usize,
    tt_best_move: Option<Move>,
}

struct SelectiveChild {
    depth: u8,
    child_depth: u8,
    quiet: bool,
    capture_reduction: u8,
    index: usize,
    pv_node: bool,
    child_extension_budget: u8,
    child_ply: u16,
    child_precomputed_moves: Option<LegalMoves>,
}

// Use the learned preference only for allocating search depth, never
// to score a position. The order from the hash table and histories is retained.
#[derive(Default)]
struct QuietPreferences {
    protected: [Option<Move>; 3],
    reduced: [Option<Move>; 16],
}

impl QuietPreferences {
    // Keep the temporary list out of the recursive alpha-beta stack frames.
    #[inline(never)]
    fn collect(position: &Position, moves: &[(Move, i32, bool)]) -> Self {
        static PARAMS: &[u8; 44000] = include_bytes!("quiet.bin");
        let mut values = ArrayVec::<(Move, i16), 593>::new();
        let mut maximum = i16::MIN;
        for &(mv, _, check) in moves {
            if check
                || position.piece_at(mv.to()).is_some()
                || matches!(mv, Move::Normal { promote: true, .. })
            {
                continue;
            }
            // Each of the 15 terms is a signed byte in units of 1/32 logit.
            let value = position
                .quiet_patterns(mv)
                .iter()
                .map(|&i| i16::from(PARAMS[usize::from(i)] as i8))
                .sum();
            maximum = maximum.max(value);
            values.push((mv, value));
        }
        let mut result = Self::default();
        let mut strong = result.protected.iter_mut();
        let mut weak = result.reduced.iter_mut();
        for (mv, value) in values {
            match maximum - value {
                0..=24 => {
                    if let Some(slot) = strong.next() {
                        *slot = Some(mv)
                    }
                }
                116.. => {
                    if let Some(slot) = weak.next() {
                        *slot = Some(mv)
                    }
                }
                _ => {}
            }
        }
        result
    }
}

impl<E: Evaluator, const HISTORY_CAPACITY: usize> ShogiAI<E, HISTORY_CAPACITY> {
    /// Runs one direct alpha-beta query with a deterministic total-node cap.
    ///
    /// Unlike [`Self::search`], this does not clear the caller-provided game
    /// history. An interrupted result must not be used as a teacher score.
    pub fn alpha_beta_search_with_max_nodes(
        &mut self,
        position: &mut Position,
        depth: u8,
        alpha: f32,
        beta: f32,
        max_nodes: u64,
    ) -> (Option<(f32, Vec<Move>)>, SearchStats, bool) {
        assert!(max_nodes > 0, "max_nodes must be positive");
        self.start_time = None;
        self.time_limit = None;
        self.node_limit = Some(max_nodes);
        self.next_time_check_nodes = 0;
        self.nodes_searched = 0;
        self.quiescence_nodes_searched = 0;
        self.eval_context = None;
        let result = self.alpha_beta_search(position, depth, alpha, beta);
        let stats = self.search_stats();
        let resource_limited = result.is_none() && stats.nodes >= max_nodes;
        self.node_limit = None;
        (result, stats, resource_limited)
    }

    pub fn alpha_beta_search(
        &mut self,
        position: &mut Position,
        depth: u8,
        alpha: f32,
        beta: f32,
    ) -> Option<(f32, Vec<Move>)> {
        if self.eval_context.is_none() {
            self.begin_eval_context(position);
        }
        self.alpha_beta_search_internal(position, depth, alpha, beta, 1, 0, None)
    }

    pub(super) fn search_root_child(
        &mut self,
        position: &mut Position,
        depth: u8,
        alpha: f32,
        beta: f32,
    ) -> Option<(f32, Vec<Move>)> {
        self.alpha_beta_search_internal(position, depth, alpha, beta, 1, 1, None)
    }

    fn alpha_beta_search_internal(
        &mut self,
        position: &mut Position,
        depth: u8,
        mut alpha: f32,
        mut beta: f32,
        check_evasion_extension_budget: u8,
        ply_from_root: u16,
        precomputed_moves: Option<LegalMoves>,
    ) -> Option<(f32, Vec<Move>)> {
        assert!(
            alpha < beta,
            "invalid alpha-beta window: alpha={alpha}, beta={beta}"
        );
        if self.is_time_up() {
            return None;
        }
        if depth == 0 {
            return self.quiescence_search_internal(
                position,
                alpha,
                beta,
                ply_from_root,
                0,
                precomputed_moves,
            );
        }
        self.nodes_searched += 1;

        // Hypothetical passes have a separate table namespace.
        let hash = self.cache_position_key(position)
            ^ if self.null_search {
                NULL_MOVE_HASH_SALT
            } else {
                0
            };
        let tt_entry = self.transposition_table.get(hash);
        let tt_best_move = tt_entry.and_then(|entry| entry.best_move);
        let pv_node = beta - alpha > 1.0;
        if let Some(entry) = tt_entry {
            if entry.depth >= depth && self.table_entry_reusable(entry, position) {
                let tt_score = score_from_tt(entry.score, ply_from_root);
                let cutoff = match entry.node_type {
                    NodeType::Exact => true,
                    NodeType::LowerBound if self.selective_search => tt_score >= beta,
                    NodeType::UpperBound if self.selective_search => tt_score <= alpha,
                    NodeType::LowerBound => {
                        alpha = alpha.max(tt_score);
                        alpha >= beta
                    }
                    NodeType::UpperBound => {
                        beta = beta.min(tt_score);
                        alpha >= beta
                    }
                };
                if cutoff {
                    let pv = if pv_node || !self.selective_search {
                        entry.best_move.map_or(Vec::new(), |m| vec![m])
                    } else {
                        Vec::new()
                    };
                    return Some((tt_score, pv));
                }
            }
        }

        let in_check = position.in_check();
        // With no move from a previous iteration, spend one ply less
        // inside the tree. Keep the full depth for evasions and passes.
        let depth = if self.selective_search
            && (depth >= 4 || (depth == 3 && !pv_node))
            && tt_best_move.is_none()
            && !in_check
            && !self.null_search
            && ply_from_root >= 2
        {
            depth - 1
        } else {
            depth
        };
        let prune = self.selective_search
            && ply_from_root > 0
            && !pv_node
            && !in_check
            && alpha.abs().max(beta.abs()) < SELECTIVE_SCORE_LIMIT;
        let static_score = prune.then(|| self.raw_search_evaluation(position));
        if let Some(static_score) = static_score {
            if depth <= 7 && static_score >= beta + 64.0 * f32::from(depth) {
                return Some(((static_score + beta) * 0.5, Vec::new()));
            }
            // Give the opponent a hypothetical move to challenge a static
            // advantage. Use the resulting bound only at this node.
            if !self.null_search && depth >= 3 && static_score >= beta {
                let reduction =
                    2 + depth / 4 + u8::from(static_score >= beta + 250.0) + u8::from(depth >= 5);
                position.do_null_move();
                self.null_search = true;
                let null_result = self.alpha_beta_search_internal(
                    position,
                    (depth - 1).saturating_sub(reduction),
                    -beta,
                    -alpha,
                    0,
                    ply_from_root.saturating_add(1),
                    None,
                );
                self.null_search = false;
                position.undo_null_move();
                let (null_score, _) = null_result?;
                if -null_score >= beta && null_score.abs() < SELECTIVE_SCORE_LIMIT {
                    return Some((beta, Vec::new()));
                }
            }
        }

        if depth >= 5 && !self.null_search {
            if let Some(eval) = static_score.filter(|eval| *eval > beta - 165.0) {
                let cutoff = beta + 125.0;
                let (moves, _) = position.legal_capture_moves_with_generated_count();
                let mut plausible = moves
                    .iter()
                    .copied()
                    .filter_map(|mv| {
                        let victim = position.piece_at(mv.to())?;
                        let value = get_piece_value(victim.piece_kind());
                        (value >= 300 && eval + f32::from(value as i16) > cutoff)
                            .then_some((mv, value))
                    })
                    .collect::<Vec<_>>();
                plausible.sort_unstable_by_key(|&(_, value)| -value);
                for (mv, _) in plausible.into_iter().take(2) {
                    if position.capture_exchange_at_least(mv, 40, get_piece_value) != Some(true) {
                        continue;
                    }
                    let moved_by = position.side_to_move();
                    self.make_move(position, mv);
                    self.sennichite_detector
                        .record_position_after_move(position, moved_by);
                    let trial = if let Some(score) = self.sennichite_score(position) {
                        Some((score, Vec::new()))
                    } else {
                        self.quiescence_search_internal(
                            position,
                            -cutoff,
                            -cutoff + 1.0,
                            ply_from_root + 1,
                            0,
                            None,
                        )
                    };
                    let verified = match trial {
                        Some((score, _)) if -score >= cutoff => self.alpha_beta_search_internal(
                            position,
                            depth - 4,
                            -cutoff,
                            -cutoff + 1.0,
                            0,
                            ply_from_root + 1,
                            None,
                        ),
                        Some(result) => Some(result),
                        None => None,
                    };
                    self.sennichite_detector.unrecord_last_position();
                    self.undo_move(position, mv);
                    let (score, _) = verified?;
                    if -score >= cutoff && score.abs() < SELECTIVE_SCORE_LIMIT {
                        self.save_table_entry(
                            hash,
                            -score,
                            ply_from_root,
                            depth - 3,
                            NodeType::LowerBound,
                            Some(mv),
                        );
                        return Some((-score, Vec::new()));
                    }
                }
            }
        }

        // Only a recent exact score or lower bound can justify an
        // extension. Limit extensions along one path, including evasions.
        let singular = if self.selective_search
            && depth >= 5
            && self.singular_used < 5
            && !self.null_search
            && ply_from_root >= 1
        {
            tt_entry.filter(|e| {
                e.node_type != NodeType::UpperBound
                    && e.best_move.is_some()
                    && e.depth >= depth - 2
                    && e.score.abs() < SELECTIVE_SCORE_LIMIT
                    && self.table_entry_reusable(*e, position)
            })
        } else {
            None
        };
        // Defer the table move if we need to compare its alternatives.
        let mut searched_table_move = None;
        if self.selective_search && !pv_node && !in_check && depth >= 2 && singular.is_none() {
            let legal = |mv| position.is_legal_out_of_check_move(mv);
            let best_table = tt_best_move.filter(|&mv| legal(mv));
            let candidate = if best_table.is_none() && depth >= 3 {
                self.killer_moves
                    .get(usize::from(ply_from_root))
                    .and_then(|killers| killers.iter().flatten().copied().find(|&mv| legal(mv)))
                    .or_else(|| {
                        let (moves, _) = position.legal_capture_moves_with_generated_count();
                        moves
                            .iter()
                            .copied()
                            .filter(|&mv| {
                                position.capture_exchange_at_least(mv, 200, get_piece_value)
                                    == Some(true)
                            })
                            .max_by_key(|&mv| self.search_ordering_score(position, mv))
                    })
            } else {
                best_table
            };
            if let Some(mv) = candidate {
                let gives_check = position.is_check_move(mv);
                if !gives_check {
                    let quiet = position.piece_at(mv.to()).is_none()
                        && !matches!(mv, Move::Normal { promote: true, .. });
                    let moved_by = position.side_to_move();
                    self.make_move(position, mv);
                    self.sennichite_detector
                        .record_position_after_move(position, moved_by);
                    let result = if let Some(score) = self.sennichite_score(position) {
                        Some((score, Vec::new()))
                    } else {
                        self.alpha_beta_search_internal(
                            position,
                            depth - 1,
                            -beta,
                            -alpha,
                            check_evasion_extension_budget,
                            ply_from_root + 1,
                            None,
                        )
                    };
                    self.sennichite_detector.unrecord_last_position();
                    self.undo_move(position, mv);
                    let (score, pv) = result?;
                    if -score >= beta {
                        if quiet {
                            self.update_quiet_cutoff(
                                mv,
                                position,
                                depth,
                                usize::from(ply_from_root),
                                &[],
                            );
                        }
                        self.save_table_entry(
                            hash,
                            -score,
                            ply_from_root,
                            depth,
                            NodeType::LowerBound,
                            Some(mv),
                        );
                        return Some((-score, pv));
                    }
                    searched_table_move = Some((mv, score, pv));
                }
            }
        }

        let use_continuation = self.selective_search;
        let killer_index = if use_continuation {
            usize::from(ply_from_root)
        } else {
            usize::from(depth)
        };
        let moves = precomputed_moves.unwrap_or_else(|| position.legal_moves());
        if moves.is_empty() {
            return Some((mate_loss_score(ply_from_root), Vec::new()));
        }
        let ordering = MoveSort {
            killer_index,
            tt_best_move,
        };
        let sorted_moves = self.order_node_moves(position, &moves, &ordering);
        let preferences = (self.selective_search && !in_check && !self.null_search && depth >= 3)
            .then(|| QuietPreferences::collect(position, &sorted_moves));
        let extend = if let Some(entry) = singular {
            self.table_move_is_singular(position, &sorted_moves, entry, depth, ply_from_root)?
        } else {
            false
        };
        let mut best_score = -f32::INFINITY;
        let mut best_move = None;
        let mut best_pv = Vec::new();
        let keep_pv = pv_node || !self.selective_search;
        let mut node_type = NodeType::UpperBound;
        let mut previous_quiet_moves = ArrayVec::<Move, 24>::new();
        let mut quiet_seen = 0usize;
        for (index, (mv, hist, gives_check)) in sorted_moves.into_iter().enumerate() {
            let quiet = !in_check
                && !matches!(mv, Move::Normal { promote: true, .. })
                && position.piece_at(mv.to()).is_none()
                && !gives_check;
            quiet_seen += usize::from(quiet);
            let pruning_index = if quiet {
                quiet_seen.saturating_sub(1)
            } else {
                index
            };
            let protected = Some(mv) == tt_best_move
                || self
                    .killer_moves
                    .get(killer_index)
                    .is_some_and(|killers| killers.contains(&Some(mv)));
            let promising = quiet
                && preferences
                    .as_ref()
                    .is_some_and(|p| p.protected.contains(&Some(mv)));
            let unlikely = quiet
                && hist < 1800
                && preferences
                    .as_ref()
                    .is_some_and(|p| p.reduced.contains(&Some(mv)));
            // Narrow-window nodes only. Keep at least one move and
            // preserve table moves, killers, checks and possible escapes.
            let tactical = position.piece_at(mv.to()).is_some()
                || matches!(mv, Move::Normal { promote: true, .. });
            if prune
                && !protected
                && index > 0
                && !gives_check
                && best_score > -SELECTIVE_SCORE_LIMIT
            {
                if quiet
                    && !promising
                    && depth <= 6
                    && (pruning_index >= 2 + usize::from(depth).pow(2)
                        || static_score.unwrap() + 100.0 + 80.0 * f32::from(depth) < alpha)
                {
                    continue;
                }
                if depth <= 5
                    && position.move_exchange_loses(mv, -90 * i32::from(depth), get_piece_value)
                {
                    continue;
                }
            }
            // Later captures, promotions or quiet checks may be tried at
            // reduced depth. Verify at full depth when the probe improves
            // alpha. Checking captures and checking promotions stay full.
            let reduce_exchange = prune
                && !self.null_search
                && !protected
                && index > 0
                && depth >= 2
                && best_score > -SELECTIVE_SCORE_LIMIT
                && (gives_check != tactical)
                && position.move_exchange_loses(mv, -499, get_piece_value);
            let mut capture_reduction = u8::from(reduce_exchange);
            if prune
                && index >= 3
                && !protected
                && depth >= 3
                && best_score > -SELECTIVE_SCORE_LIMIT
                && (tactical != gives_check)
            {
                capture_reduction = 1 + u8::from(reduce_exchange && depth >= 4);
            }
            let extension = extend && Some(mv) == tt_best_move;
            let search_result = if searched_table_move
                .as_ref()
                .is_some_and(|entry| entry.0 == mv)
            {
                searched_table_move.take().map(|(_, score, pv)| (score, pv))
            } else {
                let moved_by = position.side_to_move();
                self.make_move_with_check(position, mv, gives_check);
                self.sennichite_detector
                    .record_position_after_move(position, moved_by);
                let result = if let Some(score) = self.sennichite_score(position) {
                    Some((score, Vec::new()))
                } else {
                    let mut child_depth = depth - 1 + u8::from(extension);
                    let mut child_extension_budget = check_evasion_extension_budget;
                    let mut child_precomputed_moves = None;
                    if depth == 1 && check_evasion_extension_budget > 0 && position.in_check() {
                        let child_moves = position.legal_moves();
                        if child_moves.len() <= CHECK_EVASION_EXTENSION_MAX_REPLIES {
                            child_depth = depth;
                            child_extension_budget -= 1;
                            self.check_evasion_extensions += 1;
                        }
                        child_precomputed_moves = Some(child_moves);
                    }
                    let child_ply = ply_from_root.saturating_add(1);
                    if self.selective_search {
                        self.singular_used += u8::from(extension);
                        let reply = self.search_selective_child(
                            position,
                            SelectiveChild {
                                depth,
                                child_depth,
                                quiet: quiet && !protected && hist < 3200 && !promising,
                                capture_reduction,
                                index: if quiet {
                                    if unlikely {
                                        index.max(11)
                                    } else if hist < -1000 {
                                        index.max(5)
                                    } else {
                                        index.min(pruning_index + 3)
                                    }
                                } else {
                                    index
                                },
                                pv_node,
                                child_extension_budget,
                                child_ply,
                                child_precomputed_moves,
                            },
                            alpha,
                            beta,
                        );
                        self.singular_used -= u8::from(extension);
                        reply
                    } else {
                        self.alpha_beta_search_internal(
                            position,
                            child_depth,
                            -beta,
                            -alpha,
                            child_extension_budget,
                            child_ply,
                            child_precomputed_moves,
                        )
                    }
                };
                self.sennichite_detector.unrecord_last_position();
                self.undo_move(position, mv);
                result
            };

            if let Some((score, pv)) = search_result {
                let current_score = -score;
                if current_score > best_score {
                    best_score = current_score;
                    best_move = Some(mv);
                    if keep_pv {
                        best_pv = pv;
                    }
                }
                if best_score > alpha {
                    alpha = best_score;
                    node_type = NodeType::Exact;
                }
                if alpha >= beta {
                    if use_continuation {
                        if quiet {
                            self.update_quiet_cutoff(
                                mv,
                                position,
                                depth,
                                killer_index,
                                &previous_quiet_moves,
                            );
                        }
                    } else {
                        self.update_killer_moves(killer_index, mv);
                        self.move_ordering
                            .update_history(&mv, position, i32::from(depth) * 10);
                    }
                    node_type = NodeType::LowerBound;
                    break;
                }
                if use_continuation && quiet {
                    let _ = previous_quiet_moves.try_push(mv);
                }
            } else {
                return None;
            }
        }

        let mut final_pv = Vec::new();
        if keep_pv {
            if let Some(best_move) = best_move {
                final_pv.push(best_move);
                final_pv.extend(best_pv);
            }
        }

        self.save_table_entry(hash, best_score, ply_from_root, depth, node_type, best_move);
        Some((best_score, final_pv))
    }

    /// Only extend the table move when every alternative fails low at
    /// reduced depth. Undo the probe even if the search was interrupted.
    fn table_move_is_singular(
        &mut self,
        position: &mut Position,
        moves: &[(Move, i32, bool)],
        entry: TranspositionEntry,
        depth: u8,
        ply: u16,
    ) -> Option<bool> {
        let target = entry.score - 12.0 * f32::from(depth);
        let trial_depth = (depth - 1) / 2 - 1;
        let us = position.side_to_move();
        for &(mv, _, check) in moves {
            if Some(mv) == entry.best_move {
                continue;
            }
            self.make_move_with_check(position, mv, check);
            self.sennichite_detector
                .record_position_after_move(position, us);
            let trial = if let Some(score) = self.sennichite_score(position) {
                Some(score)
            } else {
                self.alpha_beta_search_internal(
                    position,
                    trial_depth,
                    -target,
                    1.0 - target,
                    0,
                    ply + 1,
                    None,
                )
                .map(|(score, _)| score)
            };
            self.sennichite_detector.unrecord_last_position();
            self.undo_move(position, mv);
            if -trial? >= target {
                return Some(false);
            }
        }
        Some(true)
    }

    fn order_node_moves(
        &self,
        position: &Position,
        moves: &[Move],
        ordering: &MoveSort,
    ) -> Vec<(Move, i32, bool)> {
        let MoveSort {
            killer_index,
            tt_best_move,
        } = *ordering;
        let fast_history = self.selective_search;
        let previous = if fast_history {
            self.move_ordering.node_continuation_key(position)
        } else {
            None
        };
        let attacked = fast_history.then(|| position.last_piece_attacks());
        let mut scored_moves = Vec::with_capacity(moves.len());
        for mv in moves.iter() {
            let gives_check = position.is_check_move(*mv);
            let score = if fast_history {
                let (base, exchange) = self.move_ordering.score_node_move(*mv, position, previous);
                self.finish_ordering_score(*mv, gives_check, base, exchange)
            } else {
                self.search_ordering_score_given_check(position, *mv, gives_check)
            };
            // Keep sound captures before killers, even when the attacker
            // is valuable. Score the full exchange once for both thresholds.
            let mut score = score;
            if let Some(attacked) = &attacked {
                if position.piece_at(mv.to()).is_some() {
                    let recapture = position
                        .last_move()
                        .is_some_and(|last| last.to() == mv.to());
                    let gain = position
                        .capture_exchange_value(*mv, get_piece_value)
                        .expect("a generated capture has both source and victim");
                    score = if gain < -50 {
                        score / 40 - 2600 + if recapture { 2500 } else { 0 }
                    } else {
                        18000
                            + score.max(18000) / 6
                            + if gain >= 100 { 15000 } else { 0 }
                            + if recapture { 9000 } else { 0 }
                            + if gives_check { 6500 } else { 0 }
                    };
                } else if !gives_check {
                    // Only consider attacks by the last piece as an ordering hint.
                    // No move is discarded on this basis.
                    if attacked(mv.to()) {
                        if position.move_exchange_loses(*mv, -75, get_piece_value) {
                            score -= 3400;
                        }
                    } else if let Some(from) = mv.from().filter(|&sq| attacked(sq)) {
                        let value = get_piece_value(position.piece_at(from).unwrap().piece_kind());
                        score += (value * 5 - 500).clamp(0, 4800);
                    }
                }
            }
            scored_moves.push((*mv, score, gives_check));
        }
        scored_moves.sort_unstable_by_key(|a| -a.1);
        let mut sorted_moves = scored_moves;

        if killer_index < MAX_DEPTH {
            let killers = self.killer_moves[killer_index];
            for &killer in killers.iter().flatten().rev() {
                if let Some(pos) = sorted_moves.iter().position(|&(m, _, _)| m == killer) {
                    let mv = sorted_moves.remove(pos);
                    let k = if fast_history {
                        sorted_moves
                            .iter()
                            .take_while(|(_, v, _)| *v >= 18000)
                            .count()
                    } else {
                        0
                    };
                    sorted_moves.insert(k, mv);
                }
            }
        }
        if let Some(tt_move) = tt_best_move {
            if let Some(pos) = sorted_moves.iter().position(|&(m, _, _)| m == tt_move) {
                let mv = sorted_moves.remove(pos);
                sorted_moves.insert(0, mv);
            }
        }

        sorted_moves
    }

    pub(super) fn table_entry_reusable(
        &self,
        entry: TranspositionEntry,
        position: &Position,
    ) -> bool {
        let age = self.search_generation.wrapping_sub(entry.generation);
        age == 0
            || (self.selective_search
                && age <= 2
                && !self.null_search
                && !self.sennichite_detector.has_prior_occurrence(position))
    }

    fn update_quiet_cutoff(
        &mut self,
        mv: Move,
        position: &Position,
        depth: u8,
        killer_index: usize,
        previous_quiet_moves: &[Move],
    ) {
        self.update_killer_moves(killer_index, mv);
        let bonus = (14 * i32::from(depth).pow(2) + 30).min(480);
        self.move_ordering
            .update_search_history(mv, position, bonus);
        for &previous in previous_quiet_moves {
            self.move_ordering
                .update_search_history(previous, position, -bonus / 2);
        }
    }

    fn save_table_entry(
        &mut self,
        hash: u64,
        score: f32,
        ply: u16,
        depth: u8,
        node_type: NodeType,
        best_move: Option<Move>,
    ) {
        if !is_history_dependent_score(score) {
            self.transposition_table.insert(
                hash,
                TranspositionEntry {
                    score: score_to_tt(score, ply),
                    depth,
                    node_type,
                    best_move,
                    generation: self.search_generation,
                },
            );
        }
    }

    fn search_selective_child(
        &mut self,
        position: &mut Position,
        child: SelectiveChild,
        alpha: f32,
        beta: f32,
    ) -> Option<(f32, Vec<Move>)> {
        let SelectiveChild {
            depth,
            child_depth,
            quiet,
            capture_reduction,
            index,
            pv_node,
            child_extension_budget,
            child_ply,
            child_precomputed_moves,
        } = child;
        let narrow = index > 0 && alpha.is_finite() && alpha + 1.0 < beta;
        let reduction = if quiet && depth >= 3 && index >= 4 && alpha.abs() < SELECTIVE_SCORE_LIMIT
        {
            let growth = u32::from(depth).ilog2() + (index + 1).ilog2();
            let reduction = growth.saturating_sub(2 + u32::from(pv_node)) as u8;
            reduction.clamp(1, child_depth)
        } else {
            capture_reduction
        };
        if reduction != 0 {
            let reduced = self.alpha_beta_search_internal(
                position,
                child_depth - reduction,
                -alpha - 1.0,
                -alpha,
                child_extension_budget,
                child_ply,
                None,
            )?;
            let reduced_score = -reduced.0;
            let intermediate =
                reduction >= 3 && depth >= 7 && reduced_score.abs() < SELECTIVE_SCORE_LIMIT;
            if reduced_score <= alpha {
                return Some(reduced);
            }
            if intermediate {
                let verified = self.alpha_beta_search_internal(
                    position,
                    child_depth - reduction / 2,
                    -alpha - 1.0,
                    -alpha,
                    child_extension_budget,
                    child_ply,
                    None,
                )?;
                if -verified.0 <= alpha {
                    return Some(verified);
                }
            }
        }
        if narrow {
            let probe = self.alpha_beta_search_internal(
                position,
                child_depth,
                -alpha - 1.0,
                -alpha,
                child_extension_budget,
                child_ply,
                child_precomputed_moves.clone(),
            )?;
            let score = -probe.0;
            if score <= alpha || score >= beta {
                return Some(probe);
            }
        }
        self.alpha_beta_search_internal(
            position,
            child_depth,
            -beta,
            -alpha,
            child_extension_budget,
            child_ply,
            child_precomputed_moves,
        )
    }
}
