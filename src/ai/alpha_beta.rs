use super::*;

const NULL_MOVE_HASH_SALT: u64 = 0xCF4D_CE35_ADA7_6C59;

struct SelectiveChild {
    depth: u8,
    child_depth: u8,
    quiet: bool,
    index: usize,
    pv_node: bool,
    child_extension_budget: u8,
    child_ply: u16,
    child_precomputed_moves: Option<LegalMoves>,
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
        let hash = PositionHasher::calculate_hash(position)
            ^ if self.null_search {
                NULL_MOVE_HASH_SALT
            } else {
                0
            };
        let tt_entry = self.transposition_table.get(hash);
        let tt_best_move = tt_entry.and_then(|entry| entry.best_move);
        let pv_node = beta - alpha > 1.0;
        if let Some(entry) = tt_entry {
            let age = self.search_generation.wrapping_sub(entry.generation);
            let reusable = age == 0
                || (self.selective_search
                    && age <= 2
                    && !self.null_search
                    && !self.sennichite_detector.has_prior_occurrence(position));
            if reusable && entry.depth >= depth {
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
                    return Some((tt_score, entry.best_move.map_or(Vec::new(), |m| vec![m])));
                }
            }
        }

        let in_check = position.in_check();
        let prune = self.selective_search
            && ply_from_root > 1
            && !pv_node
            && !in_check
            && alpha.abs().max(beta.abs()) < SELECTIVE_SCORE_LIMIT;
        if prune {
            let static_score = self.evaluate_position(position);
            if depth <= 6 && static_score >= beta + 110.0 * f32::from(depth) {
                return Some(((static_score + beta) * 0.5, Vec::new()));
            }
            // Give the opponent a hypothetical move to challenge a static
            // advantage. Use the resulting bound only at this node.
            if !self.null_search && depth >= 3 && static_score >= beta {
                let reduction = 2 + depth / 4 + u8::from(static_score >= beta + 250.0);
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

        let moves = precomputed_moves.unwrap_or_else(|| position.legal_moves());
        if moves.is_empty() {
            return Some((mate_loss_score(ply_from_root), Vec::new()));
        }

        let mut scored_moves = Vec::with_capacity(moves.len());
        for mv in moves.iter() {
            let gives_check = position.is_check_move(*mv);
            let score = self.search_ordering_score_given_check(position, *mv, gives_check);
            scored_moves.push((*mv, score, gives_check));
        }
        scored_moves.sort_unstable_by_key(|a| -a.1);
        let mut sorted_moves = scored_moves;

        let use_continuation = self.selective_search;
        let killer_index = if use_continuation {
            usize::from(ply_from_root)
        } else {
            usize::from(depth)
        };
        if killer_index < MAX_DEPTH {
            let killers = self.killer_moves[killer_index];
            for &killer in killers.iter().flatten().rev() {
                if let Some(pos) = sorted_moves.iter().position(|&(m, _, _)| m == killer) {
                    let mv = sorted_moves.remove(pos);
                    sorted_moves.insert(0, mv);
                }
            }
        }
        if let Some(tt_move) = tt_best_move {
            if let Some(pos) = sorted_moves.iter().position(|&(m, _, _)| m == tt_move) {
                let mv = sorted_moves.remove(pos);
                sorted_moves.insert(0, mv);
            }
        }

        let mut best_score = -f32::INFINITY;
        let mut best_move = None;
        let mut best_pv = Vec::new();
        let mut node_type = NodeType::UpperBound;
        let mut previous_quiet_moves = ArrayVec::<Move, 24>::new();

        for (index, (mv, _, gives_check)) in sorted_moves.into_iter().enumerate() {
            let quiet = !in_check
                && !matches!(mv, Move::Normal { promote: true, .. })
                && position.piece_at(mv.to()).is_none()
                && !gives_check;
            let protected = Some(mv) == tt_best_move
                || self
                    .killer_moves
                    .get(killer_index)
                    .is_some_and(|killers| killers.contains(&Some(mv)));
            if prune
                && quiet
                && !protected
                && depth <= 3
                && index >= 4 + usize::from(depth) * usize::from(depth) * 2
                && best_score > -SELECTIVE_SCORE_LIMIT
            {
                continue;
            }
            let moved_by = position.side_to_move();
            self.make_move(position, mv);
            self.sennichite_detector
                .record_position_after_move(position, moved_by);
            let search_result = if let Some(score) = self.sennichite_score(position) {
                Some((score, Vec::new()))
            } else {
                let mut child_depth = depth - 1;
                let mut child_extension_budget = check_evasion_extension_budget;
                let mut child_precomputed_moves = None;
                if depth == 1 && check_evasion_extension_budget > 0 && position.in_check() {
                    let child_moves = position.legal_moves();
                    if child_moves.len() <= CHECK_EVASION_EXTENSION_MAX_REPLIES {
                        child_depth = 1;
                        child_extension_budget -= 1;
                        self.check_evasion_extensions += 1;
                    }
                    child_precomputed_moves = Some(child_moves);
                }
                let child_ply = ply_from_root.saturating_add(1);
                if self.selective_search {
                    self.search_selective_child(
                        position,
                        SelectiveChild {
                            depth,
                            child_depth,
                            quiet: quiet && !protected,
                            index,
                            pv_node,
                            child_extension_budget,
                            child_ply,
                            child_precomputed_moves,
                        },
                        alpha,
                        beta,
                    )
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

            if let Some((score, pv)) = search_result {
                let current_score = -score;
                if current_score > best_score {
                    best_score = current_score;
                    best_move = Some(mv);
                    best_pv = pv;
                }
                if best_score > alpha {
                    alpha = best_score;
                    node_type = NodeType::Exact;
                }
                if alpha >= beta {
                    if use_continuation {
                        if quiet {
                            self.update_killer_moves(killer_index, mv);
                            let bonus = (14 * i32::from(depth).pow(2) + 30).min(480);
                            self.move_ordering
                                .update_search_history(mv, position, bonus);
                            for &previous in &previous_quiet_moves {
                                self.move_ordering.update_search_history(
                                    previous,
                                    position,
                                    -bonus / 2,
                                );
                            }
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
        if let Some(best_move) = best_move {
            final_pv.push(best_move);
            final_pv.extend(best_pv);
        }

        if !is_history_dependent_score(best_score) {
            self.transposition_table.insert(
                hash,
                TranspositionEntry {
                    score: score_to_tt(best_score, ply_from_root),
                    depth,
                    node_type,
                    best_move,
                    generation: self.search_generation,
                },
            );
        }
        Some((best_score, final_pv))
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
            0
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
            if -reduced.0 <= alpha {
                return Some(reduced);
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
