use super::*;
use std::time::{Duration, Instant};

impl<E: Evaluator, const HISTORY_CAPACITY: usize> ShogiAI<E, HISTORY_CAPACITY> {
    pub fn search(&mut self, position: &mut Position, limits: SearchLimits) -> SearchOutcome {
        self.last_search_failed = false;
        let best_move = self.find_best_move_with_root_offset(
            position,
            limits.max_depth,
            limits.time_limit_ms(),
            limits.max_nodes,
            0,
            true,
        );
        self.search_outcome(best_move)
    }

    pub fn find_best_move(
        &mut self,
        position: &mut Position,
        max_depth: u8,
        time_limit_ms: Option<u64>,
    ) -> Option<Move> {
        self.search(
            position,
            SearchLimits::from_millis(max_depth, time_limit_ms),
        )
        .best_move()
    }

    pub(super) fn find_best_move_with_root_offset(
        &mut self,
        position: &mut Position,
        max_depth: u8,
        time_limit_ms: Option<u64>,
        node_limit: Option<u64>,
        root_offset: usize,
        primary_worker: bool,
    ) -> Option<Move> {
        self.begin_eval_context(position);
        if primary_worker
            && self
                .transposition_table
                .local_len()
                .is_some_and(|len| len > TRANSPOSITION_TABLE_MAX_ENTRIES)
        {
            self.transposition_table.clear();
        }
        self.search_generation = self.search_generation.wrapping_add(1);
        if self.search_generation == 0 {
            self.search_generation = 1;
            self.transposition_table.clear();
        }
        self.clear_killer_moves();
        self.start_time = Some(Instant::now());
        self.next_progress = Duration::from_secs(1);
        self.time_limit = time_limit_ms.map(Duration::from_millis);
        self.node_limit = node_limit;
        self.next_time_check_nodes = 0;
        self.nodes_searched = 0;
        self.quiescence_nodes_searched = 0;
        self.quiescence_moves_considered = 0;
        self.quiescence_moves_generated = 0;
        self.quiescence_moves_discarded = 0;
        self.quiescence_moves_searched = 0;
        self.quiescence_see_skips = 0;
        self.quiescence_terminal_mates = 0;
        self.check_evasion_extensions = 0;
        self.aspiration_fail_lows = 0;
        self.aspiration_fail_highs = 0;
        self.aspiration_researches = 0;
        self.last_completed_depth = 0;
        self.last_root_score = None;
        self.last_pv.clear();

        let moves = position.legal_moves();
        if moves.is_empty() {
            return None;
        }

        let mut scored_moves = Vec::with_capacity(moves.len());
        for mv in moves.iter() {
            scored_moves.push((*mv, self.search_ordering_score(position, *mv)));
        }
        scored_moves.sort_unstable_by_key(|a| -a.1);
        let mut sorted_moves = scored_moves;
        let root_hash = self.cache_position_key(position);
        if let Some(tt_move) = self
            .transposition_table
            .get(root_hash)
            .and_then(|entry| entry.best_move)
        {
            if let Some(pos) = sorted_moves.iter().position(|&(m, _)| m == tt_move) {
                let mv = sorted_moves.remove(pos);
                sorted_moves.insert(0, mv);
            }
        }
        if self.selective_search {
            return self.search_ordered_root(position, max_depth, root_offset, sorted_moves);
        }
        let mut best_move = sorted_moves.first().map(|&(mv, _)| mv);
        let mut previous_eval = None;

        for depth in 1..=max_depth {
            if let Some(previous_best) = best_move {
                if let Some(pos) = sorted_moves.iter().position(|&(m, _)| m == previous_best) {
                    let mv = sorted_moves.remove(pos);
                    sorted_moves.insert(0, mv);
                }
            }
            if root_offset > 0 && sorted_moves.len() > 1 {
                let offset = (root_offset + depth as usize - 1) % sorted_moves.len();
                sorted_moves.rotate_left(offset);
            }
            let mut current_best_move_for_depth = None;
            let mut best_eval_for_depth = -f32::INFINITY;
            let mut best_pv_for_depth = Vec::new();
            let (mut alpha, mut beta) = previous_eval
                .map(|eval| (eval - ASPIRATION_WINDOW, eval + ASPIRATION_WINDOW))
                .unwrap_or((-f32::INFINITY, f32::INFINITY));
            let aspiration_alpha = alpha;
            let aspiration_beta = beta;
            let mut search_interrupted = false;

            for &(mv, _) in &sorted_moves {
                if self.is_time_up() {
                    search_interrupted = true;
                    break;
                }

                let moved_by = position.side_to_move();
                self.make_move(position, mv);
                self.sennichite_detector
                    .record_position_after_move(position, moved_by);
                let eval_result = if let Some(score) = self.sennichite_score(position) {
                    Some((score, Vec::new()))
                } else if current_best_move_for_depth.is_some() && alpha.is_finite() {
                    let mut result =
                        self.search_root_child(position, depth - 1, -alpha - 1.0, -alpha);
                    if result.as_ref().is_some_and(|(score, _)| -*score > alpha) {
                        result = self.search_root_child(position, depth - 1, -beta, -alpha);
                    }
                    result
                } else {
                    self.search_root_child(position, depth - 1, -beta, -alpha)
                };
                self.sennichite_detector.unrecord_last_position();
                self.undo_move(position, mv);

                if let Some((eval, pv)) = eval_result {
                    let current_eval = -eval;
                    if current_eval > best_eval_for_depth {
                        best_eval_for_depth = current_eval;
                        current_best_move_for_depth = Some(mv);
                        let mut current_pv = vec![mv];
                        current_pv.extend(pv);
                        best_pv_for_depth = current_pv;
                    }
                    alpha = alpha.max(current_eval);
                    if alpha >= beta {
                        break;
                    }
                } else {
                    search_interrupted = true;
                    break;
                }
            }

            if !search_interrupted
                && (best_eval_for_depth <= aspiration_alpha
                    || best_eval_for_depth >= aspiration_beta)
            {
                if aspiration_alpha.is_finite() && aspiration_beta.is_finite() {
                    self.aspiration_researches += 1;
                    if best_eval_for_depth <= aspiration_alpha {
                        self.aspiration_fail_lows += 1;
                    } else {
                        self.aspiration_fail_highs += 1;
                    }
                }
                alpha = -f32::INFINITY;
                beta = f32::INFINITY;
                current_best_move_for_depth = None;
                best_eval_for_depth = -f32::INFINITY;
                best_pv_for_depth.clear();

                for &(mv, _) in &sorted_moves {
                    if self.is_time_up() {
                        search_interrupted = true;
                        break;
                    }

                    let moved_by = position.side_to_move();
                    self.make_move(position, mv);
                    self.sennichite_detector
                        .record_position_after_move(position, moved_by);
                    let eval_result = if let Some(score) = self.sennichite_score(position) {
                        Some((score, Vec::new()))
                    } else {
                        self.search_root_child(position, depth - 1, -beta, -alpha)
                    };
                    self.sennichite_detector.unrecord_last_position();
                    self.undo_move(position, mv);

                    if let Some((eval, pv)) = eval_result {
                        let current_eval = -eval;
                        if current_eval > best_eval_for_depth {
                            best_eval_for_depth = current_eval;
                            current_best_move_for_depth = Some(mv);
                            let mut current_pv = vec![mv];
                            current_pv.extend(pv);
                            best_pv_for_depth = current_pv;
                        }
                        alpha = alpha.max(current_eval);
                    } else {
                        search_interrupted = true;
                        break;
                    }
                }
            }

            if !search_interrupted {
                let Some(current_best_move) = current_best_move_for_depth else {
                    break;
                };
                if best_pv_for_depth.is_empty() {
                    break;
                }
                best_move = Some(current_best_move);
                previous_eval = Some(best_eval_for_depth);
                self.last_completed_depth = depth;
                if let Some(best_move) = best_move {
                    self.move_ordering
                        .update_history(&best_move, position, depth as i32 * 20);
                }

                self.last_root_score = Some(best_eval_for_depth);
                self.last_pv = best_pv_for_depth;

                self.report_iteration(position);

                if depth == max_depth {
                    break;
                }
            } else {
                break;
            }
        }
        best_move
    }
    pub(super) fn reported_nodes(&self) -> u64 {
        self.helper_counts
            .iter()
            .fold(self.nodes_searched, |n, counter| {
                n.saturating_add(counter.load(Ordering::Relaxed))
            })
    }

    fn report_iteration(&mut self, root: &Position) {
        if let Some(observer) = &self.observer {
            if let Some(info) = self.current_search_info(root) {
                self.next_progress = info.elapsed + Duration::from_secs(1);
                observer.on_info(&info);
            }
        }
    }

    pub(crate) fn current_search_info(&self, root: &Position) -> Option<SearchInfo> {
        let score = self.last_root_score?;
        let mut stats = self.search_stats();
        stats.nodes = self.reported_nodes();
        Some(SearchInfo {
            depth: self.last_completed_depth,
            root_score: score,
            hashfull: self.transposition_table.hashfull(),
            elapsed: self.start_time?.elapsed(),
            stats,
            pv: self.display_pv(root, score),
        })
    }

    // A TT cutoff can return just the entry's move. Recover only the
    // continuation supported by exact matching scores, on a private board.
    // Never search more nodes or change the live move ordering for display.
    fn display_pv(&self, root: &Position, mut score: f32) -> Vec<Move> {
        let mut pos = root.clone();
        let mut history = self.sennichite_detector.clone();
        let limit = mate_distance(score)
            .map(|plies| plies.unsigned_abs() as usize)
            .unwrap_or_else(|| usize::from(self.last_completed_depth))
            .max(self.last_pv.len());
        let mut pv = Vec::with_capacity(limit);
        for ply in 0..limit {
            let mv = if let Some(&mv) = self.last_pv.get(ply) {
                mv
            } else {
                if history.has_prior_occurrence(&pos) {
                    break;
                }
                let Some(entry) = self.transposition_table.get(self.cache_position_key(&pos))
                else {
                    break;
                };
                if entry.node_type != NodeType::Exact
                    || score_from_tt(entry.score, ply as u16) != score
                    || !self.table_entry_reusable(entry, &pos)
                {
                    break;
                }
                let Some(mv) = entry.best_move else { break };
                mv
            };
            if !pos.legal_moves().contains(&mv) {
                break;
            }
            let side = pos.side_to_move();
            pos.do_move(mv);
            history.record_position_after_move(&pos, side);
            pv.push(mv);
            if history.adjudicate(&pos) != SennichiteStatus::None {
                break;
            }
            score = -score;
        }
        pv
    }

    fn search_ordered_root(
        &mut self,
        position: &mut Position,
        max_depth: u8,
        root_offset: usize,
        moves: Vec<(Move, i32)>,
    ) -> Option<Move> {
        let in_check = position.in_check();
        let mut moves = moves
            .into_iter()
            .map(|(mv, _)| {
                let quiet = !in_check
                    && !matches!(mv, Move::Normal { promote: true, .. })
                    && position.piece_at(mv.to()).is_none()
                    && !position.is_check_move(mv);
                (mv, quiet, 0u64)
            })
            .collect::<Vec<_>>();
        if root_offset != 0 {
            let len = moves.len();
            moves.rotate_left(root_offset % len);
        }
        let mut best = moves[0].0;
        let mut last_score = 0.0;
        'depths: for depth in 1..=max_depth {
            let mut width = if depth >= 4 { 125.0 } else { f32::INFINITY };
            let mut alpha = last_score - width;
            let mut beta = last_score + width;
            loop {
                let initial_alpha = alpha;
                let mut best_score = f32::NEG_INFINITY;
                let mut best_index = 0;
                let mut best_pv = Vec::new();
                // Only a complete score within this aspiration window can
                // replace the previous iteration when the clock runs out.
                let mut verified = None;
                for (index, (mv, quiet, work)) in moves.iter_mut().enumerate() {
                    if self.is_time_up() {
                        self.apply_verified_root_move(&mut best, verified);
                        break 'depths;
                    }
                    let mv = *mv;
                    let before = self.nodes_searched;
                    let moved_by = position.side_to_move();
                    self.make_move(position, mv);
                    self.sennichite_detector
                        .record_position_after_move(position, moved_by);
                    let result = if let Some(score) = self.sennichite_score(position) {
                        Some((score, Vec::new()))
                    } else if index == 0 || !alpha.is_finite() {
                        self.search_root_child(position, depth - 1, -beta, -alpha)
                    } else {
                        let reduction = if *quiet
                            && depth >= 4
                            && index >= 6
                            && alpha.abs() < SELECTIVE_SCORE_LIMIT
                        {
                            if depth >= 6 && index >= 16 {
                                2
                            } else {
                                1
                            }
                        } else {
                            0
                        };
                        let mut result = self.search_root_child(
                            position,
                            depth - 1 - reduction,
                            -alpha - 1.0,
                            -alpha,
                        );
                        if reduction > 0
                            && result.as_ref().is_some_and(|(score, _)| -*score > alpha)
                        {
                            result =
                                self.search_root_child(position, depth - 1, -alpha - 1.0, -alpha);
                        }
                        if result
                            .as_ref()
                            .is_some_and(|(score, _)| -*score > alpha && -*score < beta)
                        {
                            result = self.search_root_child(position, depth - 1, -beta, -alpha);
                        }
                        result
                    };
                    self.sennichite_detector.unrecord_last_position();
                    self.undo_move(position, mv);
                    let Some((score, pv)) = result else {
                        self.apply_verified_root_move(&mut best, verified);
                        break 'depths;
                    };
                    *work = self.nodes_searched - before;
                    let score = -score;
                    if depth > 1 && score > alpha && score < beta {
                        let mut line = Vec::with_capacity(pv.len() + 1);
                        line.push(mv);
                        line.extend(pv.iter().copied());
                        verified = Some((mv, score, line));
                    }
                    if score > best_score {
                        best_index = index;
                        best_score = score;
                        best_pv = pv;
                    }
                    alpha = alpha.max(score);
                    if alpha >= beta {
                        break;
                    }
                }
                let leader = moves.remove(best_index);
                moves.insert(0, leader);
                if best_score <= initial_alpha || best_score >= beta {
                    width *= 2.0;
                    self.aspiration_researches += 1;
                    if best_score <= initial_alpha {
                        self.aspiration_fail_lows += 1;
                        alpha = if width >= 2000.0 {
                            f32::NEG_INFINITY
                        } else {
                            initial_alpha - width
                        };
                    } else {
                        self.aspiration_fail_highs += 1;
                        alpha = initial_alpha;
                        beta = if width >= 2000.0 {
                            f32::INFINITY
                        } else {
                            beta + width
                        };
                    }
                    continue;
                }
                best = leader.0;
                last_score = best_score;
                moves[1..].sort_by_key(|mv| std::cmp::Reverse(mv.2));
                self.last_completed_depth = depth;
                self.last_root_score = Some(best_score);
                best_pv.insert(0, best);
                self.last_pv = best_pv;
                self.move_ordering
                    .update_history(&best, position, i32::from(depth) * 20);
                self.report_iteration(position);
                if best_score.abs() >= SELECTIVE_SCORE_LIMIT {
                    break 'depths;
                }
                break;
            }
        }
        Some(best)
    }

    fn apply_verified_root_move(
        &mut self,
        best: &mut Move,
        verified: Option<(Move, f32, Vec<Move>)>,
    ) {
        if let Some((mv, score, line)) = verified {
            *best = mv;
            self.last_root_score = Some(score);
            self.last_pv = line;
        }
    }
}
