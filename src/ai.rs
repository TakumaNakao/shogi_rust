mod alpha_beta;
mod iterative;
mod outcome;
mod parallel;
mod qsearch;
mod score;
mod transposition;

pub(crate) use self::score::mate_distance;
use self::score::*;
use self::transposition::*;
use crate::evaluation::{EvaluationContext, Evaluator};
use crate::move_ordering::MoveOrdering;
#[cfg(test)]
use crate::position_hash::PositionHasher;
use crate::sennichite::{GameHistory, SennichiteStatus};
use crate::utils::get_piece_value;
use arrayvec::ArrayVec;
pub use outcome::{
    RootResult, SearchInfo, SearchLimits, SearchObserver, SearchOutcome, SearchStats,
    SharedSearchObserver,
};
pub use parallel::resolve_search_threads;
pub use qsearch::{QsearchLeafKind, QsearchLeafTrace};
use shogi_core::Move;
use shogi_lib::Position;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const MAX_DEPTH: usize = 64;
const ASPIRATION_WINDOW: f32 = 300.0;
// Leave mate and repetition windows outside selective pruning.
const SELECTIVE_SCORE_LIMIT: f32 = 20_000.0;
const CHECK_MOVE_BONUS: i32 = 2_000;
const SEE_ORDERING_SCALE: i32 = 20;
const CHECK_EVASION_EXTENSION_MAX_REPLIES: usize = 3;
const SEARCH_THREAD_STACK_BYTES: usize = 4 * 1024 * 1024;
// Checked qsearch nodes must examine every evasion, so cap checking sequences explicitly.
const MAX_QUIESCENCE_PLY: u8 = 8;
const TIME_CHECK_NODE_INTERVAL: u64 = 1024;
type LegalMoves = ArrayVec<Move, 593>;

/// 将棋のアルファベータ探索を管理する構造体
pub struct ShogiAI<E: Evaluator, const HISTORY_CAPACITY: usize> {
    move_ordering: MoveOrdering,
    pub evaluator: E,
    pub sennichite_detector: GameHistory,
    transposition_table: TranspositionTable,
    killer_moves: [[Option<Move>; 2]; MAX_DEPTH],
    start_time: Option<Instant>,
    time_limit: Option<Duration>,
    node_limit: Option<u64>,
    next_time_check_nodes: u64,
    nodes_searched: u64,
    quiescence_nodes_searched: u64,
    quiescence_moves_considered: u64,
    quiescence_moves_generated: u64,
    quiescence_moves_discarded: u64,
    quiescence_moves_searched: u64,
    quiescence_see_skips: u64,
    quiescence_terminal_mates: u64,
    check_evasion_extensions: u64,
    aspiration_fail_lows: u64,
    aspiration_fail_highs: u64,
    aspiration_researches: u64,
    observer: Option<SharedSearchObserver>,
    next_progress: Duration,
    helper_counts: Vec<Arc<AtomicU64>>,
    publish_nodes: Option<Arc<AtomicU64>>,
    search_generation: u32,
    stop_signal: Option<Arc<AtomicBool>>,
    eval_context: Option<EvaluationContext>,
    evaluation_salt: u64,
    null_search: bool,
    singular_used: u8,
    selective_search: bool,
    static_cache: Box<[Option<(u64, f32)>]>,
    compact_q_table: Box<[qsearch::CompactQEntry]>,
    last_completed_depth: u8,
    last_root_score: Option<f32>,
    last_pv: Vec<Move>,
    last_search_failed: bool,
}

impl<E: Evaluator, const HISTORY_CAPACITY: usize> ShogiAI<E, HISTORY_CAPACITY> {
    pub fn new(evaluator: E) -> Self {
        Self::with_transposition_table(evaluator, None, 0)
    }

    fn with_transposition_table(
        evaluator: E,
        shared_table: Option<Arc<SharedTranspositionTable>>,
        search_generation: u32,
    ) -> Self {
        let selective_search = evaluator.prefers_selective_search();
        let transposition_table = match shared_table {
            Some(table) => TranspositionTable::Shared(table),
            None => TranspositionTable::local(selective_search),
        };
        ShogiAI {
            move_ordering: MoveOrdering::new(),
            evaluator,
            sennichite_detector: GameHistory::new(),
            transposition_table,
            killer_moves: [[None; 2]; MAX_DEPTH],
            start_time: None,
            time_limit: None,
            node_limit: None,
            next_time_check_nodes: 0,
            nodes_searched: 0,
            quiescence_nodes_searched: 0,
            quiescence_moves_considered: 0,
            quiescence_moves_generated: 0,
            quiescence_moves_discarded: 0,
            quiescence_moves_searched: 0,
            quiescence_see_skips: 0,
            quiescence_terminal_mates: 0,
            check_evasion_extensions: 0,
            aspiration_fail_lows: 0,
            aspiration_fail_highs: 0,
            aspiration_researches: 0,
            observer: None,
            next_progress: Duration::from_secs(1),
            helper_counts: Vec::new(),
            publish_nodes: None,
            search_generation,
            stop_signal: None,
            eval_context: None,
            evaluation_salt: 0,
            null_search: false,
            singular_used: 0,
            selective_search,
            static_cache: if selective_search {
                vec![None; 1 << 17].into_boxed_slice()
            } else {
                Box::new([])
            },
            compact_q_table: if selective_search {
                vec![qsearch::CompactQEntry::default(); 1 << 16].into_boxed_slice()
            } else {
                Box::new([])
            },
            last_completed_depth: 0,
            last_root_score: None,
            last_pv: Vec::new(),
            last_search_failed: false,
        }
    }

    fn begin_eval_context(&mut self, position: &Position) {
        self.eval_context = self.evaluator.begin_context(position);
        self.evaluation_salt = self.eval_context.as_ref().map_or(0, |context| {
            let EvaluationContext::HalfKp(context) = context;
            const MIDGAME_EVALUATION_SALT: u64 = 0x350C_8F5D_7149_79A3;
            if context.uses_midgame_model {
                MIDGAME_EVALUATION_SALT
            } else {
                0
            }
        });
    }

    fn cache_position_key(&self, position: &Position) -> u64 {
        position.key() ^ self.evaluation_salt
    }

    fn evaluate_position(&self, position: &Position) -> f32 {
        self.eval_context
            .as_ref()
            .and_then(|ctx| self.evaluator.evaluate_context(position, ctx))
            .unwrap_or_else(|| self.evaluator.evaluate(position))
    }

    fn raw_search_evaluation(&mut self, position: &Position) -> f32 {
        if self.static_cache.is_empty() {
            return self.evaluate_position(position);
        }
        let key = self.cache_position_key(position);
        let index = (key ^ (key >> 41)) as usize & (self.static_cache.len() - 1);
        if let Some((cached_key, score)) = self.static_cache[index] {
            if cached_key == key {
                return score;
            }
        }
        let score = self.evaluate_position(position);
        self.static_cache[index] = Some((key, score));
        score
    }

    fn make_move(&mut self, position: &mut Position, mv: Move) {
        let gives_check = position.is_check_move(mv);
        self.make_move_with_check(position, mv, gives_check);
    }

    fn make_move_with_check(&mut self, position: &mut Position, mv: Move, gives_check: bool) {
        if let Some(ctx) = self.eval_context.as_mut() {
            self.evaluator.prepare_context_move(ctx, position, mv);
        }
        position.do_move_with_check(mv, gives_check);
        if let Some(ctx) = self.eval_context.as_mut() {
            self.evaluator.commit_context_move(ctx, position);
        }
    }

    fn undo_move(&mut self, position: &mut Position, mv: Move) {
        position.undo_move(mv);
        if let Some(ctx) = self.eval_context.as_mut() {
            self.evaluator.undo_context_move(ctx);
        }
    }

    pub fn clear(&mut self) {
        self.move_ordering.clear();
        self.sennichite_detector.clear();
        self.transposition_table.clear();
        self.clear_killer_moves();
        self.compact_q_table.fill(qsearch::CompactQEntry::default());
        self.eval_context = None;
        self.last_root_score = None;
        self.last_pv.clear();
        self.last_search_failed = false;
    }

    /// Restores the state that can influence an independent search while
    /// retaining the evaluator allocation owned by this session.
    pub fn reset_for_independent_search(&mut self) {
        self.clear();
        self.start_time = None;
        self.time_limit = None;
        self.node_limit = None;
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
    }

    fn clear_killer_moves(&mut self) {
        self.killer_moves = [[None; 2]; MAX_DEPTH];
    }

    pub fn decay_history(&mut self) {
        self.move_ordering.decay();
    }

    pub fn set_emit_info(&mut self, emit_info: bool) {
        if !emit_info {
            self.observer = None;
        }
    }

    pub fn set_search_observer(&mut self, observer: Option<SharedSearchObserver>) {
        self.observer = observer;
    }

    pub fn set_stop_signal(&mut self, stop_signal: Option<Arc<AtomicBool>>) {
        self.stop_signal = stop_signal;
    }

    pub fn nodes_searched(&self) -> u64 {
        self.nodes_searched
    }

    pub fn quiescence_nodes_searched(&self) -> u64 {
        self.quiescence_nodes_searched
    }

    pub fn quiescence_moves_considered(&self) -> u64 {
        self.quiescence_moves_considered
    }

    pub fn quiescence_moves_generated(&self) -> u64 {
        self.quiescence_moves_generated
    }

    pub fn quiescence_moves_discarded(&self) -> u64 {
        self.quiescence_moves_discarded
    }

    pub fn quiescence_moves_searched(&self) -> u64 {
        self.quiescence_moves_searched
    }

    pub fn quiescence_see_skips(&self) -> u64 {
        self.quiescence_see_skips
    }

    pub fn quiescence_terminal_mates(&self) -> u64 {
        self.quiescence_terminal_mates
    }

    pub fn check_evasion_extensions(&self) -> u64 {
        self.check_evasion_extensions
    }

    pub fn aspiration_fail_lows(&self) -> u64 {
        self.aspiration_fail_lows
    }

    pub fn aspiration_fail_highs(&self) -> u64 {
        self.aspiration_fail_highs
    }

    pub fn aspiration_researches(&self) -> u64 {
        self.aspiration_researches
    }

    pub fn last_completed_depth(&self) -> u8 {
        self.last_completed_depth
    }

    /// Returns the raw root score from the last fully completed iteration.
    pub fn last_root_score(&self) -> Option<f32> {
        self.last_root_score
    }

    /// Returns the principal variation from the last fully completed iteration.
    pub fn last_pv(&self) -> &[Move] {
        &self.last_pv
    }

    pub fn last_search_failed(&self) -> bool {
        self.last_search_failed
    }

    pub fn search_stats(&self) -> SearchStats {
        SearchStats {
            nodes: self.nodes_searched,
            quiescence_nodes: self.quiescence_nodes_searched,
            quiescence_moves_considered: self.quiescence_moves_considered,
            quiescence_moves_generated: self.quiescence_moves_generated,
            quiescence_moves_discarded: self.quiescence_moves_discarded,
            quiescence_moves_searched: self.quiescence_moves_searched,
            quiescence_see_skips: self.quiescence_see_skips,
            quiescence_terminal_mates: self.quiescence_terminal_mates,
            check_evasion_extensions: self.check_evasion_extensions,
            aspiration_fail_lows: self.aspiration_fail_lows,
            aspiration_fail_highs: self.aspiration_fail_highs,
            aspiration_researches: self.aspiration_researches,
        }
    }

    fn search_outcome(&self, best_move: Option<Move>) -> SearchOutcome {
        SearchOutcome {
            root: best_move.map(|best_move| RootResult {
                best_move,
                score: self.last_root_score,
                completed_depth: self.last_completed_depth,
                pv: self.last_pv.clone(),
            }),
            stats: self.search_stats(),
            failed: self.last_search_failed,
        }
    }

    pub fn recover_from_search_failure(&mut self, position: &Position) {
        self.null_search = false;
        self.singular_used = 0;
        self.compact_q_table.fill(qsearch::CompactQEntry::default());
        self.move_ordering.clear();
        self.sennichite_detector.clear();
        self.transposition_table.clear();
        self.clear_killer_moves();
        self.begin_eval_context(position);
        self.start_time = None;
        self.time_limit = None;
        self.node_limit = None;
        self.next_time_check_nodes = 0;
        self.last_completed_depth = 0;
        self.last_root_score = None;
        self.last_pv.clear();
        self.last_search_failed = true;
    }

    fn absorb_statistics(&mut self, other: &Self) {
        self.nodes_searched += other.nodes_searched;
        self.quiescence_nodes_searched += other.quiescence_nodes_searched;
        self.quiescence_moves_considered += other.quiescence_moves_considered;
        self.quiescence_moves_generated += other.quiescence_moves_generated;
        self.quiescence_moves_discarded += other.quiescence_moves_discarded;
        self.quiescence_moves_searched += other.quiescence_moves_searched;
        self.quiescence_see_skips += other.quiescence_see_skips;
        self.quiescence_terminal_mates += other.quiescence_terminal_mates;
        self.check_evasion_extensions += other.check_evasion_extensions;
        self.aspiration_fail_lows += other.aspiration_fail_lows;
        self.aspiration_fail_highs += other.aspiration_fail_highs;
        self.aspiration_researches += other.aspiration_researches;
    }

    fn update_killer_moves(&mut self, index: usize, mv: Move) {
        if let Some(killers) = self.killer_moves.get_mut(index) {
            if killers[0] == Some(mv) {
                return;
            }
            killers[1] = killers[0];
            killers[0] = Some(mv);
        }
    }

    fn see(&self, position: &Position, mv: Move) -> i32 {
        if let Move::Normal { from, to, .. } = mv {
            if let (Some(attacker), Some(victim)) = (position.piece_at(from), position.piece_at(to))
            {
                return get_piece_value(victim.piece_kind())
                    - get_piece_value(attacker.piece_kind());
            }
        }
        0
    }

    fn is_time_up(&mut self) -> bool {
        if self
            .node_limit
            .is_some_and(|node_limit| self.nodes_searched >= node_limit)
        {
            return true;
        }
        if self.nodes_searched < self.next_time_check_nodes {
            return false;
        }
        self.next_time_check_nodes = self.nodes_searched + TIME_CHECK_NODE_INTERVAL;
        if let Some(counter) = &self.publish_nodes {
            counter.store(self.nodes_searched, Ordering::Relaxed);
        }

        if self
            .stop_signal
            .as_ref()
            .is_some_and(|stop_signal| stop_signal.load(Ordering::Relaxed))
        {
            return true;
        }

        if let Some(start) = self.start_time {
            let elapsed = start.elapsed();
            if self.time_limit.is_some_and(|limit| elapsed >= limit) {
                return true;
            }
            if let Some(observer) = &self.observer {
                if elapsed >= self.next_progress {
                    self.next_progress = elapsed + Duration::from_secs(1);
                    observer.on_progress(
                        elapsed,
                        self.reported_nodes(),
                        self.transposition_table.hashfull(),
                    );
                }
            }
        }
        false
    }

    fn search_ordering_score(&self, position: &Position, mv: Move) -> i32 {
        self.search_ordering_score_given_check(position, mv, position.is_check_move(mv))
    }

    fn search_ordering_score_given_check(
        &self,
        position: &Position,
        mv: Move,
        gives_check: bool,
    ) -> i32 {
        let score = if self.selective_search {
            self.move_ordering.score_with_continuation(&mv, position)
        } else {
            self.move_ordering.score_move(&mv, position)
        };
        self.finish_ordering_score(mv, gives_check, score, self.see(position, mv))
    }

    fn finish_ordering_score(
        &self,
        mv: Move,
        gives_check: bool,
        mut score: i32,
        exchange: i32,
    ) -> i32 {
        if let Move::Normal { promote, .. } = mv {
            if promote {
                score += 4000;
            }
        }
        score += exchange * SEE_ORDERING_SCALE;
        if gives_check {
            score += CHECK_MOVE_BONUS;
        }
        score
    }

    pub fn is_sennichite_internal(&self, position: &Position) -> SennichiteStatus {
        self.sennichite_detector.adjudicate(position)
    }

    fn sennichite_score(&self, position: &Position) -> Option<f32> {
        if self.null_search {
            return None;
        }
        match self.is_sennichite_internal(position) {
            SennichiteStatus::None => None,
            SennichiteStatus::Draw => Some(0.0),
            SennichiteStatus::PerpetualCheckLoss { loser } => {
                Some(if loser == position.side_to_move() {
                    -REPETITION_WIN_SCORE
                } else {
                    REPETITION_WIN_SCORE
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evaluation::{
        EngineEvaluator, HalfKpModel, HALFKP_HIDDEN, HALFKP_INPUTS, HALFKP_KING_BUCKETS,
        HALFKP_PIECE_STATES,
    };
    use crate::utils::{parse_usi_move_for_color, position_from_sfen_or_usi};
    use std::fs::File;
    use std::io::Write;

    const V252_INCIDENT_POSITION: &str = "startpos moves \
        7g7f 8c8d 2g2f 4a3b 2f2e 8d8e 8h7g 3c3d 7i6h 2b7g+ 6h7g 3a2b \
        3i4h 2b3c 6i7h 7a7b 4g4f 5a4b 4h4g 9c9d 9g9f 6c6d 3g3f 1c1d \
        1g1f 7c7d 2i3g 8a7c 6g6f 7b6c 4g5f 6a6b 2h2i 6c5d 4i4h 8b8a \
        3g4e 3c4d 2e2d 2c2d 2i2d P*2c 2d2h B*1c P*2d 1c2d 4h4g 2a1c \
        B*3g 4d5e 5f5e 5d5e 1f1e 1d1e 1i1e S*1g 2h2g 1g1h 2g2h 4c4d \
        2h1h 4d4e 4f4e P*4f 4g5f 5e5f 5g5f G*2g S*8b 8a8b S*7a 2g1h \
        7a8b R*3i 5i6h 4f4g+ 3f3e";
    const V253_NO_BESTMOVE_POSITION: &str =
        "+B4+R1n1/6+S1k/4+B1spp/plp3p2/1N5P1/P1P1S1P1+r/2G1PPN2/1p2KG3/L1G4+s1 w G2L5Pnp 116";

    #[derive(Clone, Copy)]
    struct ZeroEvaluator;

    impl Evaluator for ZeroEvaluator {
        fn evaluate(&self, _position: &Position) -> f32 {
            0.0
        }
    }

    #[derive(Clone, Copy)]
    struct HighEvaluator;

    impl Evaluator for HighEvaluator {
        fn evaluate(&self, _position: &Position) -> f32 {
            1_000.0
        }
    }

    #[derive(Clone, Copy)]
    struct HashEvaluator;

    impl Evaluator for HashEvaluator {
        fn evaluate(&self, position: &Position) -> f32 {
            (PositionHasher::calculate_hash(position) % 2_001) as f32 - 1_000.0
        }
    }

    #[derive(Clone, Copy)]
    struct PanicEvaluator;

    impl Evaluator for PanicEvaluator {
        fn evaluate(&self, _position: &Position) -> f32 {
            panic!("injected evaluator failure");
        }
    }

    #[test]
    fn mate_scores_round_trip_through_tt_at_different_ply() {
        let win_at_ply_seven = MATE_SCORE - 7.0;
        let loss_at_ply_nine = -MATE_SCORE + 9.0;
        assert_eq!(
            MATE_SCORE - 10.0,
            score_from_tt(score_to_tt(win_at_ply_seven, 3), 6)
        );
        assert_eq!(
            -MATE_SCORE + 12.0,
            score_from_tt(score_to_tt(loss_at_ply_nine, 3), 6)
        );
        assert!(!is_history_dependent_score(win_at_ply_seven));
        assert!(is_history_dependent_score(0.0));
        assert!(is_history_dependent_score(REPETITION_WIN_SCORE));
        assert!(is_history_dependent_score(-REPETITION_WIN_SCORE));
    }

    #[test]
    fn independent_search_reset_matches_fresh_sessions() {
        let position = Position::default();
        let moves = position.legal_moves();
        let mut reused = ShogiAI::<_, 256>::new(HashEvaluator);
        reused.set_emit_info(false);

        for &mv in moves.iter().take(4) {
            let mut child = position.clone();
            child.do_move(mv);
            let mut fresh = ShogiAI::<_, 256>::new(HashEvaluator);
            fresh.set_emit_info(false);
            fresh.sennichite_detector.record_initial_position(&child);
            let mut fresh_child = child.clone();
            let expected = fresh
                .alpha_beta_search(&mut fresh_child, 2, f32::NEG_INFINITY, f32::INFINITY)
                .expect("fresh score");

            reused.reset_for_independent_search();
            reused.sennichite_detector.record_initial_position(&child);
            let actual = reused
                .alpha_beta_search(&mut child, 2, f32::NEG_INFINITY, f32::INFINITY)
                .expect("reused score");
            assert_eq!(expected, actual);
        }
    }

    #[test]
    fn find_best_move_keeps_legal_fallback_when_all_lines_lose() {
        let mut position = position_from_sfen_or_usi(
            "l6nl/7+R1/4k4/p1P+bp1n1p/3K1p3/P3P1S1P/ls2BP3/s3G4/9 b R2GS2NL9Pg 131",
        )
        .expect("valid sfen");
        assert!(!position.legal_moves().is_empty());

        let mut ai = ShogiAI::<_, 256>::new(ZeroEvaluator);
        ai.set_emit_info(false);
        ai.sennichite_detector.record_position(&position);

        assert!(ai.find_best_move(&mut position, 5, None).is_some());
    }

    #[test]
    fn quiescence_searches_all_quiet_evasions_without_stand_pat() {
        let mut position = position_from_sfen_or_usi("4k4/9/9/9/9/9/9/9/K3R4 w - 1")
            .expect("valid checked position");
        let legal_evasions = position.legal_moves();
        assert!(position.in_check());
        assert!(!legal_evasions.is_empty());
        assert!(position.legal_quiescence_moves().is_empty());

        let mut ai = ShogiAI::<_, 256>::new(HighEvaluator);
        ai.set_emit_info(false);
        let result = ai
            .quiescence_search(&mut position, -1.0, 1.0)
            .expect("quiescence search should complete");

        assert_eq!(-1.0, result.0);
        assert_eq!(
            legal_evasions.len() as u64,
            ai.quiescence_moves_considered()
        );
        assert_eq!(legal_evasions.len() as u64, ai.quiescence_moves_searched());
        assert_eq!(0, ai.quiescence_terminal_mates());
    }

    fn assert_forced_qsearch_leaf(
        sfen: &str,
        move_text: &str,
        expected_min_pv: usize,
    ) -> (QsearchLeafTrace, String) {
        let mut position = position_from_sfen_or_usi(sfen).expect("valid fixture");
        let root_sfen = position.to_sfen_owned();
        let root_turn = position.side_to_move();
        let root_move = parse_usi_move_for_color(move_text, root_turn).expect("legal move text");
        assert!(position.legal_moves().contains(&root_move));
        let mut immediate_child = position.clone();
        immediate_child.do_move(root_move);
        let immediate_child_sfen = immediate_child.to_sfen_owned();

        let mut ai = ShogiAI::<_, 256>::new(HashEvaluator);
        ai.reset_for_independent_search();
        ai.sennichite_detector.record_initial_position(&position);
        let trace = ai
            .forced_move_qsearch_leaf_trace(&mut position, root_move)
            .expect("forced qsearch should complete");

        assert_eq!(root_sfen, position.to_sfen_owned());
        assert_eq!(Some(root_move), trace.pv.first().copied());
        assert!(trace.pv.len() >= expected_min_pv);
        if let Some(leaf) = trace.leaf.as_ref() {
            let leaf_score = ai.evaluator.evaluate(leaf);
            let expected = if leaf.side_to_move() == root_turn {
                leaf_score
            } else {
                -leaf_score
            };
            assert_eq!(expected, trace.score);
        }
        (trace, immediate_child_sfen)
    }

    #[test]
    fn forced_qsearch_trace_returns_the_capture_evasion_leaf_for_both_sides() {
        let (black, black_child) =
            assert_forced_qsearch_leaf("9/9/4k4/4s4/4R4/9/9/9/4K4 b - 1", "5e5d", 2);
        assert!(black.has_exact_evaluation_leaf());
        let black_leaf = black.leaf.expect("exact black leaf");
        assert_ne!(black_child, black_leaf.to_sfen_owned());

        let (white, white_child) =
            assert_forced_qsearch_leaf("4k4/9/9/4r4/4S4/4K4/9/9/9 w - 1", "5d5e", 2);
        assert!(white.has_exact_evaluation_leaf());
        assert_ne!(
            white_child,
            white.leaf.expect("exact white leaf").to_sfen_owned()
        );
    }

    #[test]
    fn forced_qsearch_trace_handles_stand_pat_drop_and_promotion() {
        for (sfen, move_text) in [
            ("startpos", "7g7f"),
            ("4k4/9/9/9/9/9/9/9/4K4 b P 1", "P*5e"),
            ("4k4/9/9/4P4/9/9/9/9/4K4 b - 1", "5d5c+"),
        ] {
            let (trace, immediate_child) = assert_forced_qsearch_leaf(sfen, move_text, 1);
            assert_eq!(QsearchLeafKind::StaticEvaluation, trace.kind);
            assert!(trace.has_exact_evaluation_leaf());
            assert_eq!(
                immediate_child,
                trace.leaf.expect("stand-pat leaf").to_sfen_owned()
            );
        }
    }

    #[test]
    fn forced_qsearch_trace_classifies_a_mating_terminal_without_a_leaf() {
        let mut position =
            position_from_sfen_or_usi(V252_INCIDENT_POSITION).expect("valid incident position");
        let root_sfen = position.to_sfen_owned();
        let mating_move =
            parse_usi_move_for_color("S*5g", position.side_to_move()).expect("valid mating move");
        let mut ai = ShogiAI::<_, 256>::new(ZeroEvaluator);
        ai.reset_for_independent_search();
        ai.sennichite_detector.record_initial_position(&position);

        let trace = ai
            .forced_move_qsearch_leaf_trace(&mut position, mating_move)
            .expect("mating qsearch should complete");

        assert_eq!(QsearchLeafKind::Mate, trace.kind);
        assert!(trace.leaf.is_none());
        assert_eq!(Some(mating_move), trace.pv.first().copied());
        assert!(trace.score > MATE_SCORE - 16.0);
        assert_eq!(root_sfen, position.to_sfen_owned());
    }

    #[test]
    fn forced_qsearch_trace_classifies_repetition_without_a_leaf() {
        let mut position = Position::default();
        let root_sfen = position.to_sfen_owned();
        let root_move = position.legal_moves()[0];
        let mut child = position.clone();
        child.do_move(root_move);
        let mut ai = ShogiAI::<_, 256>::new(ZeroEvaluator);
        for _ in 0..3 {
            ai.sennichite_detector.record_position(&child);
            ai.sennichite_detector.record_initial_position(&position);
        }
        let history_len = ai.sennichite_detector.len();

        let trace = ai
            .forced_move_qsearch_leaf_trace(&mut position, root_move)
            .expect("repetition qsearch should complete");

        assert_eq!(QsearchLeafKind::Repetition, trace.kind);
        assert!(trace.leaf.is_none());
        assert_eq!(0.0, trace.score);
        assert_eq!(root_sfen, position.to_sfen_owned());
        assert_eq!(history_len, ai.sennichite_detector.len());
    }

    #[test]
    fn forced_qsearch_trace_restores_halfkp_incremental_context() {
        let path = std::env::temp_dir().join(format!(
            "forced_qsearch_trace_restores_halfkp_context_{}.bin",
            std::process::id()
        ));
        let mut file = File::create(&path).expect("create HalfKP fixture");
        file.write_all(HalfKpModel::MAGIC).unwrap();
        file.write_all(&1u32.to_le_bytes()).unwrap();
        file.write_all(&(HALFKP_HIDDEN as u32).to_le_bytes())
            .unwrap();
        file.write_all(&(HALFKP_INPUTS as u32).to_le_bytes())
            .unwrap();
        file.write_all(&(HALFKP_KING_BUCKETS as u32).to_le_bytes())
            .unwrap();
        file.write_all(&(HALFKP_PIECE_STATES as u32).to_le_bytes())
            .unwrap();
        file.write_all(&1000.0f32.to_le_bytes()).unwrap();
        for _ in 0..HALFKP_INPUTS * HALFKP_HIDDEN {
            file.write_all(&0.0f32.to_le_bytes()).unwrap();
        }
        for _ in 0..HALFKP_HIDDEN {
            file.write_all(&0.0f32.to_le_bytes()).unwrap();
        }
        for _ in 0..(HALFKP_HIDDEN * 2 + 1) {
            file.write_all(&0.0f32.to_le_bytes()).unwrap();
        }
        file.write_all(&0.5f32.to_le_bytes()).unwrap();
        drop(file);

        let model = HalfKpModel::load(&path).expect("load HalfKP fixture");
        std::fs::remove_file(&path).ok();
        let mut position = position_from_sfen_or_usi("9/9/4k4/4s4/4R4/9/9/9/4K4 b - 1")
            .expect("valid tactical fixture");
        let root_sfen = position.to_sfen_owned();
        let root_move =
            parse_usi_move_for_color("5e5d", position.side_to_move()).expect("valid move");
        let evaluator = EngineEvaluator::HalfKp(model);
        let direct_root_score = evaluator.evaluate(&position);
        let mut ai = ShogiAI::<_, 256>::new(evaluator);
        ai.reset_for_independent_search();
        ai.sennichite_detector.record_initial_position(&position);

        let trace = ai
            .forced_move_qsearch_leaf_trace(&mut position, root_move)
            .expect("forced qsearch should complete");

        assert!(trace.has_exact_evaluation_leaf());
        assert_eq!(root_sfen, position.to_sfen_owned());
        assert_eq!(direct_root_score, ai.evaluate_position(&position));
    }

    #[test]
    fn search_thread_count_resolves_auto_and_explicit_values() {
        let available = thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(256);

        assert_eq!(available, resolve_search_threads(0));
        assert_eq!(1, resolve_search_threads(1));
        assert_eq!(16, resolve_search_threads(16));
        assert_eq!(256, resolve_search_threads(usize::MAX));
    }

    #[test]
    fn one_thread_parallel_entry_matches_legacy_search() {
        let position = Position::default();
        let mut legacy_position = position.clone();
        let mut parallel_position = position;
        let mut legacy = ShogiAI::<_, 256>::new(ZeroEvaluator);
        let mut parallel = ShogiAI::<_, 256>::new(ZeroEvaluator);
        legacy.set_emit_info(false);
        parallel.set_emit_info(false);

        let legacy_move = legacy.find_best_move(&mut legacy_position, 4, None);
        let parallel_move = parallel.find_best_move_parallel(&mut parallel_position, 4, None, 1);

        assert_eq!(legacy_move, parallel_move);
        assert_eq!(legacy.nodes_searched(), parallel.nodes_searched());
        assert_eq!(
            legacy.last_completed_depth(),
            parallel.last_completed_depth()
        );
        assert_eq!(legacy.last_root_score(), parallel.last_root_score());
        assert_eq!(legacy.last_pv(), parallel.last_pv());
    }

    #[test]
    fn completed_search_exposes_root_score_and_pv() {
        let mut position = Position::default();
        let mut ai = ShogiAI::<_, 256>::new(ZeroEvaluator);
        ai.sennichite_detector.record_position(&position);
        let observed_depths = Arc::new(std::sync::Mutex::new(Vec::new()));
        let observer_depths = observed_depths.clone();
        ai.set_search_observer(Some(Arc::new(move |info: &SearchInfo| {
            observer_depths.lock().unwrap().push(info.depth);
        })));

        let outcome = ai.search(&mut position, SearchLimits::from_millis(2, None));
        let best_move = outcome
            .best_move()
            .expect("start position has a legal move");

        assert_eq!(2, ai.last_completed_depth());
        assert_eq!(Some(0.0), ai.last_root_score());
        assert_eq!(Some(best_move), ai.last_pv().first().copied());
        assert_eq!(vec![1, 2], *observed_depths.lock().unwrap());
        assert_eq!(ai.search_stats(), outcome.stats);
        assert_eq!(Some(0.0), outcome.root.as_ref().and_then(|root| root.score));
        assert!(!outcome.failed);
    }

    #[test]
    fn fixed_node_search_is_bounded_and_reproducible() {
        let original = Position::default();
        let limits = SearchLimits::new(8, None).with_max_nodes(256);
        let mut fingerprints = Vec::new();

        for _ in 0..2 {
            let mut position = original.clone();
            let mut ai = ShogiAI::<_, 256>::new(HashEvaluator);
            ai.set_emit_info(false);
            let outcome = ai.search(&mut position, limits);
            assert!(outcome.stats.nodes <= 256);
            assert_eq!(original.to_sfen_owned(), position.to_sfen_owned());
            fingerprints.push((
                outcome.best_move(),
                ai.last_completed_depth(),
                ai.last_root_score(),
                ai.last_pv().to_vec(),
                outcome.stats.nodes,
            ));
        }
        assert_eq!(fingerprints[0], fingerprints[1]);
    }

    #[test]
    fn fixed_node_search_does_not_commit_an_incomplete_iteration() {
        let mut baseline_position = Position::default();
        let mut baseline = ShogiAI::<_, 256>::new(HashEvaluator);
        baseline.set_emit_info(false);
        let completed = baseline.search(&mut baseline_position, SearchLimits::new(1, None));
        let depth_one_nodes = completed.stats.nodes;
        assert_eq!(1, baseline.last_completed_depth());

        let mut limited_position = Position::default();
        let mut limited = ShogiAI::<_, 256>::new(HashEvaluator);
        limited.set_emit_info(false);
        let limited_outcome = limited.search(
            &mut limited_position,
            SearchLimits::new(8, None).with_max_nodes(depth_one_nodes + 1),
        );
        assert!(limited_outcome.stats.nodes <= depth_one_nodes + 1);
        assert_eq!(1, limited.last_completed_depth());
        assert_eq!(completed.best_move(), limited_outcome.best_move());
        assert_eq!(baseline.last_root_score(), limited.last_root_score());
        assert_eq!(baseline.last_pv(), limited.last_pv());
    }

    #[test]
    fn fixed_node_search_rejects_parallel_execution() {
        let mut position = Position::default();
        let mut ai = ShogiAI::<_, 256>::new(ZeroEvaluator);
        let outcome = ai.search_parallel(
            &mut position,
            SearchLimits::new(4, None).with_max_nodes(100),
            2,
        );
        assert!(outcome.failed);
        assert!(outcome.best_move().is_none());
        assert_eq!(0, outcome.stats.nodes);
    }

    #[test]
    fn fixed_node_limit_applies_to_quiescence_nodes() {
        let mut position = Position::default();
        let mut ai = ShogiAI::<_, 256>::new(ZeroEvaluator);
        ai.node_limit = Some(1);
        let result = ai.quiescence_search(&mut position, f32::NEG_INFINITY, f32::INFINITY);
        assert!(result.is_some());
        assert_eq!(1, ai.nodes_searched());
        assert!(ai
            .quiescence_search(&mut position, f32::NEG_INFINITY, f32::INFINITY)
            .is_none());
        assert_eq!(1, ai.nodes_searched());
    }

    #[test]
    fn subtree_history_detects_fourth_occurrence_and_restores_on_undo() {
        let mut position =
            position_from_sfen_or_usi("4k4/9/9/9/9/9/9/9/4K4 b - 1").expect("valid position");
        let cycle = ["5i6i", "5a6a", "6i5i", "6a5a"]
            .map(|text| parse_usi_move_for_color(text, position.side_to_move()));
        let cycle = cycle.map(|mv| mv.expect("valid cycle move"));
        let mut history = GameHistory::new();
        history.record_initial_position(&position);
        for _ in 0..2 {
            for mv in cycle {
                let moved_by = position.side_to_move();
                position.do_move(mv);
                history.record_position_after_move(&position, moved_by);
            }
        }
        assert_eq!(3, history.get_position_count(&position));

        let mut ai = ShogiAI::<_, 256>::new(ZeroEvaluator);
        ai.sennichite_detector = history;
        for mv in cycle {
            let moved_by = position.side_to_move();
            ai.make_move(&mut position, mv);
            ai.sennichite_detector
                .record_position_after_move(&position, moved_by);
        }
        assert_eq!(Some(0.0), ai.sennichite_score(&position));

        for mv in cycle.into_iter().rev() {
            ai.sennichite_detector.unrecord_last_position();
            ai.undo_move(&mut position, mv);
        }
        assert_eq!(3, ai.sennichite_detector.get_position_count(&position));
        assert_eq!(None, ai.sennichite_score(&position));
    }

    #[test]
    fn parallel_search_returns_a_legal_move_and_restores_position() {
        let mut position = Position::default();
        let original_sfen = position.to_sfen_owned();
        let legal_moves = position.legal_moves();
        let mut ai = ShogiAI::<_, 256>::new(ZeroEvaluator);
        ai.set_emit_info(false);

        let best_move = ai
            .find_best_move_parallel(&mut position, 4, None, 4)
            .expect("parallel search should find a move");

        assert!(legal_moves.contains(&best_move));
        assert_eq!(original_sfen, position.to_sfen_owned());
        assert_eq!(4, ai.last_completed_depth());
    }

    #[test]
    fn parallel_search_recovers_from_worker_and_main_panics() {
        let mut position = Position::default();
        let original_sfen = position.to_sfen_owned();
        let legal_moves = position.legal_moves();
        let mut ai = ShogiAI::<_, 256>::new(PanicEvaluator);
        ai.set_emit_info(false);

        let best_move = ai
            .find_best_move_parallel(&mut position, 2, None, 4)
            .expect("panic recovery should return a legal fallback");

        assert!(legal_moves.contains(&best_move));
        assert!(ai.last_search_failed());
        assert_eq!(original_sfen, position.to_sfen_owned());
    }

    #[test]
    fn parallel_search_preserves_stop_requested_before_start() {
        let mut position = Position::default();
        let legal_moves = position.legal_moves();
        let stop_signal = Arc::new(AtomicBool::new(true));
        let mut ai = ShogiAI::<_, 256>::new(ZeroEvaluator);
        ai.set_emit_info(false);
        ai.set_stop_signal(Some(stop_signal.clone()));

        let best_move = ai
            .find_best_move_parallel(&mut position, 64, None, 4)
            .expect("pre-stopped search should return its legal fallback");

        assert!(legal_moves.contains(&best_move));
        assert_eq!(0, ai.last_completed_depth());
        assert!(stop_signal.load(Ordering::Relaxed));
    }

    #[test]
    fn v252_incident_parallel_search_keeps_the_mating_move() {
        let position =
            position_from_sfen_or_usi(V252_INCIDENT_POSITION).expect("valid incident position");
        let expected =
            parse_usi_move_for_color("S*5g", position.side_to_move()).expect("valid mating move");
        assert!(position.legal_moves().contains(&expected));

        let mut single_position = position.clone();
        let mut parallel_position = position;
        let mut single = ShogiAI::<_, 256>::new(ZeroEvaluator);
        let mut parallel = ShogiAI::<_, 256>::new(ZeroEvaluator);
        single.set_emit_info(false);
        parallel.set_emit_info(false);

        let single_move = single.find_best_move(&mut single_position, 3, None);
        assert_eq!(Some(expected), single_move);
        for _ in 0..8 {
            let original_sfen = parallel_position.to_sfen_owned();
            let parallel_move =
                parallel.find_best_move_parallel(&mut parallel_position, 3, None, 4);
            assert_eq!(single_move, parallel_move);
            assert_eq!(original_sfen, parallel_position.to_sfen_owned());
        }
    }

    #[test]
    fn v253_no_bestmove_position_returns_legal_move_with_four_threads() {
        let mut position =
            position_from_sfen_or_usi(V253_NO_BESTMOVE_POSITION).expect("valid incident position");
        let original_sfen = position.to_sfen_owned();
        let legal_moves = position.legal_moves();
        let mut ai = ShogiAI::<_, 256>::new(ZeroEvaluator);
        ai.set_emit_info(false);

        for _ in 0..8 {
            let best_move = ai
                .find_best_move_parallel(&mut position, 4, None, 4)
                .expect("incident position has a legal move");
            assert!(legal_moves.contains(&best_move));
            assert!(!ai.last_search_failed());
            assert_eq!(original_sfen, position.to_sfen_owned());
        }
    }

    #[test]
    fn four_thread_search_stress_keeps_windows_and_positions_valid() {
        for (index, sfen) in include_str!("../converted_records2016_10818.sfen")
            .lines()
            .step_by(419)
            .take(24)
            .enumerate()
        {
            let mut position =
                position_from_sfen_or_usi(sfen).expect("record position should be valid");
            let original_sfen = position.to_sfen_owned();
            let legal_moves = position.legal_moves();
            if legal_moves.is_empty() {
                continue;
            }

            let mut ai = ShogiAI::<_, 256>::new(HashEvaluator);
            ai.set_emit_info(false);
            let best_move = ai
                .find_best_move_parallel(&mut position, 8, Some(25), 4)
                .unwrap_or_else(|| panic!("sample {index} should return a legal move"));

            assert!(legal_moves.contains(&best_move), "sample {index}");
            assert!(!ai.last_search_failed(), "sample {index}");
            assert_eq!(original_sfen, position.to_sfen_owned(), "sample {index}");
        }
    }

    #[test]
    fn shared_transposition_table_handles_concurrent_access() {
        let table = Arc::new(SharedTranspositionTable::new());
        thread::scope(|scope| {
            for worker in 0..8u64 {
                let table = table.clone();
                scope.spawn(move || {
                    for index in 0..10_000u64 {
                        let hash = index.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ worker;
                        let entry = TranspositionEntry {
                            score: worker as f32,
                            depth: (index % 32) as u8,
                            node_type: NodeType::Exact,
                            best_move: None,
                            generation: 7,
                        };
                        table.insert(hash, entry);
                        if let Some(read) = table.get(hash) {
                            assert_eq!(7, read.generation);
                            assert!(read.score.is_finite());
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn displayed_pv_only_follows_legal_exact_matching_entries() {
        let root = Position::default();
        let first = root.legal_moves()[0];
        let mut child = root.clone();
        child.do_move(first);
        let reply = child.legal_moves()[0];
        let mut ai = ShogiAI::<_, 256>::new(ZeroEvaluator);
        ai.sennichite_detector.record_initial_position(&root);
        ai.start_time = Some(Instant::now());
        ai.last_completed_depth = 10;
        ai.last_root_score = Some(13.0);
        ai.last_pv = vec![first];
        for (mv, score, node_type, generation, extend) in [
            (reply, -13.0, NodeType::Exact, 0, true),
            (reply, 13.0, NodeType::Exact, 0, false),
            (reply, -13.0, NodeType::LowerBound, 0, false),
            (reply, -13.0, NodeType::Exact, 1, false),
            (first, -13.0, NodeType::Exact, 0, false),
        ] {
            ai.transposition_table.insert(
                child.key(),
                TranspositionEntry {
                    score,
                    depth: 9,
                    node_type,
                    best_move: Some(mv),
                    generation,
                },
            );
            let pv = ai.current_search_info(&root).unwrap().pv;
            assert_eq!(
                pv,
                if extend {
                    vec![first, reply]
                } else {
                    vec![first]
                }
            );
            assert_eq!(ai.last_pv(), &[first]);
            assert_eq!(ai.nodes_searched(), 0);
            assert_eq!(ai.sennichite_detector.len(), 1);
        }
    }
}
