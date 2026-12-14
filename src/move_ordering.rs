use crate::position_hash::{color_to_index, ZOBRIST_KEYS};
use crate::utils::get_piece_value;
use arrayvec::ArrayVec;
use shogi_core::{Color, Move, PieceKind, Square};
use shogi_lib::Position;
use std::collections::HashMap;
use std::sync::LazyLock;

struct ContinuationKeys {
    origins: [u16; Square::NUM],
    targets: [u16; Square::NUM],
    drops: [[u16; 2]; 7],
    promotion: u16,
}

fn fold_continuation_key(key: u64) -> u16 {
    (key ^ (key >> 40)) as u16
}

static CONTINUATION_KEYS: LazyLock<ContinuationKeys> = LazyLock::new(|| {
    let compact = |key: u64| fold_continuation_key(key.rotate_right(11));
    ContinuationKeys {
        origins: std::array::from_fn(|square| compact(ZOBRIST_KEYS.board[0][square][0])),
        targets: std::array::from_fn(|square| compact(ZOBRIST_KEYS.board[1][square][1])),
        drops: std::array::from_fn(|kind| {
            std::array::from_fn(|color| compact(ZOBRIST_KEYS.hand[kind][1][color]))
        }),
        promotion: compact(ZOBRIST_KEYS.side_to_move),
    }
});

fn board_piece_kind_index(kind: PieceKind) -> usize {
    match kind {
        PieceKind::Pawn => 0,
        PieceKind::Lance => 1,
        PieceKind::Knight => 2,
        PieceKind::Silver => 3,
        PieceKind::Gold => 4,
        PieceKind::Bishop => 5,
        PieceKind::Rook => 6,
        PieceKind::King => 7,
        PieceKind::ProPawn => 8,
        PieceKind::ProLance => 9,
        PieceKind::ProKnight => 10,
        PieceKind::ProSilver => 11,
        PieceKind::ProBishop => 12,
        PieceKind::ProRook => 13,
    }
}

fn hand_piece_kind_index(kind: PieceKind) -> usize {
    match kind {
        PieceKind::Pawn => 0,
        PieceKind::Lance => 1,
        PieceKind::Knight => 2,
        PieceKind::Silver => 3,
        PieceKind::Gold => 4,
        PieceKind::Bishop => 5,
        PieceKind::Rook => 6,
        _ => 0,
    }
}

fn hash_move(mv: Move) -> u64 {
    match mv {
        Move::Normal { from, to, promote } => {
            let from_idx = (from.index() - 1) as usize;
            let to_idx = (to.index() - 1) as usize;
            let from_key = ZOBRIST_KEYS.board[0][from_idx][0];
            let to_key = ZOBRIST_KEYS.board[1][to_idx][1];
            let promote_key = if promote {
                ZOBRIST_KEYS.side_to_move
            } else {
                0
            };
            from_key ^ to_key ^ promote_key
        }
        Move::Drop { piece, to } => {
            let to_idx = (to.index() - 1) as usize;
            let piece_idx = hand_piece_kind_index(piece.piece_kind());
            let drop_key = ZOBRIST_KEYS.hand[piece_idx][1][color_to_index(piece.color())];
            let to_key = ZOBRIST_KEYS.board[1][to_idx][1];
            drop_key ^ to_key
        }
    }
}

/// `PieceToHistory`テーブル
#[derive(Debug)]
struct PieceToHistory {
    history: [[[i32; 2]; 81]; 14],
}

impl Default for PieceToHistory {
    fn default() -> Self {
        Self {
            history: [[[0; 2]; 81]; 14],
        }
    }
}

impl PieceToHistory {
    fn get_score(&self, piece_kind: PieceKind, to_sq: Square, color: Color) -> i32 {
        let to_idx = (to_sq.index() - 1) as usize;
        let piece_idx = board_piece_kind_index(piece_kind);
        self.history[piece_idx][to_idx][color_to_index(color)]
    }

    fn update_score(&mut self, piece_kind: PieceKind, to_sq: Square, color: Color, delta: i32) {
        let to_idx = (to_sq.index() - 1) as usize;
        let piece_idx = board_piece_kind_index(piece_kind);
        self.history[piece_idx][to_idx][color_to_index(color)] += delta;
    }

    fn clear(&mut self) {
        self.history = [[[0; 2]; 81]; 14];
    }

    fn decay(&mut self) {
        for piece_table in self.history.iter_mut() {
            for square_table in piece_table.iter_mut() {
                for score in square_table.iter_mut() {
                    *score /= 2;
                }
            }
        }
    }
}

/// `ButterflyHistory`テーブル
#[derive(Debug)]
struct ButterflyHistory {
    history: [[[i32; 2]; 81]; 81],
}

impl Default for ButterflyHistory {
    fn default() -> Self {
        Self {
            history: [[[0; 2]; 81]; 81],
        }
    }
}

impl ButterflyHistory {
    fn get_score(&self, from_sq: Square, to_sq: Square, color: Color) -> i32 {
        let from_idx = (from_sq.index() - 1) as usize;
        let to_idx = (to_sq.index() - 1) as usize;
        self.history[from_idx][to_idx][color_to_index(color)]
    }

    fn update_score(&mut self, from_sq: Square, to_sq: Square, color: Color, delta: i32) {
        let from_idx = (from_sq.index() - 1) as usize;
        let to_idx = (to_sq.index() - 1) as usize;
        self.history[from_idx][to_idx][color_to_index(color)] += delta;
    }

    fn clear(&mut self) {
        self.history = [[[0; 2]; 81]; 81];
    }

    fn decay(&mut self) {
        for from_table in self.history.iter_mut() {
            for to_table in from_table.iter_mut() {
                for score in to_table.iter_mut() {
                    *score /= 2;
                }
            }
        }
    }
}

/// `CounterMoveHistory`テーブル
#[derive(Debug, Default)]
struct CounterMoveHistory {
    history: HashMap<u64, i32>,
}

impl CounterMoveHistory {
    fn get_score(&self, opponent_move: Move, best_move: Move) -> i32 {
        let key = hash_move(opponent_move) ^ hash_move(best_move);
        *self.history.get(&key).unwrap_or(&0)
    }

    fn update_score(&mut self, opponent_move: Move, best_move: Move, delta: i32) {
        let key = hash_move(opponent_move) ^ hash_move(best_move);
        *self.history.entry(key).or_insert(0) += delta;
    }

    fn clear(&mut self) {
        self.history.clear();
    }

    fn decay(&mut self) {
        for score in self.history.values_mut() {
            *score /= 2;
        }
    }
}

/// 将棋の指し手オーダリングを管理する構造体
#[derive(Debug, Default)]
pub struct MoveOrdering {
    piece_to_history: PieceToHistory,
    butterfly_history: ButterflyHistory,
    counter_move_history: CounterMoveHistory,
    continuation: Box<[i16]>,
}

impl MoveOrdering {
    pub fn new() -> Self {
        MoveOrdering::default()
    }

    /// 指し手にスコアを割り当てます。
    pub fn score_move(&self, current_move: &Move, position: &Position) -> i32 {
        self.score_move_with_counter(current_move, position, true)
    }

    pub fn score_move_without_counter(&self, current_move: &Move, position: &Position) -> i32 {
        self.score_move_with_counter(current_move, position, false)
    }

    fn score_move_with_counter(
        &self,
        current_move: &Move,
        position: &Position,
        include_counter: bool,
    ) -> i32 {
        let mut score = 0;
        let side_to_move = position.side_to_move();

        let (piece_kind, color) = match current_move {
            Move::Normal { from, .. } => {
                let piece = position.piece_at(*from).unwrap();
                (piece.piece_kind(), piece.color())
            }
            Move::Drop { piece, .. } => (piece.piece_kind(), piece.color()),
        };

        score += self
            .piece_to_history
            .get_score(piece_kind, current_move.to(), color);

        if let Some(from_sq) = current_move.from() {
            score += self
                .butterfly_history
                .get_score(from_sq, current_move.to(), side_to_move);
        }

        if include_counter {
            if let Some(op_move) = position.last_move() {
                score += self.counter_move_history.get_score(op_move, *current_move);
            }
        }

        if let Move::Normal { from, to, .. } = current_move {
            // 駒を取る手の場合、MVV-LVAスコアを加算
            if let (Some(victim), Some(attacker)) =
                (position.piece_at(*to), position.piece_at(*from))
            {
                score += get_piece_value(victim.piece_kind()) * 100
                    - get_piece_value(attacker.piece_kind());
            }
        }

        if let Move::Normal { promote, .. } = current_move {
            if *promote {
                score += 500;
            }
        }
        if let Move::Drop { .. } = current_move {
            score += 100;
        }

        score
    }

    fn continuation_index(previous: Move, current: Move) -> usize {
        let hash = hash_move(previous).rotate_left(19) ^ hash_move(current).rotate_right(11);
        (hash ^ (hash >> 40)) as usize & ((1 << 16) - 1)
    }

    pub(crate) fn score_with_continuation(&self, mv: &Move, position: &Position) -> i32 {
        let history = self.score_move_without_counter(mv, position);
        history
            + position.last_move().map_or(0, |previous| {
                let index = Self::continuation_index(previous, *mv);
                self.continuation
                    .get(index)
                    .map_or(0, |&score| i32::from(score))
            })
    }

    pub(crate) fn node_continuation_key(&self, position: &Position) -> Option<u16> {
        if self.continuation.is_empty() {
            return None;
        }
        position
            .last_move()
            .map(|previous| fold_continuation_key(hash_move(previous).rotate_left(19)))
    }

    pub(crate) fn score_node_move(
        &self,
        mv: Move,
        position: &Position,
        previous: Option<u16>,
    ) -> (i32, i32) {
        let to = mv.to().array_index();
        let (piece, shift, exchange, from_hash) = match mv {
            Move::Normal { from, to, promote } => {
                let piece = position.piece_at(from).expect("generated move source");
                let (capture, exchange) = position.piece_at(to).map_or((0, 0), |victim| {
                    let attacker_value = get_piece_value(piece.piece_kind());
                    let victim_value = get_piece_value(victim.piece_kind());
                    (
                        100 * victim_value - attacker_value,
                        victim_value - attacker_value,
                    )
                });
                let history = self
                    .butterfly_history
                    .get_score(from, to, position.side_to_move());
                let from_hash = previous.map_or(0, |_| {
                    CONTINUATION_KEYS.origins[from.array_index()]
                        ^ if promote {
                            CONTINUATION_KEYS.promotion
                        } else {
                            0
                        }
                });
                (
                    piece,
                    capture + history + if promote { 500 } else { 0 },
                    exchange,
                    from_hash,
                )
            }
            Move::Drop { piece, .. } => {
                let from_hash = previous.map_or(0, |_| {
                    CONTINUATION_KEYS.drops[hand_piece_kind_index(piece.piece_kind())]
                        [color_to_index(piece.color())]
                });
                (piece, 100, 0, from_hash)
            }
        };
        let piece_score = self.piece_to_history.history[board_piece_kind_index(piece.piece_kind())]
            [to][color_to_index(piece.color())];
        let continuation = previous.map_or(0, |parent| {
            let hash = parent ^ from_hash ^ CONTINUATION_KEYS.targets[to];
            i32::from(self.continuation[usize::from(hash)])
        });
        (shift + piece_score + continuation, exchange)
    }

    pub(crate) fn update_search_history(&mut self, mv: Move, position: &Position, delta: i32) {
        const MAX_HISTORY: i32 = 8000;
        fn apply(score: &mut i32, delta: i32) {
            *score += delta - *score * delta.abs() / MAX_HISTORY;
        }

        let piece = match mv {
            Move::Normal { from, .. } => position.piece_at(from).unwrap(),
            Move::Drop { piece, .. } => piece,
        };
        let color = color_to_index(piece.color());
        let piece_kind = board_piece_kind_index(piece.piece_kind());
        let to = mv.to().array_index();
        apply(
            &mut self.piece_to_history.history[piece_kind][to][color],
            delta,
        );

        if let Some(from) = mv.from() {
            apply(
                &mut self.butterfly_history.history[from.array_index()][to][color],
                delta,
            );
        }
        if let Some(previous) = position.last_move() {
            if self.continuation.is_empty() {
                self.continuation = vec![0; 1 << 16].into_boxed_slice();
            }
            let index = Self::continuation_index(previous, mv);
            let mut score = i32::from(self.continuation[index]);
            apply(&mut score, delta);
            self.continuation[index] = score as i16;
        }
    }

    /// 指し手のリストをスコアに基づいてソートします。
    pub fn sort_moves(&self, moves: &mut ArrayVec<Move, 593>, position: &Position) {
        moves.sort_unstable_by_key(|m| -self.score_move(m, position));
    }

    /// 履歴テーブルを更新します。
    pub fn update_history(&mut self, good_move: &Move, position: &Position, delta: i32) {
        let (piece_kind, color) = match good_move {
            Move::Normal { from, .. } => {
                let piece = position.piece_at(*from).unwrap();
                (piece.piece_kind(), piece.color())
            }
            Move::Drop { piece, .. } => (piece.piece_kind(), piece.color()),
        };
        self.piece_to_history
            .update_score(piece_kind, good_move.to(), color, delta);

        if let Some(from_sq) = good_move.from() {
            self.butterfly_history.update_score(
                from_sq,
                good_move.to(),
                position.side_to_move(),
                delta,
            );
        }

        if let Some(op_move) = position.last_move() {
            self.counter_move_history
                .update_score(op_move, *good_move, delta);
        }
    }

    /// すべての履歴テーブルをクリアします。
    pub fn clear(&mut self) {
        self.piece_to_history.clear();
        self.butterfly_history.clear();
        self.counter_move_history.clear();
        self.continuation.fill(0);
    }

    /// すべての履歴テーブルのスコアを減衰させます。
    pub fn decay(&mut self) {
        self.piece_to_history.decay();
        self.butterfly_history.decay();
        self.counter_move_history.decay();
        for score in &mut self.continuation {
            *score /= 2;
        }
    }
}
