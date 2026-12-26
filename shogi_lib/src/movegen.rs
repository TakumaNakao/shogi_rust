use crate::bitboard::{Bitboard, Occupied};
use crate::tables::{ATTACK_TABLE, BETWEEN_TABLE, FILES, PROMOTABLE, RELATIVE_RANKS};
use crate::Position;
use arrayvec::ArrayVec;
use shogi_core::{Color, Hand, Move, Piece, PieceKind, Square};

const MAX_LEGAL_MOVES: usize = 593;

impl Position {
    /// Local relationships for ordering non-captures without promotion or check.
    /// The caller supplies a legal quiet move in this position. The 15 indices
    /// correspond to the recorded-move model used by selective search.
    pub fn quiet_patterns(&self, mv: Move) -> [u16; 15] {
        let side = self.side_to_move();
        let to = mv.to();
        let (piece, from, drop) = match mv {
            Move::Normal { from, .. } => (self.piece_at(from).unwrap(), from, 0),
            Move::Drop { piece, .. } => (piece, to, 1),
        };
        let kind = piece.piece_kind();
        let atom = kind.array_index() as u16 + 14 * drop;
        let occ = self.occupied_bitboard() & !Bitboard::single(from);
        let attacks = ATTACK_TABLE.attack(kind, to, side, &occ);
        let targets = attacks & self.player_bitboard(side.flip());
        let best = |pieces: Bitboard| {
            let mut prize = 0;
            for sq in pieces {
                let code = match self.piece_at(sq).unwrap().piece_kind() {
                    PieceKind::Pawn => 1,
                    PieceKind::Lance | PieceKind::Knight => 2,
                    PieceKind::Bishop | PieceKind::ProBishop => 5,
                    PieceKind::Rook | PieceKind::ProRook => 6,
                    PieceKind::King => 7,
                    PieceKind::Gold | PieceKind::Silver => 4,
                    _ => 3,
                };
                prize = prize.max(code);
            }
            prize
        };
        let us = self.king_position(side).unwrap_or(to);
        let them = self.king_position(side.flip()).unwrap_or(to);
        let from_danger = drop == 0 && !self.attackers_to(side.flip(), from, &occ).is_empty();
        let defenders = (self.attackers_to(side, to, &occ) & occ).count().min(2) as u16;
        let attackers = self.attackers_to(side.flip(), to, &occ).count().min(2) as u16;
        let danger = defenders + attackers * 3 + u16::from(from_danger) * 9;
        let prev = self.last_move().map(|m| m.to());
        let hit_last = prev.is_some_and(|sq| attacks.contains(sq));
        let last = prev.unwrap_or(them);
        let rank = |s: Square| {
            if side == Color::Black {
                u16::from(s.rank()) - 1
            } else {
                9 - u16::from(s.rank())
            }
        };
        let dx = |a: Square, b: Square| u16::from(a.file().abs_diff(b.file()));
        let d = |a: Square, b: Square| dx(a, b).max(rank(a).abs_diff(rank(b)));
        let rel = |a: Square, b: Square| dx(a, b) * 17 + 8 + rank(a) - rank(b);
        let hand = drop * 81;
        let file = to.file().min(10 - to.file()) as u16 - 1;
        let threat = best(targets) + 8 * u16::from(hit_last) + 16 * u16::from(targets.count() >= 2);
        let own_area = ATTACK_TABLE.ou.attack(us, side);
        let their_area = ATTACK_TABLE.ou.attack(them, side.flip());
        let cover = (attacks & own_area).count().min(3) as u16;
        let pressure = (attacks & their_area).count().min(3) as u16;
        let near = cover * 4 + pressure;
        let zone = (self.ply() / 40).min(3);
        let contacts = (attacks & self.player_bitboard(side) & occ).count().min(3) as u16;
        [
            162 * atom + hand + 9 * file + rank(to),
            5000 + 153 * atom + rel(to, from),
            10000 + 153 * atom + rel(to, us),
            15000 + 153 * atom + rel(to, them),
            20000 + 153 * atom + rel(to, last),
            25000 + 18 * atom + danger,
            26000 + 32 * atom + threat,
            27000 + 18 * threat + danger,
            28000 + 16 * atom + near,
            29000 + 16 * threat + near,
            30000 + 36 * atom + 9 * zone + rank(to),
            32000 + 81 * atom + d(to, us) * 9 + d(from, us),
            35000 + 81 * atom + d(to, them) * 9 + d(from, them),
            38000 + 81 * atom + d(to, last) * 9 + d(from, last),
            41000 + 72 * atom + 18 * contacts + danger,
        ]
    }

    /// Legal noncapturing pawn, rook and bishop promotions that do not
    /// give check. Evasions are already handled by the full move generator.
    pub fn quiet_promotions(&self) -> ArrayVec<Move, MAX_LEGAL_MOVES> {
        let mut moves = ArrayVec::new();
        if self.in_check() {
            return moves;
        }
        let empty = !self.occupied_bitboard();
        self.generate_for_fu(&mut moves, &empty);
        self.generate_for_hi(&mut moves, &empty);
        self.generate_for_ka(&mut moves, &empty);
        moves.retain(|mv| {
            matches!(mv, Move::Normal { promote: true, .. })
                && self.is_legal(*mv)
                && !self.is_check_move(*mv)
        });
        moves
    }

    pub fn legal_moves(&self) -> ArrayVec<Move, MAX_LEGAL_MOVES> {
        let mut av = ArrayVec::new();
        if self.in_check() {
            self.generate_evasions(&mut av);
        } else {
            self.generate_all(&mut av);
        }

        let mut i = 0;
        while i != av.len() {
            if self.is_legal(av[i]) {
                i += 1;
            } else {
                av.swap_remove(i);
            }
        }
        av
    }

    /// Validate an individual candidate without generating the other moves.
    pub fn is_legal_out_of_check_move(&self, mv: Move) -> bool {
        if self.in_check() {
            return false;
        }
        let side = self.side_to_move();
        let target = mv.to();
        if self.player_bitboard(side).contains(target) {
            return false;
        }
        let rank = RELATIVE_RANKS[target.array_index()][side.array_index()];
        let allows_unpromoted = |kind| match kind {
            PieceKind::Pawn | PieceKind::Lance => rank > 1,
            PieceKind::Knight => rank > 2,
            _ => true,
        };

        match mv {
            Move::Normal { from, promote, .. } => {
                let Some(piece) = self.piece_at(from).filter(|piece| piece.color() == side) else {
                    return false;
                };
                let kind = piece.piece_kind();
                if promote {
                    if kind.promote().is_none()
                        || !(PROMOTABLE[target.array_index()][side.array_index()]
                            || PROMOTABLE[from.array_index()][side.array_index()])
                    {
                        return false;
                    }
                } else if !allows_unpromoted(kind) {
                    return false;
                }
                ATTACK_TABLE
                    .attack(kind, from, side, &self.occupied_bitboard())
                    .contains(target)
                    && self.is_legal(mv)
            }
            Move::Drop { piece, .. } => {
                let kind = piece.piece_kind();
                if piece.color() != side
                    || self.piece_at(target).is_some()
                    || self.hand(side).count(kind).unwrap_or(0) == 0
                    || !allows_unpromoted(kind)
                {
                    return false;
                }
                if kind != PieceKind::Pawn {
                    return true;
                }
                let file = FILES[usize::from(target.file())];
                let own_pawns = self.player_bitboard(side) & self.piece_kind_bitboard(kind);
                (own_pawns & file).is_empty()
                    && !(self.is_check_move(mv) && self.is_pawn_drop_mate(target))
            }
        }
    }

    pub fn legal_quiescence_moves(&self) -> ArrayVec<Move, MAX_LEGAL_MOVES> {
        self.legal_quiescence_moves_with_generated_count().0
    }

    pub fn legal_quiescence_moves_with_generated_count(
        &self,
    ) -> (ArrayVec<Move, MAX_LEGAL_MOVES>, usize) {
        let mut av = self.legal_moves();
        let generated = av.len();
        av.retain(|m| {
            if let Move::Normal { to, .. } = *m {
                self.piece_at(to).is_some() || self.is_check_move(*m)
            } else {
                self.is_check_move(*m)
            }
        });
        (av, generated)
    }

    /// Generate captures and checks directly outside check. Restrict checking
    /// drops to their reverse attack masks before applying drop legality.
    pub fn legal_tactical_moves_with_drop_checks(
        &self,
        include_checking_drops: bool,
    ) -> (ArrayVec<Move, MAX_LEGAL_MOVES>, usize) {
        self.legal_tactical_moves(include_checking_drops, false)
    }

    /// Generate tactical moves using piece-specific destination masks.
    pub fn legal_tactical_moves_fast(
        &self,
        include_checking_drops: bool,
    ) -> (ArrayVec<Move, MAX_LEGAL_MOVES>, usize) {
        self.legal_tactical_moves(include_checking_drops, true)
    }

    fn legal_tactical_moves(
        &self,
        include_checking_drops: bool,
        prefilter: bool,
    ) -> (ArrayVec<Move, MAX_LEGAL_MOVES>, usize) {
        let side = self.side_to_move();
        let occupied = self.occupied_bitboard();
        let Some(king) = self.king_position(side.flip()).filter(|&king| {
            !self.in_check() && self.attackers_to(side, king, &occupied).is_empty()
        }) else {
            let (mut moves, count) = self.legal_quiescence_moves_with_generated_count();
            if !include_checking_drops && !self.in_check() {
                moves.retain(|m| m.from().is_some());
            }
            return (moves, count);
        };
        let mut moves = ArrayVec::new();
        let own = self.player_bitboard(side);
        if prefilter && (self.pinned(side.flip()) & own).is_empty() {
            let capture = self.player_bitboard(side.flip());
            let checks = self.check_targets();
            let for_kind = |kind: PieceKind| {
                let promoted = kind
                    .promote()
                    .map_or(Bitboard::empty(), |piece| checks[piece.array_index()]);
                (capture | checks[kind.array_index()] | promoted) & !own
            };
            self.generate_for_fu(&mut moves, &for_kind(PieceKind::Pawn));
            self.generate_for_ky(&mut moves, &for_kind(PieceKind::Lance));
            self.generate_for_ke(&mut moves, &for_kind(PieceKind::Knight));
            self.generate_for_gi(&mut moves, &for_kind(PieceKind::Silver));
            self.generate_for_ka(&mut moves, &for_kind(PieceKind::Bishop));
            self.generate_for_hi(&mut moves, &for_kind(PieceKind::Rook));
            self.generate_for_ki(&mut moves, &for_kind(PieceKind::Gold));
            self.generate_for_ou(&mut moves, &for_kind(PieceKind::King));
            self.generate_for_um(&mut moves, &for_kind(PieceKind::ProBishop));
            self.generate_for_ry(&mut moves, &for_kind(PieceKind::ProRook));
        } else {
            self.generate_board_moves(&mut moves, &!own);
        }
        let generated_board_moves = moves.len();
        moves.retain(|m| {
            (self.piece_at(m.to()).is_some() || self.is_check_move(*m)) && self.is_legal(*m)
        });
        let legal_board_moves = moves.len();
        if include_checking_drops {
            self.generate_filtered_drops(&mut moves, &!occupied, Some((king, occupied)));
        }
        let generated = generated_board_moves + moves.len() - legal_board_moves;
        (moves, generated)
    }

    pub fn legal_capture_moves_with_generated_count(
        &self,
    ) -> (ArrayVec<Move, MAX_LEGAL_MOVES>, usize) {
        if self.in_check() {
            let mut av = self.legal_moves();
            let generated = av.len();
            av.retain(|m| {
                if let Move::Normal { to, .. } = *m {
                    self.piece_at(to).is_some()
                } else {
                    false
                }
            });
            return (av, generated);
        }

        let target = self.player_bitboard(self.side_to_move().flip());
        let mut av = ArrayVec::new();
        self.generate_for_fu(&mut av, &target);
        self.generate_for_ky(&mut av, &target);
        self.generate_for_ke(&mut av, &target);
        self.generate_for_gi(&mut av, &target);
        self.generate_for_ka(&mut av, &target);
        self.generate_for_hi(&mut av, &target);
        self.generate_for_ki(&mut av, &target);
        self.generate_for_ou(&mut av, &target);
        self.generate_for_um(&mut av, &target);
        self.generate_for_ry(&mut av, &target);

        let generated = av.len();
        av.retain(|m| self.is_legal(*m));
        (av, generated)
    }

    /// Reports attacks on a legal capture's target after its source is vacated.
    /// Pinned defenders still count here, so an empty set rules out a recapture.
    pub fn has_pseudo_recapture_after_capture(&self, from: Square, to: Square) -> bool {
        let occupied = self.occupied_bitboard() & !Bitboard::single(from);
        !self
            .attackers_to(self.side_to_move().flip(), to, &occupied)
            .is_empty()
    }

    fn exchange_start(
        &self,
        mv: Move,
        value: &impl Fn(PieceKind) -> i32,
    ) -> Option<(Square, Square, PieceKind, i32)> {
        let Move::Normal { from, to, promote } = mv else {
            return None;
        };
        let captured = self.piece_at(to)?.piece_kind();
        let mover = self.piece_at(from)?.piece_kind();
        let arrival = if promote { mover.promote()? } else { mover };
        let gain =
            value(captured) + value(captured.unpromote().unwrap_or(captured)) + value(arrival)
                - value(mover);
        Some((from, to, arrival, gain))
    }

    fn exchange_reply(
        &self,
        side: Color,
        to: Square,
        occupied: Bitboard,
        value: &impl Fn(PieceKind) -> i32,
    ) -> Option<(PieceKind, i32, Bitboard)> {
        let target = Bitboard::single(to);
        let mut next = None;
        let mut cheapest = i32::MAX;
        for source in self.attackers_to(side, to, &occupied) & occupied & !target {
            let kind = self.piece_at(source).unwrap().piece_kind();
            let arrival = if PROMOTABLE[source.array_index()][side.array_index()]
                || PROMOTABLE[to.array_index()][side.array_index()]
            {
                kind.promote().unwrap_or(kind)
            } else {
                kind
            };
            let cost = value(kind) + value(kind.unpromote().unwrap_or(kind));
            if cost >= cheapest {
                continue;
            }
            let next_occupied = occupied & !Bitboard::single(source);
            let king = if kind == PieceKind::King {
                Some(to)
            } else {
                self.king_position(side)
            };
            if let Some(king) = king {
                let attacks = self.attackers_to(side.flip(), king, &next_occupied);
                if !(attacks & next_occupied & !target).is_empty() {
                    continue;
                }
            }
            cheapest = cost;
            next = Some((arrival, value(arrival) - value(kind), next_occupied));
        }
        next
    }

    /// Material gained in a one-square capture sequence. Each side may decline
    /// the recapture, with the least valuable available attacker used.
    pub fn capture_exchange_value(
        &self,
        mv: Move,
        value: impl Fn(PieceKind) -> i32,
    ) -> Option<i32> {
        let (from, to, mut occupant, initial_gain) = self.exchange_start(mv, &value)?;
        let mut gains = [0; 40];
        gains[0] = initial_gain;
        let mut count = 0;
        let mut occupied = self.occupied_bitboard() & !Bitboard::single(from);
        let mut side = self.side_to_move().flip();
        while occupant != PieceKind::King && count + 1 < gains.len() {
            let Some((arriving, promotion_gain, next_occupied)) =
                self.exchange_reply(side, to, occupied, &value)
            else {
                break;
            };
            count += 1;
            let stake = value(occupant) + value(occupant.unpromote().unwrap_or(occupant));
            gains[count] = stake + promotion_gain - gains[count - 1];
            occupied = next_occupied;
            occupant = arriving;
            side = side.flip();
        }
        while count > 0 {
            gains[count - 1] = gains[count - 1].min(-gains[count]);
            count -= 1;
        }
        Some(gains[0])
    }

    /// Estimate net material after a legal move, allowing either side to stop
    /// trading on the target. This is only a move-ordering heuristic.
    pub fn move_exchange_loses(
        &self,
        mv: Move,
        threshold: i32,
        value: impl Fn(PieceKind) -> i32,
    ) -> bool {
        let to = mv.to();
        let mut occupied = self.occupied_bitboard() | Bitboard::single(to);
        let (mut occupant, initial_gain) = match mv {
            Move::Normal { from, promote, .. } => {
                occupied &= !Bitboard::single(from);
                let mover = self.piece_at(from).unwrap().piece_kind();
                let arriving = if promote {
                    mover.promote().unwrap()
                } else {
                    mover
                };
                let captured = self.piece_at(to).map_or(0, |piece| {
                    let k = piece.piece_kind();
                    value(k) + value(k.unpromote().unwrap_or(k))
                });
                (arriving, captured + value(arriving) - value(mover))
            }
            Move::Drop { piece, .. } => (piece.piece_kind(), 0),
        };
        let mut balance = initial_gain;
        let own = self.side_to_move();
        let mut side = own.flip();
        for _ in 0..39 {
            if (side == own) == (balance >= threshold) || occupant == PieceKind::King {
                break;
            }
            let Some((arriving, promotion_gain, next_occupied)) =
                self.exchange_reply(side, to, occupied, &value)
            else {
                break;
            };
            let stake = value(occupant) + value(occupant.unpromote().unwrap_or(occupant));
            let change = stake + promotion_gain;
            balance += if side == own { change } else { -change };
            occupied = next_occupied;
            occupant = arriving;
            side = side.flip();
        }
        balance < threshold
    }

    /// Test the same exchange against a threshold, stopping as soon as either
    /// player can guarantee the threshold comparison by declining a capture.
    pub fn capture_exchange_at_least(
        &self,
        mv: Move,
        threshold: i32,
        value: impl Fn(PieceKind) -> i32,
    ) -> Option<bool> {
        let (from, to, mut occupant, mut balance) = self.exchange_start(mv, &value)?;
        let initial_side = self.side_to_move();
        let mut side = initial_side.flip();
        let mut occupied = self.occupied_bitboard() & !Bitboard::single(from);
        for _ in 0..39 {
            let original_to_move = side == initial_side;
            if original_to_move && balance >= threshold {
                return Some(true);
            }
            if !original_to_move && balance < threshold {
                return Some(false);
            }
            if occupant == PieceKind::King {
                break;
            }
            let Some((arriving, promotion_gain, next_occupied)) =
                self.exchange_reply(side, to, occupied, &value)
            else {
                break;
            };
            let stake = value(occupant) + value(occupant.unpromote().unwrap_or(occupant));
            let change = stake + promotion_gain;
            if original_to_move {
                balance += change;
            } else {
                balance -= change;
            }
            occupied = next_occupied;
            occupant = arriving;
            side = side.flip();
        }
        Some(balance >= threshold)
    }

    pub fn has_legal_evasion(&self) -> bool {
        if !self.in_check() {
            return true;
        }

        let c = self.side_to_move();
        let king = self.king_position(c).unwrap();
        let occupied = self.occupied_bitboard();
        let mut checkers_attacks = Bitboard::empty();
        let mut checkers_count = 0;
        for ch in self.checkers() {
            let pk = self.piece_at(ch).unwrap().piece_kind();
            if pk == PieceKind::ProRook && ch.file() != king.file() && ch.rank() != king.rank() {
                checkers_attacks |= ATTACK_TABLE.hi.attack(ch, &occupied);
            } else {
                checkers_attacks |= ATTACK_TABLE.pseudo_attack(pk, ch, c.flip());
            }
            checkers_count += 1;
        }

        let mut av = ArrayVec::new();
        for to in ATTACK_TABLE.ou.attack(king, c) & !self.player_bitboard(c) & !checkers_attacks {
            av.push(Move::Normal {
                from: king,
                to,
                promote: false,
            });
        }
        if av.iter().any(|&mv| self.is_legal(mv)) {
            return true;
        }
        if checkers_count > 1 {
            return false;
        }

        let ch = self.checkers().into_iter().next().unwrap();
        let target_drop = BETWEEN_TABLE[ch.array_index()][king.array_index()];
        let target_move = target_drop | self.checkers();

        macro_rules! generate_and_check {
            ($generator:ident, $target:expr) => {{
                av.clear();
                self.$generator(&mut av, $target);
                if av.iter().any(|&mv| self.is_legal(mv)) {
                    return true;
                }
            }};
        }

        generate_and_check!(generate_for_fu, &target_move);
        generate_and_check!(generate_for_ky, &target_move);
        generate_and_check!(generate_for_ke, &target_move);
        generate_and_check!(generate_for_gi, &target_move);
        generate_and_check!(generate_for_ka, &target_move);
        generate_and_check!(generate_for_hi, &target_move);
        generate_and_check!(generate_for_ki, &target_move);
        generate_and_check!(generate_for_um, &target_move);
        generate_and_check!(generate_for_ry, &target_move);
        if !target_drop.is_empty() {
            generate_and_check!(generate_drop, &target_drop);
        }

        false
    }

    /// Generate moves.
    fn generate_all(&self, av: &mut ArrayVec<Move, MAX_LEGAL_MOVES>) {
        let target = !self.player_bitboard(self.side_to_move());
        self.generate_board_moves(av, &target);
        self.generate_drop(av, &!self.occupied_bitboard());
    }

    fn generate_board_moves(&self, av: &mut ArrayVec<Move, MAX_LEGAL_MOVES>, target: &Bitboard) {
        self.generate_for_fu(av, target);
        self.generate_for_ky(av, target);
        self.generate_for_ke(av, target);
        self.generate_for_gi(av, target);
        self.generate_for_ka(av, target);
        self.generate_for_hi(av, target);
        self.generate_for_ki(av, target);
        self.generate_for_ou(av, target);
        self.generate_for_um(av, target);
        self.generate_for_ry(av, target);
    }
    /// Generate moves to evade check, optimized using AttackInfo.
    fn generate_evasions(&self, av: &mut ArrayVec<Move, MAX_LEGAL_MOVES>) {
        let c = self.side_to_move();
        let king = self.king_position(c).unwrap();
        let mut checkers_attacks = Bitboard::empty();
        let mut checkers_count = 0;
        for ch in self.checkers() {
            let pk = self.piece_at(ch).unwrap().piece_kind();
            // 龍が斜め位置から王手している場合のみ、他の駒の裏に逃がれることができる可能性がある
            if pk == PieceKind::ProRook && ch.file() != king.file() && ch.rank() != king.rank() {
                checkers_attacks |= ATTACK_TABLE.hi.attack(ch, &self.occupied_bitboard());
            } else {
                checkers_attacks |= ATTACK_TABLE.pseudo_attack(pk, ch, c.flip());
            }
            checkers_count += 1;
        }
        for to in ATTACK_TABLE.ou.attack(king, c) & !self.player_bitboard(c) & !checkers_attacks {
            av.push(Move::Normal {
                from: king,
                to,
                promote: false,
            });
        }
        // 両王手の場合は玉が逃げるしかない
        if checkers_count > 1 {
            return;
        }
        let ch = self.checkers().into_iter().next().unwrap();
        let target_drop = BETWEEN_TABLE[ch.array_index()][king.array_index()];
        let target_move = target_drop | self.checkers();
        self.generate_for_fu(av, &target_move);
        self.generate_for_ky(av, &target_move);
        self.generate_for_ke(av, &target_move);
        self.generate_for_gi(av, &target_move);
        self.generate_for_ka(av, &target_move);
        self.generate_for_hi(av, &target_move);
        self.generate_for_ki(av, &target_move);
        self.generate_for_um(av, &target_move);
        self.generate_for_ry(av, &target_move);
        if !target_drop.is_empty() {
            // No need to exclude occupied bitboard: Existence of cells between attacker and king is given.
            self.generate_drop(av, &target_drop);
        }
    }
    fn generate_for_fu(&self, av: &mut ArrayVec<Move, MAX_LEGAL_MOVES>, target: &Bitboard) {
        let c = self.side_to_move();
        let (to_bb, delta) = [
            (self.piece_bitboard(Piece::B_P).shr(), 1),
            (self.piece_bitboard(Piece::W_P).shl(), !0),
        ][c.array_index()];
        for to in to_bb & target {
            let from = unsafe { Square::from_u8_unchecked(to.index().wrapping_add(delta)) };
            if PROMOTABLE[to.array_index()][c.array_index()] {
                av.push(Move::Normal {
                    from,
                    to,
                    promote: true,
                });
                if RELATIVE_RANKS[to.array_index()][c.array_index()] > 1 {
                    av.push(Move::Normal {
                        from,
                        to,
                        promote: false,
                    });
                }
            } else {
                av.push(Move::Normal {
                    from,
                    to,
                    promote: false,
                });
            }
        }
    }
    fn generate_for_ky(&self, av: &mut ArrayVec<Move, MAX_LEGAL_MOVES>, target: &Bitboard) {
        let c = self.side_to_move();
        for from in self.player_bitboard(c) & self.piece_kind_bitboard(PieceKind::Lance) {
            for to in ATTACK_TABLE.ky.attack(from, c, &self.occupied_bitboard()) & target {
                if PROMOTABLE[to.array_index()][c.array_index()] {
                    av.push(Move::Normal {
                        from,
                        to,
                        promote: true,
                    });
                    if RELATIVE_RANKS[to.array_index()][c.array_index()] > 1 {
                        av.push(Move::Normal {
                            from,
                            to,
                            promote: false,
                        });
                    }
                } else {
                    av.push(Move::Normal {
                        from,
                        to,
                        promote: false,
                    });
                }
            }
        }
    }
    fn generate_for_ke(&self, av: &mut ArrayVec<Move, MAX_LEGAL_MOVES>, target: &Bitboard) {
        let c = self.side_to_move();
        for from in self.player_bitboard(c) & self.piece_kind_bitboard(PieceKind::Knight) {
            for to in ATTACK_TABLE.ke.attack(from, c) & target {
                if PROMOTABLE[to.array_index()][c.array_index()] {
                    av.push(Move::Normal {
                        from,
                        to,
                        promote: true,
                    });
                    if RELATIVE_RANKS[to.array_index()][c.array_index()] > 2 {
                        av.push(Move::Normal {
                            from,
                            to,
                            promote: false,
                        });
                    }
                } else {
                    av.push(Move::Normal {
                        from,
                        to,
                        promote: false,
                    });
                }
            }
        }
    }
    fn generate_for_gi(&self, av: &mut ArrayVec<Move, MAX_LEGAL_MOVES>, target: &Bitboard) {
        let c = self.side_to_move();
        for from in self.player_bitboard(c) & self.piece_kind_bitboard(PieceKind::Silver) {
            let from_is_opponent_field = PROMOTABLE[from.array_index()][c.array_index()];
            for to in ATTACK_TABLE.gi.attack(from, c) & target {
                av.push(Move::Normal {
                    from,
                    to,
                    promote: false,
                });
                if from_is_opponent_field || PROMOTABLE[to.array_index()][c.array_index()] {
                    av.push(Move::Normal {
                        from,
                        to,
                        promote: true,
                    });
                }
            }
        }
    }
    fn generate_for_ka(&self, av: &mut ArrayVec<Move, MAX_LEGAL_MOVES>, target: &Bitboard) {
        let c = self.side_to_move();
        for from in self.player_bitboard(c) & self.piece_kind_bitboard(PieceKind::Bishop) {
            let from_is_opponent_field = PROMOTABLE[from.array_index()][c.array_index()];
            for to in ATTACK_TABLE.ka.attack(from, &self.occupied_bitboard()) & target {
                av.push(Move::Normal {
                    from,
                    to,
                    promote: false,
                });
                if from_is_opponent_field || PROMOTABLE[to.array_index()][c.array_index()] {
                    av.push(Move::Normal {
                        from,
                        to,
                        promote: true,
                    });
                }
            }
        }
    }
    fn generate_for_hi(&self, av: &mut ArrayVec<Move, MAX_LEGAL_MOVES>, target: &Bitboard) {
        let c = self.side_to_move();
        for from in self.player_bitboard(c) & self.piece_kind_bitboard(PieceKind::Rook) {
            let from_is_opponent_field = PROMOTABLE[from.array_index()][c.array_index()];
            for to in ATTACK_TABLE.hi.attack(from, &self.occupied_bitboard()) & target {
                av.push(Move::Normal {
                    from,
                    to,
                    promote: false,
                });
                if from_is_opponent_field || PROMOTABLE[to.array_index()][c.array_index()] {
                    av.push(Move::Normal {
                        from,
                        to,
                        promote: true,
                    });
                }
            }
        }
    }
    // Generate moves of pieces which moves like KI
    fn generate_for_ki(&self, av: &mut ArrayVec<Move, MAX_LEGAL_MOVES>, target: &Bitboard) {
        let c = self.side_to_move();
        for from in (self.piece_kind_bitboard(PieceKind::Gold)
            | self.piece_kind_bitboard(PieceKind::ProPawn)
            | self.piece_kind_bitboard(PieceKind::ProLance)
            | self.piece_kind_bitboard(PieceKind::ProKnight)
            | self.piece_kind_bitboard(PieceKind::ProSilver))
            & self.player_bitboard(c)
        {
            for to in ATTACK_TABLE.ki.attack(from, c) & target {
                av.push(Move::Normal {
                    from,
                    to,
                    promote: false,
                });
            }
        }
    }
    fn generate_for_ou(&self, av: &mut ArrayVec<Move, MAX_LEGAL_MOVES>, target: &Bitboard) {
        let c = self.side_to_move();
        for from in self.player_bitboard(c) & self.piece_kind_bitboard(PieceKind::King) {
            for to in ATTACK_TABLE.ou.attack(from, c) & target {
                av.push(Move::Normal {
                    from,
                    to,
                    promote: false,
                });
            }
        }
    }
    fn generate_for_um(&self, av: &mut ArrayVec<Move, MAX_LEGAL_MOVES>, target: &Bitboard) {
        let c = self.side_to_move();
        for from in self.player_bitboard(c) & self.piece_kind_bitboard(PieceKind::ProBishop) {
            for to in (ATTACK_TABLE.ka.attack(from, &self.occupied_bitboard())
                | ATTACK_TABLE.ou.attack(from, c))
                & target
            {
                av.push(Move::Normal {
                    from,
                    to,
                    promote: false,
                });
            }
        }
    }
    fn generate_for_ry(&self, av: &mut ArrayVec<Move, MAX_LEGAL_MOVES>, target: &Bitboard) {
        let c = self.side_to_move();
        for from in self.player_bitboard(c) & self.piece_kind_bitboard(PieceKind::ProRook) {
            for to in (ATTACK_TABLE.hi.attack(from, &self.occupied_bitboard())
                | ATTACK_TABLE.ou.attack(from, c))
                & target
            {
                av.push(Move::Normal {
                    from,
                    to,
                    promote: false,
                });
            }
        }
    }
    fn generate_drop(&self, av: &mut ArrayVec<Move, MAX_LEGAL_MOVES>, target: &Bitboard) {
        self.generate_filtered_drops(av, target, None);
    }

    fn generate_filtered_drops(
        &self,
        av: &mut ArrayVec<Move, MAX_LEGAL_MOVES>,
        target: &Bitboard,
        check: Option<(Square, Bitboard)>,
    ) {
        let c = self.side_to_move();
        let hand = self.hand(self.side_to_move());
        for pk in Hand::all_hand_pieces().filter(|&pk| hand.count(pk).unwrap_or_default() > 0) {
            let mut target = *target;
            if let Some((king, occupied)) = check {
                target &= ATTACK_TABLE.attack(pk, king, c.flip(), &occupied);
            }
            if pk == PieceKind::Pawn {
                target &= (self.player_bitboard(c) & self.piece_kind_bitboard(PieceKind::Pawn))
                    .vacant_files();
                // 打ち歩詰めチェック
                if let Some(sq) = self.king_position(c.flip()) {
                    if let Some(to) = ATTACK_TABLE.fu.attack(sq, c.flip()).into_iter().next() {
                        if target.contains(to) && self.is_pawn_drop_mate(to) {
                            target &= !Bitboard::single(to);
                        }
                    }
                }
            }
            let piece = Piece::new(pk, c);
            for to in target {
                if match pk {
                    PieceKind::Pawn | PieceKind::Lance => {
                        RELATIVE_RANKS[to.array_index()][c.array_index()] > 1
                    }
                    PieceKind::Knight => RELATIVE_RANKS[to.array_index()][c.array_index()] > 2,
                    _ => true,
                } {
                    av.push(Move::Drop { to, piece });
                }
            }
        }
    }
    // Checks if the move isn't illegal: king's suicidal moves and moving pinned piece away.
    fn is_legal(&self, m: Move) -> bool {
        if let Some(from) = m.from() {
            let c = self.side_to_move();
            let king = [Piece::B_K, Piece::W_K][c.array_index()];
            // 玉が相手の攻撃範囲内に動いてしまう指し手は除外
            if self.piece_at(from) == Some(king)
                && !self
                    .attackers_to(c.flip(), m.to(), &self.occupied_bitboard())
                    .is_empty()
            {
                return false;
            }
            // 飛び駒から守っている駒が直線上から外れてしまう指し手は除外
            if self.pinned(c).contains(from) {
                if let Some(sq) = self.king_position(c) {
                    if !(BETWEEN_TABLE[sq.array_index()][from.array_index()].contains(m.to())
                        || BETWEEN_TABLE[sq.array_index()][m.to().array_index()].contains(from))
                    {
                        return false;
                    }
                }
            }
        }
        true
    }
    fn is_pawn_drop_mate(&self, sq: Square) -> bool {
        let c = self.side_to_move();
        // 玉自身が歩を取れる
        if self
            .attackers_to(c, sq, &self.occupied_bitboard())
            .is_empty()
        {
            return false;
        }
        // 他の駒が歩を取れる
        // 飛/龍がまっすぐ引いて取るのは常に可能
        let capture_candidates = self.attackers_to_except_klp(c.flip(), sq);
        if !(capture_candidates & (!self.pinned(c.flip()) | FILES[usize::from(sq.file())]))
            .is_empty()
        {
            return false;
        }
        // 玉が逃げられる
        if let Some(king) = self.king_position(c.flip()) {
            let single = Bitboard::single(sq);
            let escape =
                ATTACK_TABLE.ou.attack(king, c.flip()) & !self.player_bitboard(c.flip()) & !single;
            let occupied = self.occupied_bitboard() | single;
            for to in escape {
                if self.attackers_to(c, to, &occupied).is_empty() {
                    return false;
                }
            }
        }
        true
    }
    #[rustfmt::skip]
    fn attackers_to(&self, c: Color, to: Square, occ: &Bitboard) -> Bitboard {
        let opp = c.flip();
        (     (ATTACK_TABLE.fu.attack(to, opp)      & self.piece_kind_bitboard(PieceKind::Pawn))
            | (ATTACK_TABLE.ky.attack(to, opp, occ) & self.piece_kind_bitboard(PieceKind::Lance))
            | (ATTACK_TABLE.ke.attack(to, opp)      & self.piece_kind_bitboard(PieceKind::Knight))
            | (ATTACK_TABLE.gi.attack(to, opp)      & (self.piece_kind_bitboard(PieceKind::Silver) | self.piece_kind_bitboard(PieceKind::ProRook) | self.piece_kind_bitboard(PieceKind::King)))
            | (ATTACK_TABLE.ka.attack(to, occ)      & (self.piece_kind_bitboard(PieceKind::Bishop) | self.piece_kind_bitboard(PieceKind::ProBishop)))
            | (ATTACK_TABLE.hi.attack(to, occ)      & (self.piece_kind_bitboard(PieceKind::Rook) | self.piece_kind_bitboard(PieceKind::ProRook)))
            | (ATTACK_TABLE.ki.attack(to, opp)      & (self.piece_kind_bitboard(PieceKind::Gold) | self.piece_kind_bitboard(PieceKind::ProPawn) | self.piece_kind_bitboard(PieceKind::ProLance) | self.piece_kind_bitboard(PieceKind::ProKnight) | self.piece_kind_bitboard(PieceKind::ProSilver) | self.piece_kind_bitboard(PieceKind::ProBishop) | self.piece_kind_bitboard(PieceKind::King)))
        ) & self.player_bitboard(c)
    }
    /// Attackers except for king, lance & pawn, which are not applicable to evade check by pawn
    #[rustfmt::skip]
    fn attackers_to_except_klp(&self, c: Color, to: Square) -> Bitboard {
        let opp = c.flip();
        let occ = &self.occupied_bitboard();
        (     (ATTACK_TABLE.ke.attack(to, opp) & self.piece_kind_bitboard(PieceKind::Knight))
            | (ATTACK_TABLE.gi.attack(to, opp) & (self.piece_kind_bitboard(PieceKind::Silver) | self.piece_kind_bitboard(PieceKind::ProRook)))
            | (ATTACK_TABLE.ka.attack(to, occ) & (self.piece_kind_bitboard(PieceKind::Bishop) | self.piece_kind_bitboard(PieceKind::ProBishop)))
            | (ATTACK_TABLE.hi.attack(to, occ) & (self.piece_kind_bitboard(PieceKind::Rook) | self.piece_kind_bitboard(PieceKind::ProRook)))
            | (ATTACK_TABLE.ki.attack(to, opp) & (self.piece_kind_bitboard(PieceKind::Gold) | self.piece_kind_bitboard(PieceKind::ProPawn) | self.piece_kind_bitboard(PieceKind::ProLance) | self.piece_kind_bitboard(PieceKind::ProKnight) | self.piece_kind_bitboard(PieceKind::ProSilver) | self.piece_kind_bitboard(PieceKind::ProBishop)))
        ) & self.player_bitboard(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shogi_core::PartialPosition;
    use shogi_usi_parser::FromUsi;

    #[test]
    fn static_exchange_accounts_for_recaptures_and_promotion() {
        let value = |kind: PieceKind| match kind {
            PieceKind::Pawn => 100,
            PieceKind::ProPawn => 400,
            PieceKind::Silver => 500,
            PieceKind::Rook => 1000,
            PieceKind::King => 20000,
            _ => 0,
        };
        let cases = [
            ("sfen 4k4/9/9/4p4/4R4/9/9/9/4K4 b - 1", "5e5d", 200),
            ("sfen 4k4/9/5s3/4p4/4R4/9/9/9/4K4 b - 1", "5e5d", -1800),
            ("sfen 8k/9/4+p4/4P4/9/9/9/9/4K4 b - 1", "5d5c+", 800),
            ("sfen 5k3/9/5s3/4p4/4R4/9/5R3/9/4K4 b - 1", "5e5d", 200),
        ];
        for (sfen, mv, expected) in cases {
            let position = Position::new(PartialPosition::from_usi(sfen).unwrap());
            let mv = Move::from_usi(mv).unwrap();
            assert!(position.legal_moves().contains(&mv));
            let hash = position.key();
            assert_eq!(position.capture_exchange_value(mv, value), Some(expected));
            assert_eq!(position.key(), hash);
        }
    }

    fn quiescence_reference_moves(pos: &Position) -> ArrayVec<Move, MAX_LEGAL_MOVES> {
        let mut moves = pos.legal_moves();
        moves.retain(|m| {
            if let Move::Normal { to, .. } = *m {
                pos.piece_at(to).is_some() || pos.is_check_move(*m)
            } else {
                pos.is_check_move(*m)
            }
        });
        moves
    }

    fn capture_reference_moves(pos: &Position) -> ArrayVec<Move, MAX_LEGAL_MOVES> {
        let mut moves = pos.legal_moves();
        moves.retain(|m| {
            if let Move::Normal { to, .. } = *m {
                pos.piece_at(to).is_some()
            } else {
                false
            }
        });
        moves
    }

    fn sorted_move_debug(moves: ArrayVec<Move, MAX_LEGAL_MOVES>) -> Vec<String> {
        let mut moves = moves
            .into_iter()
            .map(|mv| format!("{:?}", mv))
            .collect::<Vec<_>>();
        moves.sort();
        moves
    }

    #[test]
    fn from_default() {
        let pos = Position::default();
        assert_eq!(30, pos.legal_moves().len());
    }

    #[test]
    fn pseudo_recapture_detects_a_rook_line_opened_by_the_capture() {
        let from = Square::new(5, 5).unwrap();
        let to = Square::new(5, 4).unwrap();
        let capture = Move::Normal {
            from,
            to,
            promote: false,
        };
        for (sfen, expected) in [
            ("8k/9/9/4p4/4G4/4r4/9/9/K8 b - 1", true),
            ("8k/9/9/4p4/4G4/4P4/4r4/9/K8 b - 1", false),
        ] {
            let mut pos =
                Position::new(PartialPosition::from_usi(&format!("sfen {sfen}")).unwrap());
            assert!(pos.legal_moves().contains(&capture));
            assert_eq!(pos.has_pseudo_recapture_after_capture(from, to), expected);
            pos.do_move(capture);
            assert_eq!(pos.legal_moves().iter().any(|mv| mv.to() == to), expected);
        }
    }

    #[test]
    fn legal_quiescence_moves_match_reference_filter() {
        let sfens = [
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "sfen 7g1/1R5+bs/2nps2pk/p1P1pp1Pp/9/1P1P1B2P/N2K2+R2/9/L8 w 3GS2N3L2Ps5p 140",
            "sfen +B5B1l/3s2+R1k/p5lp1/2ppp1p1p/1P5P1/PSPPP1PS1/1K1G3SP/3G3g1/LN6L w RG2N3Pn 110",
            "sfen l6nl/1r1sg1gk1/p1np2sp1/2p1ppp1p/1p5P1/P1PPPP2P/1PSG2P+b1/2G2S1R1/LNK4NL b b 51",
        ];

        for sfen in sfens {
            let sfen = sfen.strip_prefix("sfen ").unwrap_or(sfen);
            let pos = Position::new(
                PartialPosition::from_usi(&format!("sfen {sfen}")).expect("valid sfen"),
            );
            assert_eq!(
                sorted_move_debug(quiescence_reference_moves(&pos)),
                sorted_move_debug(pos.legal_quiescence_moves()),
                "sfen: {}",
                sfen
            );
        }
    }

    #[test]
    fn legal_quiescence_moves_match_reference_on_record_sample() {
        for (i, sfen) in include_str!("../../converted_records2016_10818.sfen")
            .lines()
            .take(256)
            .enumerate()
        {
            let pos = Position::new(
                PartialPosition::from_usi(&format!("sfen {sfen}")).expect("valid sfen"),
            );
            let reference = quiescence_reference_moves(&pos);
            assert_eq!(
                sorted_move_debug(reference.clone()),
                sorted_move_debug(pos.legal_quiescence_moves()),
                "line {}: {}",
                i + 1,
                sfen
            );
            if !pos.in_check() {
                for include_drops in [false, true] {
                    let mut expected = reference.clone();
                    expected.retain(|mv| include_drops || mv.from().is_some());
                    let (direct, generated) =
                        pos.legal_tactical_moves_with_drop_checks(include_drops);
                    assert!(generated >= direct.len());
                    assert_eq!(
                        sorted_move_debug(expected),
                        sorted_move_debug(direct),
                        "line {}, include_drops={include_drops}: {sfen}",
                        i + 1
                    );
                }
            }
        }
    }

    #[test]
    fn quiet_promotions_match_full_legal_generation() {
        let mut observed = [false; 3];
        for sfen in include_str!("../../converted_records2016_10818.sfen").lines() {
            let pos = Position::new(PartialPosition::from_usi(&format!("sfen {sfen}")).unwrap());
            let actual = pos.quiet_promotions();
            if pos.in_check() {
                assert!(actual.is_empty());
                continue;
            }
            let mut expected = pos.legal_moves();
            expected.retain(|mv| {
                let Move::Normal {
                    from,
                    to,
                    promote: true,
                } = *mv
                else {
                    return false;
                };
                if pos.piece_at(to).is_some() || pos.is_check_move(*mv) {
                    return false;
                }
                let i = match pos.piece_at(from).unwrap().piece_kind() {
                    PieceKind::Pawn => 0,
                    PieceKind::Bishop => 1,
                    PieceKind::Rook => 2,
                    _ => return false,
                };
                observed[i] = true;
                true
            });
            assert_eq!(
                sorted_move_debug(expected),
                sorted_move_debug(actual),
                "{sfen}"
            );
        }
        assert_eq!(observed, [true; 3]);
    }

    #[test]
    fn filtered_tactical_generation_preserves_order() {
        for (index, sfen) in include_str!("../../converted_records2016_10818.sfen")
            .lines()
            .enumerate()
        {
            let position = Position::new(
                PartialPosition::from_usi(&format!("sfen {sfen}")).expect("valid sfen"),
            );
            for checks in [false, true] {
                let expected = position.legal_tactical_moves_with_drop_checks(checks).0;
                let actual = position.legal_tactical_moves_fast(checks).0;
                assert_eq!(
                    actual, expected,
                    "record position {index}, checking drops {checks}"
                );
            }
        }
    }

    #[test]
    fn legal_capture_moves_match_reference_on_record_sample() {
        for (i, sfen) in include_str!("../../converted_records2016_10818.sfen")
            .lines()
            .take(256)
            .enumerate()
        {
            let pos = Position::new(
                PartialPosition::from_usi(&format!("sfen {sfen}")).expect("valid sfen"),
            );
            assert_eq!(
                sorted_move_debug(capture_reference_moves(&pos)),
                sorted_move_debug(pos.legal_capture_moves_with_generated_count().0),
                "line {}: {}",
                i + 1,
                sfen
            );
        }
    }

    #[test]
    fn legal_capture_moves_match_reference_in_check() {
        let sfens = [
            "sfen l6nl/7+R1/4k4/p1P+bp1n1p/3K1p3/P3P1S1P/ls2BP3/s3G4/9 b R2GS2NL9Pg 131",
            "sfen +B4R2+P/2k6/3pps2+L/p1p3p2/1p1PPp1+r1/P1P6/1PS1KP1G1/2s1g2G1/LN1sN4 b GN2L2Pbn2p 131",
        ];

        for sfen in sfens {
            let pos = Position::new(PartialPosition::from_usi(sfen).expect("valid sfen"));
            assert!(pos.in_check());
            assert_eq!(
                sorted_move_debug(capture_reference_moves(&pos)),
                sorted_move_debug(pos.legal_capture_moves_with_generated_count().0),
                "sfen: {}",
                sfen
            );
        }
    }

    #[test]
    fn drop_moves() {
        // P1-KY-KE-GI-KI-OU-KI * -KE-KY
        // P2 * -HI *  *  *  *  * -GI *
        // P3-FU-FU-FU-FU-FU-FU * -FU-FU
        // P4 *  *  *  *  *  * -FU *  *
        // P5 *  *  *  *  *  *  *  *  *
        // P6 *  * +FU *  *  *  *  *  *
        // P7+FU+FU * +FU+FU+FU+FU+FU+FU
        // P8 *  *  *  *  *  *  * +HI *
        // P9+KY+KE+GI+GI+KI+OU+KI+GI+KE+KY
        // P+00KA
        // P-00KA
        // +
        let pos = Position::new(
            PartialPosition::from_usi(
                "sfen lnsgkg1nl/1r5s1/pppppp1pp/6p2/9/2P6/PP1PPPPPP/7R1/LNSGKGSNL b Bb 1",
            )
            .expect("failed to parse"),
        );
        assert_eq!(
            43,
            pos.legal_moves()
                .into_iter()
                .filter(|m| m.is_drop())
                .count()
        );
    }

    #[test]
    fn maximum_moves() {
        // http://lfics81.techblog.jp/archives/2041940.html
        // P1+HI *  *  *  *  *  *  *  *
        // P2 *  * +OU * +GI * +GI+GI-OU
        // P3 *  *  *  * +KA *  *  *  *
        // P4 *  *  *  *  *  *  *  *  *
        // P5 *  *  *  *  *  *  *  *  *
        // P6 *  *  *  *  *  *  *  *  *
        // P7 *  *  *  *  *  *  *  *  *
        // P8 *  *  *  *  *  *  *  *  *
        // P9 * +KY * +KY * +KY *  *  *
        // P+00FU00KY00KE00GI00KI00KA00HI
        // P-00AL
        // +
        let pos = Position::new(
            PartialPosition::from_usi("sfen R8/2K1S1SSk/4B4/9/9/9/9/9/1L1L1L3 b RBGSNLP3g3n17p 1")
                .expect("failed to parse"),
        );
        assert_eq!(593, pos.legal_moves().len());
    }

    #[test]
    fn evasion_moves() {
        // TODO: add more cases
        // Behind RY
        // P1 *  *  *  *  *  *  *  *  *
        // P2 *  *  *  *  *  *  *  *  *
        // P3 *  *  *  *  *  *  *  *  *
        // P4 *  *  *  *  *  *  *  *  *
        // P5 *  *  *  *  *  *  *  *  *
        // P6 *  *  *  *  *  *  * -FU *
        // P7 *  *  *  *  *  *  * -RY *
        // P8 *  *  *  *  *  * +OU+KE *
        // P9 *  *  *  * -OU * +GI *  *
        // P+00FU
        // P-00AL
        // +
        let pos = Position::new(
            PartialPosition::from_usi("sfen 9/9/9/9/9/7p1/7+r1/6KN1/4k1S2 b Pr2b4g3s3n4l16p 1")
                .expect("failed to parse"),
        );
        let moves = pos.legal_moves();
        assert_eq!(1, moves.len());
        assert_eq!(Square::SQ_2I, moves[0].to());
    }

    #[test]
    fn pawn_drop() {
        {
            // P1-KY-KE-GI-KI-OU-KI-GI-KE-KY
            // P2 * -HI *  *  *  *  * -KA *
            // P3-FU-FU-FU-FU-FU-FU-FU-FU *
            // P4 *  *  *  *  *  *  *  *  *
            // P5 *  *  *  *  *  *  *  * +KY
            // P6 *  *  *  *  *  *  *  *  *
            // P7+FU+FU+FU+FU+FU+FU+FU+FU *
            // P8 * +KA *  *  *  *  * +HI *
            // P9+KY+KE+GI+KI+OU+KI+GI+KE *
            // P+00FU
            // P-00FU
            // -
            let pos = Position::new(
                PartialPosition::from_usi(
                    "sfen lnsgkgsnl/1r5s1/pppppppp1/9/8L/9/PPPPPPPP1/1B5S1/LNSGKGSN1 w Pp 1",
                )
                .expect("failed to parse"),
            );
            let drop_moves = pos
                .legal_moves()
                .iter()
                .filter_map(|&m| {
                    if let Move::Drop { piece, to } = m {
                        Some((piece, to))
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>();
            assert_eq!(6, drop_moves.len());
            assert!(drop_moves.iter().all(|m| m.0 == Piece::W_P));
        }
        {
            // P1-KY-KE-GI-KI-OU-KI-GI-KE *
            // P2 * -HI *  *  *  *  * -KA *
            // P3-FU-FU-FU-FU-FU-FU-FU-FU *
            // P4 *  *  *  *  *  *  *  *  *
            // P5 *  *  *  *  *  *  *  * -KY
            // P6 *  *  *  *  *  *  *  *  *
            // P7+FU+FU+FU+FU+FU+FU+FU+FU *
            // P8 * +KA *  *  *  *  * +HI *
            // P9+KY+KE+GI+KI+OU+KI+GI+KE *
            // P+00FU
            // P-00FU00KY
            // +
            let pos = Position::new(
                PartialPosition::from_usi(
                    "sfen lnsgkgsn1/1r5s1/pppppppp1/9/8l/9/PPPPPPPP1/1B5S1/LNSGKGSN1 b Ppl 1",
                )
                .expect("failed to parse"),
            );
            let drop_moves = pos
                .legal_moves()
                .iter()
                .filter_map(|&m| {
                    if let Move::Drop { piece, to } = m {
                        Some((piece, to))
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>();
            assert_eq!(7, drop_moves.len());
            assert!(drop_moves.iter().all(|m| m.0 == Piece::B_P));
        }
    }

    #[allow(clippy::bool_assert_comparison)]
    #[test]
    fn is_pawn_drop_mate() {
        let test_cases = [
            // 打ち歩詰め
            // P1 *  *  *  *  *  *  *  *  *
            // P2 *  *  *  *  *  *  * -FU-FU
            // P3 *  *  *  *  *  *  *  * -OU
            // P4 *  *  *  *  *  *  * +FU *
            // P5 *  *  *  *  *  *  * +KI *
            // P6 *  *  *  *  *  *  *  *  *
            // P7 *  *  *  *  *  *  *  *  *
            // P8 *  *  *  *  *  *  *  *  *
            // P9 *  *  *  *  *  *  *  *  *
            // P+00FU
            // P-00AL
            // +
            (
                Position::new(
                    PartialPosition::from_usi("sfen 9/7pp/8k/7P1/7G1/9/9/9/9 b P2r2b3g4s4n4l14p 1")
                        .expect("failed to parse"),
                ),
                Square::SQ_1D,
                true,
            ),
            // 金で歩を取れる
            // P1 *  *  *  *  *  *  *  *  *
            // P2 *  *  *  *  *  *  * -FU-FU
            // P3 *  *  *  *  *  *  * -KI-OU
            // P4 *  *  *  *  *  *  *  *  *
            // P5 *  *  *  *  *  *  * +KI *
            // P6 *  *  *  *  *  *  *  *  *
            // P7 *  *  *  *  *  *  *  *  *
            // P8 *  *  *  *  *  *  *  *  *
            // P9 *  *  *  *  *  *  *  *  *
            // P+00FU
            // P-00AL
            // +
            (
                Position::new(
                    PartialPosition::from_usi("sfen 9/7pp/7gk/9/7G1/9/9/9/9 b P2r2b2g4s4n4l15p 1")
                        .expect("failed to parse"),
                ),
                Square::SQ_1D,
                false,
            ),
            // 飛がいるので金が動けない
            // P1 *  *  *  *  *  *  *  *  *
            // P2 *  *  *  *  *  *  * -FU-FU
            // P3 *  *  *  *  *  * +HI-KI-OU
            // P4 *  *  *  *  *  *  *  *  *
            // P5 *  *  *  *  *  *  * +KI *
            // P6 *  *  *  *  *  *  *  *  *
            // P7 *  *  *  *  *  *  *  *  *
            // P8 *  *  *  *  *  *  *  *  *
            // P9 *  *  *  *  *  *  *  *  *
            // P+00FU
            // P-00AL
            // +
            (
                Position::new(
                    PartialPosition::from_usi("sfen 9/7pp/6Rgk/9/7G1/9/9/9/9 b Pr2b2g4s4n4l15p 1")
                        .expect("failed to parse"),
                ),
                Square::SQ_1D,
                true,
            ),
            // 桂で歩を取れる
            // P1 *  *  *  *  *  *  *  *  *
            // P2 *  *  *  *  *  *  * -KE-FU
            // P3 *  *  *  *  *  *  *  * -OU
            // P4 *  *  *  *  *  *  * +FU *
            // P5 *  *  *  *  *  *  * +KI *
            // P6 *  *  *  *  *  *  *  *  *
            // P7 *  *  *  *  *  *  *  *  *
            // P8 *  *  *  *  *  *  *  *  *
            // P9 *  *  *  *  *  *  *  *  *
            // P+00FU
            // P-00AL
            // +
            (
                Position::new(
                    PartialPosition::from_usi("sfen 9/7np/8k/7P1/7G1/9/9/9/9 b P2r2b3g4s3n4l15p 1")
                        .expect("failed to parse"),
                ),
                Square::SQ_1D,
                false,
            ),
            // 角がいるので桂が動けない
            // P1 *  *  *  *  *  * +KA *  *
            // P2 *  *  *  *  *  *  * -KE-FU
            // P3 *  *  *  *  *  *  *  * -OU
            // P4 *  *  *  *  *  *  * +FU *
            // P5 *  *  *  *  *  *  * +KI *
            // P6 *  *  *  *  *  *  *  *  *
            // P7 *  *  *  *  *  *  *  *  *
            // P8 *  *  *  *  *  *  *  *  *
            // P9 *  *  *  *  *  *  *  *  *
            // P+00FU
            // P-00AL
            // +
            (
                Position::new(
                    PartialPosition::from_usi(
                        "sfen 6B2/7np/8k/7P1/7G1/9/9/9/9 b P2rb3g4s3n4l15p 1",
                    )
                    .expect("failed to parse"),
                ),
                Square::SQ_1D,
                true,
            ),
            // https://github.com/nozaq/shogi-rs/pull/41
            // 打った歩によって△1一玉の逃げ場ができる
            // P1 *  *  *  *  *  *  * -OU *
            // P2 *  *  *  *  * +KI *  * -KY
            // P3 *  *  *  *  *  * +KA *  *
            // P4 *  *  *  *  *  *  *  *  *
            // P5 *  *  *  *  *  *  *  *  *
            // P6 *  *  *  *  *  *  *  *  *
            // P7 *  *  *  *  *  *  *  *  *
            // P8 *  *  *  *  *  *  *  *  *
            // P9 *  *  *  *  *  *  *  *  *
            // P+00FU
            // P-00AL
            // +
            (
                Position::new(
                    PartialPosition::from_usi("sfen 7k1/5G2l/6B2/9/9/9/9/9/9 b P2rb3g4s4n3l17p 1")
                        .expect("failed to parse"),
                ),
                Square::SQ_2B,
                false,
            ),
            // 香がいても飛で歩を取れる
            // P1 *  *  *  *  *  *  *  * -OU
            // P2 *  *  *  *  *  *  *  *  *
            // P3 *  *  *  *  *  *  * +RY-HI
            // P4 *  *  *  *  *  *  *  * +KY
            // P5 *  *  *  *  *  *  *  *  *
            // P6 *  *  *  *  *  *  *  *  *
            // P7 *  *  *  *  *  *  *  *  *
            // P8 *  *  *  *  *  *  *  *  *
            // P9 *  *  *  *  *  *  *  *  *
            // P+00FU
            // P-00AL
            // +
            (
                Position::new(
                    PartialPosition::from_usi("sfen 8k/9/7+Rr/8L/9/9/9/9/9 b P2b4g4s4n3l17p 1")
                        .expect("failed to parse"),
                ),
                Square::SQ_1B,
                false,
            ),
        ];
        for (i, (pos, sq, expected)) in test_cases.into_iter().enumerate() {
            assert_eq!(expected, pos.is_pawn_drop_mate(sq), "failed at {i}");
        }
    }

    #[test]
    fn has_legal_evasion_matches_legal_moves_on_checked_positions() {
        let sfens = [
            "l6nl/7+R1/4k4/p1P+bp1n1p/3K1p3/P3P1S1P/ls2BP3/s3G4/9 b R2GS2NL9Pg 131",
            "l1+N5l/3+r5/5+N+PGk/p6pp/7P1/5P2P/P3GK1+s1/5G2+b/9 w RNL2Pbg3snl8p 192",
            "+B4R2+P/2k6/3pps2+L/p1p3p2/1p1PPp1+r1/P1P6/1PS1KP1G1/2s1g2G1/LN1sN4 b GN2L2Pbn2p 131",
            "ln1g4l/6k2/3pp1+Pp1/p2s4p/2p1P2P1/P1P5P/2NP1P3/+r1G1K1R2/2S2G1NL w GL2b2sn4p 72",
        ];

        for sfen in sfens {
            let pos = Position::new(
                PartialPosition::from_usi(&format!("sfen {sfen}"))
                    .expect("failed to parse checked position"),
            );
            assert!(pos.in_check());
            assert_eq!(!pos.legal_moves().is_empty(), pos.has_legal_evasion());
        }
    }
}
