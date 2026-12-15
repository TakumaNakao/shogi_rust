//! Adjudication shared by the USI player and the match runner.
//! The GUI does not transmit the local match rule with the position.

use shogi_core::{Color, Hand, Move, PieceKind, Square};
use shogi_lib::Position;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EnteringKingRule {
    #[default]
    Disabled,
    ShogiHome24,
    Csa27,
    Try,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Declaration {
    Invalid,
    Draw,
    Win,
}

impl std::str::FromStr for EnteringKingRule {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "NoEnteringKing" => Ok(Self::Disabled),
            "ShogiHome24" => Ok(Self::ShogiHome24),
            "CSARule27" => Ok(Self::Csa27),
            "TryRule" => Ok(Self::Try),
            _ => Err("expected NoEnteringKing, ShogiHome24, CSARule27 or TryRule"),
        }
    }
}

fn points(kind: PieceKind) -> u16 {
    match kind {
        PieceKind::King => 0,
        PieceKind::Bishop | PieceKind::ProBishop | PieceKind::Rook | PieceKind::ProRook => 5,
        _ => 1,
    }
}

impl EnteringKingRule {
    #[cfg(feature = "benchmark-tools")]
    pub(crate) fn option(self) -> &'static str {
        match self {
            Self::Disabled => "NoEnteringKing",
            Self::ShogiHome24 => "ShogiHome24",
            Self::Csa27 => "CSARule27",
            Self::Try => "TryRule",
        }
    }

    /// ShogiHome adjudicates the actual king move for the try rule.
    pub(crate) fn try_move(self, position: &Position) -> Option<Move> {
        if self != Self::Try {
            return None;
        }
        let side = position.side_to_move();
        let from = position.king_position(side)?;
        let to = if side == Color::Black {
            Square::SQ_5A
        } else {
            Square::SQ_5I
        };
        let mv = Move::Normal {
            from,
            to,
            promote: false,
        };
        (from.relative_rank(side) <= 2 && position.legal_moves().contains(&mv)).then_some(mv)
    }

    pub(crate) fn declaration(self, position: &Position) -> Declaration {
        let side = position.side_to_move();
        if !matches!(self, Self::ShogiHome24 | Self::Csa27)
            || !position
                .king_position(side)
                .is_some_and(|k| k.relative_rank(side) <= 3)
            || position.in_check()
        {
            return Declaration::Invalid;
        }

        let mut count = 0;
        let mut score = 0;
        let mut total = 0;
        for sq in position.occupied_squares() {
            let piece = position.piece_at(sq).expect("occupied square");
            let value = points(piece.piece_kind());
            total += value;
            if value != 0 && piece.color() == side && sq.relative_rank(side) <= 3 {
                count += 1;
                score += value;
            }
        }
        if count < 10 {
            return Declaration::Invalid;
        }
        for color in Color::all() {
            let hand = position.hand(color);
            for kind in Hand::all_hand_pieces() {
                let value = u16::from(hand.count(kind).unwrap_or_default()) * points(kind);
                total += value;
                if color == side {
                    score += value;
                }
            }
        }
        // In ShogiHome handicap games the missing material belongs to White.
        if side == Color::White {
            score += 54u16.saturating_sub(total);
        }
        let required = if side == Color::Black { 28 } else { 27 };
        match self {
            Self::ShogiHome24 if score >= 31 => Declaration::Win,
            Self::ShogiHome24 if score >= 24 => Declaration::Draw,
            Self::Csa27 if score >= required => Declaration::Win,
            _ => Declaration::Invalid,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::position_from_sfen_or_usi;

    fn judge(rule: EnteringKingRule, sfen: &str) -> Declaration {
        rule.declaration(&position_from_sfen_or_usi(sfen).unwrap())
    }

    #[test]
    fn declaration_thresholds_are_not_interchangeable() {
        use Declaration::*;
        use EnteringKingRule::*;
        for (hand, csa, home) in [
            ("2R3P", Invalid, Invalid), // 23
            ("2R4P", Invalid, Draw),    // 24
            ("2RB2P", Invalid, Draw),   // 27
            ("2RB3P", Win, Draw),       // 28
            ("2R2B", Win, Draw),        // 30
            ("2R2BP", Win, Win),        // 31
        ] {
            let sfen = format!("9/3GK4/PPPPPPPPP/9/9/9/9/9/4k4 b {hand} 1");
            for (rule, expected) in [
                (Csa27, csa),
                (ShogiHome24, home),
                (Disabled, Invalid),
                (Try, Invalid),
            ] {
                assert_eq!(judge(rule, &sfen), expected, "{rule:?} {hand}");
            }
        }
        // White has ten pieces in camp. Credit the missing handicap pawn to White.
        for (hand, expected) in [
            ("2RB3G4S4NLPb3l8p", Invalid),
            ("2RB3G4S4NLb3l9p", Win),
            ("2RB3G4S4NLb3l8p", Win),
        ] {
            let sfen = format!("4K4/9/9/9/9/9/ppppppppp/3gk4/9 w {hand} 1");
            assert_eq!(judge(Csa27, &sfen), expected);
        }
    }

    #[test]
    fn declaration_counts_promotions_and_rejects_illegal_claims() {
        use Declaration::*;
        use EnteringKingRule::*;
        for (sfen, expected) in [
            ("9/3+RK4/PPPPPPPP+B/9/9/9/9/9/4k4 b RB 1", Win),
            ("9/4K4/PPPPPPPPP/4G4/9/9/9/9/4k4 b 2R2B 1", Invalid),
            ("9/3G5/PPPPPPPPP/4K4/9/9/9/9/4k4 b 2R2B 1", Invalid),
            ("4r4/3GK4/PPPPPPPPP/9/9/9/9/9/4k4 b R2B3P 1", Invalid),
            ("9/3GK4/PPPPPPPPP/4R4/9/9/9/9/8k b R2B2P 1", Invalid),
        ] {
            assert_eq!(judge(Csa27, sfen), expected, "{sfen}");
        }
    }

    #[test]
    fn try_uses_only_legal_king_moves() {
        for (sfen, expected) in [
            ("9/4K4/9/9/9/9/9/9/4k4 b - 1", Some("5b5a")),
            ("4K4/9/9/9/9/9/9/4k4/9 w - 1", Some("5h5i")),
            ("r8/4K4/9/9/9/9/9/9/4k4 b - 1", None),
        ] {
            let p = position_from_sfen_or_usi(sfen).unwrap();
            let mv = EnteringKingRule::Try
                .try_move(&p)
                .map(crate::utils::format_move_usi);
            assert_eq!(mv.as_deref(), expected);
            assert!(EnteringKingRule::Csa27.try_move(&p).is_none());
        }
    }
}
