// Codes use the HalfKP piece kinds. Each anchor has its own orientation.
// Reversing the board and swapping sides preserves the index, flipping the sign.
pub const PAIR_COUNT: usize = 14 * 28 * 3 * 15;
pub const NEG: u16 = 1 << 15;
#[inline(always)]
pub fn feature(a: usize, ka: usize, b: usize, kb: usize) -> u16 {
    let reverse = ka >= 14;
    let zone = if reverse { 2 - a % 9 / 3 } else { a % 9 / 3 };
    let dx = (a / 9).abs_diff(b / 9);
    let dy = if reverse {
        2 + a % 9 - b % 9
    } else {
        2 + b % 9 - a % 9
    };
    let target = if reverse {
        if kb >= 14 {
            kb - 14
        } else {
            kb + 14
        }
    } else {
        kb
    };
    let key = ((ka % 14 * 28 + target) * 3 + zone) * 15 + dx * 5 + dy;
    key as u16 | if reverse { NEG } else { 0 }
}
pub const fn neighbors(radius: usize) -> [u128; 81] {
    let mut masks = [0; 81];
    let mut i: usize = 0;
    while i < 81 {
        let mut j = 0;
        while j < 81 {
            if i != j && (i / 9).abs_diff(j / 9) <= radius && (i % 9).abs_diff(j % 9) <= radius {
                masks[i] |= 1u128 << j;
            }
            j += 1;
        }
        i += 1;
    }
    masks
}
pub const NEAR: [u128; 81] = neighbors(1);
pub const WIDE: [u128; 81] = neighbors(2);
use super::features::board_kind_to_index;
use anyhow::{ensure, Result};
use shogi_core::{Color, Move, Piece, PieceKind, Square};
use shogi_lib::Position;

#[derive(Clone, Debug)]
pub(super) struct Pairs {
    pub mask: &'static [u128; 81],
    values: Box<[i16]>,
}
#[derive(Clone, Copy, Debug)]
pub(super) struct State {
    occupied: u128,
    codes: [u8; 81],
    sum: i32,
}

impl Pairs {
    pub const BYTES: usize = PAIR_COUNT * 2;
    pub fn decode(src: &[u8], radius: u8) -> Result<Self> {
        ensure!(
            src.len() == Self::BYTES && (1..=2).contains(&radius),
            "invalid contact table"
        );
        let (coefficients, _) = src.as_chunks::<2>();
        let values: Box<[_]> = coefficients
            .iter()
            .copied()
            .map(i16::from_le_bytes)
            .collect();
        ensure!(
            values.iter().all(|v| v.unsigned_abs() <= 1200),
            "contact coefficient out of range"
        );
        // Precombine both directions. The absolute file is irrelevant.
        // Store one copy per rank, horizontal distance and signed rank delta.
        let single = |key: u16| {
            let v = values[(key & !NEG) as usize];
            if key & NEG == 0 {
                v
            } else {
                -v
            }
        };
        let mut both = vec![0i16; 9 * 15 * 28 * 28];
        for (i, blocks) in BLOCK.iter().take(9).enumerate() {
            for (j, &block) in blocks.iter().take(27).enumerate() {
                if i == j || i.abs_diff(j % 9) > 2 {
                    continue;
                }
                let start = block as usize;
                for a in 0..28 {
                    for b in 0..28 {
                        both[start + a * 28 + b] =
                            single(feature(i, a, j, b)) + single(feature(j, b, i, a));
                    }
                }
            }
        }
        Ok(Self {
            mask: if radius == 1 { &NEAR } else { &WIDE },
            values: both.into_boxed_slice(),
        })
    }
    pub fn rebuild(&self, p: &Position) -> State {
        let mut state = State::empty();
        for sq in p.occupied_squares() {
            state.add(self, sq, p.piece_at(sq).unwrap());
        }
        state
    }
}
static BLOCK: [[u32; 81]; 81] = {
    let mut table = [[0; 81]; 81];
    let mut i: usize = 0;
    while i < 81 {
        let mut j: usize = 0;
        while j < 81 {
            if WIDE[i] & (1u128 << j) != 0 {
                let offset = (i % 9) * 15 + (i / 9).abs_diff(j / 9) * 5 + 2 + j % 9 - i % 9;
                table[i][j] = (offset * 28 * 28) as u32;
            }
            j += 1;
        }
        i += 1;
    }
    table
};
impl State {
    pub const fn empty() -> Self {
        Self {
            occupied: 0,
            codes: [0; 81],
            sum: 0,
        }
    }
    #[inline]
    fn value(&self, t: &Pairs, i: usize, a: usize) -> i32 {
        let mut bits = t.mask[i] & self.occupied;
        let mut total = 0;
        let blocks = &BLOCK[i];
        let row = 28 * a;
        while bits != 0 {
            let j = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let b = usize::from(self.codes[j]);
            total += i32::from(t.values[blocks[j] as usize + row + b]);
        }
        total
    }
    #[inline]
    fn add(&mut self, t: &Pairs, sq: Square, pc: Piece) {
        if pc.piece_kind() == PieceKind::King {
            return;
        }
        let code = board_kind_to_index(pc.piece_kind()).unwrap()
            + 14 * usize::from(pc.color() == Color::White);
        let i = sq.array_index();
        self.sum += self.value(t, i, code);
        self.occupied |= 1u128 << i;
        self.codes[i] = code as u8;
    }
    #[inline]
    fn remove(&mut self, t: &Pairs, sq: Square) {
        let i = sq.array_index();
        if self.occupied & (1u128 << i) != 0 {
            self.occupied &= !(1u128 << i);
            self.sum -= self.value(t, i, self.codes[i] as usize);
        }
    }
    pub fn apply(&mut self, t: &Pairs, m: Move, after: &Position) {
        if let Some(s) = m.from() {
            self.remove(t, s);
        }
        self.remove(t, m.to());
        self.add(t, m.to(), after.piece_at(m.to()).expect("moved piece"));
    }
    pub fn score(&self, side: Color) -> f32 {
        let black = self.sum as f32 / 16.;
        if side == Color::Black {
            black
        } else {
            -black
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::parse_usi_move_for_color;

    #[test]
    fn contact_updates_match_rebuild_through_bishop_exchange_and_drop() {
        let bytes: Vec<_> = (0..PAIR_COUNT)
            .flat_map(|i| ((i % 239) as i16 - 119).to_le_bytes())
            .collect();
        for radius in [1, 2] {
            let pairs = Pairs::decode(&bytes, radius).unwrap();
            let mut pos = Position::default();
            let mut state = pairs.rebuild(&pos);
            assert_eq!(state.score(Color::Black), 0.0);
            for token in ["7g7f", "3c3d", "8h2b+", "3a2b", "B*5e"] {
                let mv = parse_usi_move_for_color(token, pos.side_to_move()).unwrap();
                assert!(pos.legal_moves().contains(&mv));
                pos.do_move(mv);
                state.apply(&pairs, mv, &pos);
                let rebuilt = pairs.rebuild(&pos);
                assert_eq!(state.occupied, rebuilt.occupied);
                assert_eq!(state.sum, rebuilt.sum);
                assert_eq!(state.score(Color::White), -state.score(Color::Black));
            }
            assert_ne!(state.sum, 0);
        }
    }

    #[test]
    fn contact_table_rejects_invalid_radius_length_and_coefficient() {
        let mut bytes = vec![0; Pairs::BYTES];
        for radius in [0, 3] {
            assert!(Pairs::decode(&bytes, radius).is_err());
        }
        assert!(Pairs::decode(&bytes[1..], 2).is_err());
        bytes[..2].copy_from_slice(&i16::MIN.to_le_bytes());
        assert!(Pairs::decode(&bytes, 2).is_err());
    }
}
