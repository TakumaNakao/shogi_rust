use super::contacts::Pairs;
use super::residual::Residual;
use super::{HalfKpFlatModel, HalfKpModel, HalfKpSearchContext};
use anyhow::{ensure, Result};
use shogi_core::{Move, PieceKind};
use shogi_lib::Position;
use std::path::Path;

/// A HalfKP-64 model with its quiescence search settings.
pub struct HalfKpCaptureWeights {
    pub(super) model: HalfKpModel,
    midgame: Option<MidgameModel>,
    max_unopposed_gap: i32,
    allow_king: bool,
    last_drop_check_ply: u8,
}

struct MidgameModel {
    first_ply: u16,
    last_ply: u16,
    weights: HalfKpModel,
}

impl HalfKpCaptureWeights {
    pub(super) const MAGIC: &'static [u8; 8] = b"HKPTAC01";
    const HEADER_LEN: usize = 24;

    pub(super) fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let size = HalfKpFlatModel::encoded_len()?;
        let native_end = Self::HEADER_LEN + size;
        ensure!(
            bytes.len() >= native_end,
            "truncated tactical HalfKP weights"
        );
        ensure!(&bytes[..8] == Self::MAGIC, "invalid tactical HalfKP magic");
        let version = u16::from_le_bytes(bytes[8..10].try_into()?);
        let midgame = match version {
            5 => {
                ensure!(
                    bytes.len() == native_end && bytes[17..Self::HEADER_LEN] == [0; 7],
                    "invalid tactical HalfKP weight length or reserved bytes"
                );
                None
            }
            // Version 18 keeps both original models intact and appends
            // two 128→32→16→1 corrections, normal first, then midgame.
            16 | 18 | 19 => {
                let extra = if version == 19 {
                    2 * Residual::BYTES + 2 * Pairs::BYTES
                } else if version == 18 {
                    2 * Residual::BYTES
                } else {
                    0
                };
                let first_ply = u16::from(bytes[17]);
                let last_ply = u16::from(bytes[18]);
                ensure!(
                    bytes.len() == native_end + size + extra
                        && (version == 19 || bytes[19] == 0)
                        && bytes[20..Self::HEADER_LEN] == [0; 4]
                        && first_ply != 0
                        && last_ply.saturating_sub(first_ply) >= 12,
                    "invalid midgame HalfKP header or weight length"
                );
                let end = native_end + size;
                let mut weights = HalfKpModel::from_bytes(&bytes[native_end..end])?;
                if version >= 18 {
                    let tail = end + 2 * Residual::BYTES;
                    weights.residual = Some(Residual::decode(&bytes[end + Residual::BYTES..tail])?);
                    if version == 19 {
                        weights.contacts =
                            Some(Pairs::decode(&bytes[tail + Pairs::BYTES..], bytes[19])?);
                    }
                }
                weights.row_major_avx2 = true;
                Some(MidgameModel {
                    first_ply,
                    last_ply,
                    weights,
                })
            }
            _ => anyhow::bail!("unsupported tactical HalfKP version: {version}"),
        };
        let flags = u16::from_le_bytes(bytes[10..12].try_into()?);
        ensure!(flags <= 1, "unsupported tactical HalfKP flags: {flags}");
        let max_unopposed_gap = i32::from_le_bytes(bytes[12..16].try_into()?);
        ensure!(
            (0..=1500).contains(&max_unopposed_gap),
            "invalid unopposed capture margin"
        );
        let last_drop_check_ply = bytes[16];
        ensure!(last_drop_check_ply <= 7, "invalid checking drop limit");
        let mut model = HalfKpModel::from_bytes(&bytes[Self::HEADER_LEN..native_end])?;
        if version >= 18 {
            let end = native_end + size;
            model.residual = Some(Residual::decode(&bytes[end..end + Residual::BYTES])?);
        }
        if version == 19 {
            let start = native_end + size + 2 * Residual::BYTES;
            model.contacts = Some(Pairs::decode(
                &bytes[start..start + Pairs::BYTES],
                bytes[19],
            )?);
        }
        model.row_major_avx2 = true;
        Ok(Self {
            model,
            midgame,
            max_unopposed_gap,
            allow_king: flags == 1,
            last_drop_check_ply,
        })
    }

    fn midgame_at(&self, pos: &Position) -> Option<&HalfKpModel> {
        self.midgame
            .as_ref()
            .filter(|m| (m.first_ply..=m.last_ply).contains(&pos.ply()))
            .map(|m| &m.weights)
    }

    pub(super) fn evaluate(&self, pos: &Position) -> f32 {
        self.midgame_at(pos)
            .unwrap_or(&self.model)
            .predict_from_position(pos)
    }

    // Keep one network for the entire search. Changing at a descendant
    // would invalidate accumulator deltas and transposition bounds.
    pub(super) fn begin_selected_context(&self, pos: &Position) -> Option<HalfKpSearchContext> {
        let midgame = self.midgame_at(pos);
        let mut context = midgame.unwrap_or(&self.model).begin_context(pos, true)?;
        context.uses_midgame_model = midgame.is_some();
        Some(context)
    }

    pub(super) fn context_model(&self, context: &HalfKpSearchContext) -> &HalfKpModel {
        if context.uses_midgame_model {
            &self
                .midgame
                .as_ref()
                .expect("selected midgame weights")
                .weights
        } else {
            &self.model
        }
    }

    pub(super) fn allow_checking_drops(&self, quiescence_ply: u8) -> bool {
        quiescence_ply <= self.last_drop_check_ply
    }

    /// The move is already legal, and the caller found a negative material gap.
    pub(super) fn allows(&self, position: &Position, mv: Move, gap: i32) -> bool {
        let Move::Normal { from, to, .. } = mv else {
            return false;
        };
        if self.allow_king && gap > 1500 {
            return position
                .piece_at(from)
                .is_some_and(|piece| piece.piece_kind() == PieceKind::King);
        }
        gap <= self.max_unopposed_gap && !position.has_pseudo_recapture_after_capture(from, to)
    }
}
