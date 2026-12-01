use super::{HalfKpFlatModel, HalfKpModel};
use anyhow::{ensure, Result};
use shogi_core::{Move, PieceKind};
use shogi_lib::Position;
use std::path::Path;

/// A HalfKP-64 model with its quiescence search settings.
pub struct HalfKpCaptureWeights {
    pub(super) model: HalfKpModel,
    max_unopposed_gap: i32,
    allow_king: bool,
    last_drop_check_ply: u8,
}

impl HalfKpCaptureWeights {
    pub(super) const MAGIC: &'static [u8; 8] = b"HKPTAC01";
    const HEADER_LEN: usize = 24;

    pub(super) fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        ensure!(
            bytes.len() == Self::HEADER_LEN + HalfKpFlatModel::encoded_len()?,
            "invalid tactical HalfKP weight length"
        );
        ensure!(&bytes[..8] == Self::MAGIC, "invalid tactical HalfKP magic");
        let version = u16::from_le_bytes(bytes[8..10].try_into()?);
        ensure!(
            version == 5,
            "unsupported tactical HalfKP version: {version}"
        );
        let flags = u16::from_le_bytes(bytes[10..12].try_into()?);
        ensure!(flags <= 1, "unsupported tactical HalfKP flags: {flags}");
        let max_unopposed_gap = i32::from_le_bytes(bytes[12..16].try_into()?);
        ensure!(
            (0..=1500).contains(&max_unopposed_gap),
            "invalid unopposed capture margin"
        );
        let last_drop_check_ply = bytes[16];
        ensure!(
            last_drop_check_ply <= 7 && bytes[17..Self::HEADER_LEN] == [0; 7],
            "invalid checking drop limit"
        );
        Ok(Self {
            model: HalfKpModel::from_bytes(&bytes[Self::HEADER_LEN..])?,
            max_unopposed_gap,
            allow_king: flags == 1,
            last_drop_check_ply,
        })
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
