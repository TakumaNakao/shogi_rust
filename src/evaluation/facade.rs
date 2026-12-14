#[cfg(feature = "halfkp64")]
use super::capture_policy::HalfKpCaptureWeights;
use super::{
    EvaluationContext, Evaluator, HalfKpModel, HalfKpSearchContext, SparseModel, TinyNnueModel,
};
use anyhow::{anyhow, Result};
use shogi_core::Move;
use shogi_lib::Position;
use std::fs::File;
use std::io::Read;
use std::path::Path;

pub struct SparseModelEvaluator {
    pub model: SparseModel,
}

impl SparseModelEvaluator {
    pub fn new(weight_path: &Path, overwrite_value: f32) -> Result<Self> {
        let mut model = SparseModel::new(0.0, 0.0);
        model.load(weight_path)?;
        model.zero_weight_overwrite(overwrite_value);
        Ok(Self { model })
    }
}

impl Evaluator for SparseModelEvaluator {
    fn evaluate(&self, position: &Position) -> f32 {
        self.model.predict_from_position(position)
    }
}

pub struct HybridNnueEvaluator {
    pub sparse: SparseModel,
    pub residual: TinyNnueModel,
    pub residual_scale: f32,
}

impl HybridNnueEvaluator {
    pub fn new(sparse_path: &Path, residual_path: &Path, residual_scale: f32) -> Result<Self> {
        if !residual_scale.is_finite() {
            return Err(anyhow!("residual scale must be finite"));
        }
        let mut sparse = SparseModel::new(0.0, 0.0);
        sparse.load(sparse_path)?;
        let residual = TinyNnueModel::load(residual_path)?;
        Ok(Self {
            sparse,
            residual,
            residual_scale,
        })
    }

    pub fn predict_from_position(&self, position: &Position) -> f32 {
        self.sparse.predict_from_position(position)
            + self.residual_scale * self.residual.predict_from_position(position)
    }
}

impl Evaluator for HybridNnueEvaluator {
    fn evaluate(&self, position: &Position) -> f32 {
        self.predict_from_position(position)
    }
}

pub enum EngineEvaluator {
    Sparse(SparseModelEvaluator),
    TinyNnue(TinyNnueModel),
    HalfKp(HalfKpModel),
    #[cfg(feature = "halfkp64")]
    HalfKpTactical(HalfKpCaptureWeights),
    HybridNnue(HybridNnueEvaluator),
}

impl EngineEvaluator {
    pub fn new(path: &Path, material_override: f32) -> Result<Self> {
        let mut file = File::open(path)?;
        let mut magic = [0u8; 8];
        let read = file.read(&mut magic)?;
        drop(file);

        #[cfg(feature = "halfkp64")]
        if read == magic.len() && &magic == HalfKpCaptureWeights::MAGIC {
            return Ok(Self::HalfKpTactical(HalfKpCaptureWeights::load(path)?));
        }

        if read == magic.len() && &magic == b"TNNUE001" {
            Ok(Self::TinyNnue(TinyNnueModel::load(path)?))
        } else if read == magic.len() && &magic == HalfKpModel::MAGIC {
            Ok(Self::HalfKp(HalfKpModel::load(path)?))
        } else {
            Ok(Self::Sparse(SparseModelEvaluator::new(
                path,
                material_override,
            )?))
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Sparse(_) => "sparse",
            Self::TinyNnue(_) => "tiny-nnue",
            Self::HalfKp(_) => "halfkp",
            #[cfg(feature = "halfkp64")]
            Self::HalfKpTactical(_) => "halfkp-tactical",
            Self::HybridNnue(_) => "hybrid-nnue",
        }
    }

    fn halfkp_model(&self) -> Option<&HalfKpModel> {
        match self {
            Self::HalfKp(model) => Some(model),
            #[cfg(feature = "halfkp64")]
            Self::HalfKpTactical(weights) => Some(&weights.model),
            _ => None,
        }
    }
    fn halfkp_context_model(&self, _context: &HalfKpSearchContext) -> Option<&HalfKpModel> {
        #[cfg(feature = "halfkp64")]
        if let Self::HalfKpTactical(weights) = self {
            return Some(weights.context_model(_context));
        }
        self.halfkp_model()
    }
}

impl Evaluator for EngineEvaluator {
    #[cfg(feature = "halfkp64")]
    fn prefers_selective_search(&self) -> bool {
        matches!(self, Self::HalfKpTactical(_))
    }

    fn evaluate(&self, position: &Position) -> f32 {
        match self {
            Self::Sparse(evaluator) => evaluator.evaluate(position),
            Self::TinyNnue(model) => model.predict_from_position(position),
            Self::HalfKp(model) => model.predict_from_position(position),
            #[cfg(feature = "halfkp64")]
            Self::HalfKpTactical(weights) => weights.evaluate(position),
            Self::HybridNnue(evaluator) => evaluator.evaluate(position),
        }
    }

    #[cfg(feature = "halfkp64")]
    fn allow_quiescence_capture(&self, position: &Position, mv: Move, gap: i32) -> bool {
        matches!(self, Self::HalfKpTactical(weights) if weights.allows(position, mv, gap))
    }

    #[cfg(feature = "halfkp64")]
    fn allow_quiescence_checking_drops(&self, quiescence_ply: u8) -> bool {
        match self {
            Self::HalfKpTactical(weights) => weights.allow_checking_drops(quiescence_ply),
            _ => true,
        }
    }

    fn begin_context(&self, position: &Position) -> Option<EvaluationContext> {
        #[cfg(feature = "halfkp64")]
        if let Self::HalfKpTactical(weights) = self {
            return weights
                .begin_selected_context(position)
                .map(EvaluationContext::HalfKp);
        }
        self.halfkp_model()?
            .begin_search_context(position)
            .map(EvaluationContext::HalfKp)
    }

    fn evaluate_context(&self, position: &Position, context: &EvaluationContext) -> Option<f32> {
        let EvaluationContext::HalfKp(ctx) = context;
        Some(
            self.halfkp_context_model(ctx)?
                .evaluate_search_context(position, ctx),
        )
    }

    fn commit_context_move(&self, context: &mut EvaluationContext, position: &Position) {
        let EvaluationContext::HalfKp(ctx) = context;
        if let Some(model) = self.halfkp_context_model(ctx) {
            model.commit_search_context_move(ctx, position);
        }
    }

    fn prepare_context_move(&self, context: &mut EvaluationContext, position: &Position, mv: Move) {
        let EvaluationContext::HalfKp(ctx) = context;
        if let Some(model) = self.halfkp_context_model(ctx) {
            model.prepare_search_context(ctx, position, mv);
        }
    }

    fn undo_context_move(&self, context: &mut EvaluationContext) {
        let EvaluationContext::HalfKp(ctx) = context;
        if let Some(model) = self.halfkp_context_model(ctx) {
            model.undo_search_context(ctx);
        }
    }
}
