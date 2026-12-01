//! Library entry points behind the supported training CLIs.

pub mod bonanza_pairwise_train;
pub mod csa_policy_dump;
pub mod csa_rate_stats;
pub mod dataset_build;
pub mod game_dataset_audit;
pub mod halfkp_curriculum_audit;
pub mod halfkp_dataset_prepare;
pub mod halfkp_dataset_shard;
pub mod halfkp_exact_generate;
pub mod halfkp_factorization;
pub mod halfkp_game_generate;
pub mod halfkp_health_generate;
pub mod halfkp_kpp_train;
pub mod halfkp_mmto_audit;
pub mod halfkp_mmto_train;
pub mod halfkp_opening_report;
pub mod halfkp_policy_train;
pub mod halfkp_prediction_compare;
pub mod halfkp_promotion_match;
pub mod halfkp_rank_dataset;
pub mod halfkp_scratch_eval;
pub mod halfkp_scratch_init;
pub mod halfkp_scratch_train;
pub mod halfkp_search_dedup;
pub mod halfkp_search_gate;
pub mod halfkp_search_objective;
pub mod halfkp_search_objective_eval;
pub mod halfkp_search_shuffle;
pub mod halfkp_search_split_filter;
pub mod halfkp_search_teacher;
pub mod halfkp_search_train;
pub mod halfkp_static_gate;
pub mod halfkp_symmetry_generate;
pub mod halfkp_train;
pub mod halfkp_value_compare;
pub mod halfkp_wdl_audit;
pub mod jsonl_shard;
#[cfg(feature = "plotting-tools")]
pub mod kpp_learn;
pub mod kpp_position_pool;
#[cfg(feature = "plotting-tools")]
pub mod kpp_self_learn;
pub mod rank_stats;
pub mod scratch_lineage;

pub mod halfkp_frequency_evaluate {
    pub use super::halfkp_mmto_train::evaluate as run;
}
