use super::codec::HalfKpFeatureRow;
use super::HALFKP_HIDDEN;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m256, _mm256_add_ps, _mm256_load_ps, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_sub_ps,
};

#[inline]
pub(super) fn halfkp_avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn apply_feature_rows_avx2(
    hidden: &mut [f32; HALFKP_HIDDEN],
    rows: &[HalfKpFeatureRow],
    removed: &[usize],
    added: &[usize],
) {
    for lane in 0..(HALFKP_HIDDEN / 8) {
        let offset = lane * 8;
        let mut value = unsafe { _mm256_loadu_ps(hidden.as_ptr().add(offset)) };
        for &feature in removed {
            let row = &rows[feature].0;
            let delta = unsafe { std::arch::x86_64::_mm256_load_ps(row.as_ptr().add(offset)) };
            value = _mm256_sub_ps(value, delta);
        }
        for &feature in added {
            let row = &rows[feature].0;
            let delta = unsafe { std::arch::x86_64::_mm256_load_ps(row.as_ptr().add(offset)) };
            value = _mm256_add_ps(value, delta);
        }
        unsafe { _mm256_storeu_ps(hidden.as_mut_ptr().add(offset), value) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn accumulate_rows_avx2(
    hidden: &mut [f32; HALFKP_HIDDEN],
    bias: &[f32; HALFKP_HIDDEN],
    rows: &[HalfKpFeatureRow],
    features: &[usize],
) {
    for lane in 0..(HALFKP_HIDDEN / 8) {
        let offset = lane * 8;
        let mut value = unsafe { _mm256_loadu_ps(bias.as_ptr().add(offset)) };
        for &feature in features {
            let row = &rows[feature].0;
            let delta = unsafe { std::arch::x86_64::_mm256_load_ps(row.as_ptr().add(offset)) };
            value = _mm256_add_ps(value, delta);
        }
        unsafe { _mm256_storeu_ps(hidden.as_mut_ptr().add(offset), value) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn transform_rows_avx2(
    initial: &[f32; HALFKP_HIDDEN],
    rows: &[HalfKpFeatureRow],
    removed: &[usize],
    added: &[usize],
) -> [f32; HALFKP_HIDDEN] {
    let mut values: [__m256; HALFKP_HIDDEN / 8] =
        std::array::from_fn(|lane| unsafe { _mm256_loadu_ps(initial.as_ptr().add(lane * 8)) });
    for &feature in removed {
        let row = rows[feature].0.as_ptr();
        for (lane, value) in values.iter_mut().enumerate() {
            let delta = unsafe { _mm256_load_ps(row.add(lane * 8)) };
            *value = _mm256_sub_ps(*value, delta);
        }
    }
    for &feature in added {
        let row = rows[feature].0.as_ptr();
        for (lane, value) in values.iter_mut().enumerate() {
            let delta = unsafe { _mm256_load_ps(row.add(lane * 8)) };
            *value = _mm256_add_ps(*value, delta);
        }
    }
    let mut hidden = [0.0; HALFKP_HIDDEN];
    for (lane, value) in values.into_iter().enumerate() {
        unsafe { _mm256_storeu_ps(hidden.as_mut_ptr().add(lane * 8), value) };
    }
    hidden
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn clipped_readout_avx2(
    own: &[f32; HALFKP_HIDDEN],
    other: &[f32; HALFKP_HIDDEN],
    weights: &[f32; HALFKP_HIDDEN * 2 + 1],
) -> f32 {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let mut sum_own = _mm256_setzero_ps();
    let mut sum_other = _mm256_setzero_ps();
    for block in (0..HALFKP_HIDDEN).step_by(8) {
        let own_value = unsafe { _mm256_loadu_ps(own.as_ptr().add(block)) };
        let other_value = unsafe { _mm256_loadu_ps(other.as_ptr().add(block)) };
        let own_weight = unsafe { _mm256_loadu_ps(weights.as_ptr().add(block)) };
        let other_weight = unsafe { _mm256_loadu_ps(weights.as_ptr().add(HALFKP_HIDDEN + block)) };
        let own_hidden = _mm256_min_ps(_mm256_max_ps(own_value, zero), one);
        let other_hidden = _mm256_min_ps(_mm256_max_ps(other_value, zero), one);
        sum_own = _mm256_add_ps(sum_own, _mm256_mul_ps(own_hidden, own_weight));
        sum_other = _mm256_add_ps(sum_other, _mm256_mul_ps(other_hidden, other_weight));
    }
    let mut lanes = [0.0f32; 8];
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_add_ps(sum_own, sum_other)) };
    lanes.into_iter().sum()
}
