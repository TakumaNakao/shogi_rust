//! Optional correction on top of the frozen HalfKP readout.
//! Input-major matrices keep each group of output neurons contiguous.
use anyhow::{ensure, Result};

#[derive(Clone, Debug)]
pub(super) struct Residual {
    first: [[f32; 32]; 128],
    bias1: [f32; 32],
    second: [[f32; 16]; 32],
    bias2: [f32; 16],
    head: [f32; 16],
    bias: f32,
}

impl Residual {
    pub(super) const BYTES: usize = (128 * 32 + 32 + 32 * 16 + 16 + 16 + 1) * 4;

    pub(super) fn decode(bytes: &[u8]) -> Result<Box<Self>> {
        ensure!(bytes.len() == Self::BYTES, "invalid residual length");
        let (encoded, _) = bytes.as_chunks::<4>();
        let mut values = encoded.iter().copied().map(f32::from_le_bytes);
        ensure!(
            values.clone().all(|x| x.is_finite() && x.abs() <= 8.0),
            "invalid residual weight"
        );
        let mut next = || values.next().unwrap();
        Ok(Box::new(Self {
            first: std::array::from_fn(|_| std::array::from_fn(|_| next())),
            bias1: std::array::from_fn(|_| next()),
            second: std::array::from_fn(|_| std::array::from_fn(|_| next())),
            bias2: std::array::from_fn(|_| next()),
            head: std::array::from_fn(|_| next()),
            bias: next(),
        }))
    }

    #[inline]
    pub(super) fn correction(&self, own: &[f32; 64], other: &[f32; 64]) -> f32 {
        let mut a = self.bias1;
        for (half, x) in [own, other].into_iter().enumerate() {
            for (i, &value) in x.iter().enumerate() {
                let centered = 2.0 * value.clamp(0.0, 1.0) - 1.0;
                let row = &self.first[half * 64 + i];
                for j in 0..32 {
                    a[j] += centered * row[j];
                }
            }
        }
        let mut b = self.bias2;
        for (i, value) in a.iter().enumerate() {
            let h = value.clamp(0.0, 1.0);
            for (out, &w) in b.iter_mut().zip(&self.second[i]) {
                *out += h * w;
            }
        }
        let mut y = self.bias;
        for (&v, &w) in b.iter().zip(&self.head) {
            y += v.clamp(0.0, 1.0) * w;
        }
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn residual_uses_both_perspectives_and_checks_encoding() {
        let mut bytes = vec![0u8; Residual::BYTES];
        let a = [1.0; 64];
        let b = [0.0; 64];
        assert_eq!(Residual::decode(&bytes).unwrap().correction(&a, &b), 0.);
        let mut put =
            |idx: usize, x: f32| bytes[4 * idx..4 * idx + 4].copy_from_slice(&x.to_le_bytes());
        put(3, 0.125);
        put(64 * 32 + 3, -0.25);
        put(128 * 32 + 32 + 3 * 16 + 2, 0.5);
        put(128 * 32 + 32 + 32 * 16 + 16 + 2, 0.25);
        let net = Residual::decode(&bytes).unwrap();
        assert_eq!(net.correction(&a, &b), 0.046875);
        assert_eq!(net.correction(&b, &a), 0.);
        assert!(Residual::decode(&bytes[1..]).is_err());
        bytes[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Residual::decode(&bytes).is_err());
    }
}
