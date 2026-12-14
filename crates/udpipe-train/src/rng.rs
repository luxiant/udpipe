//! Pure safe Rust deterministic PRNG and `f32` parameter initializers.
//!
//! Uses a fixed-algorithm SplitMix64 generator with zero external RNG crate
//! dependencies so weight initialization, dropout masks, and corpus shuffling
//! are bit-identical across runs and platforms for a given seed.

// DD:DQ-57 — Implement deterministic SplitMix64 TrainRng and Glorot/uniform/constant initializers.
// DD:F-1 — Guarantee deterministic parameter initialization and shuffling from explicit seeds.

use candle_core::{Device, Var};
use udpipe_resf_infra::{UdpipeError, UdpipeResult};

use crate::device::map_candle_err;

/// Default random seed matching UDPipe 2's `--seed 42` convention.
pub const DEFAULT_SEED: u64 = 42;

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_MUL1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_MUL2: u64 = 0x94D0_49BB_1331_11EB;

/// Deterministic pseudo-random number generator (SplitMix64) for training workflows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainRng {
    state: u64,
}

impl Default for TrainRng {
    fn default() -> Self {
        Self::new(DEFAULT_SEED)
    }
}

impl TrainRng {
    /// Creates a new [`TrainRng`] initialized with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next deterministic 64-bit unsigned integer.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(SPLITMIX_GAMMA);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(SPLITMIX_MUL1);
        z = (z ^ (z >> 27)).wrapping_mul(SPLITMIX_MUL2);
        z ^ (z >> 31)
    }

    /// Generates a deterministic `f32` uniformly distributed in `[0.0, 1.0)`.
    pub fn next_f32_unit(&mut self) -> f32 {
        // Use the top 24 bits to fill the IEEE 754 binary32 significand cleanly.
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0_f32 / ((1u32 << 24) as f32))
    }

    /// Generates a deterministic `f32` uniformly distributed in `[low, high)`.
    pub fn uniform_f32(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.next_f32_unit()
    }

    /// Generates a deterministic `f32` drawn from `Normal(mean, std_dev^2)` via Box-Muller.
    pub fn normal_f32(&mut self, mean: f32, std_dev: f32) -> f32 {
        let u1 = self.next_f32_unit().max(f32::MIN_POSITIVE);
        let u2 = self.next_f32_unit();
        let radius = (-2.0_f32 * u1.ln()).sqrt();
        let angle = 2.0_f32 * std::f32::consts::PI * u2;
        mean + std_dev * radius * angle.cos()
    }

    /// Returns `true` with probability `prob` (`prob <= 0.0` -> `false`, `prob >= 1.0` -> `true`).
    pub fn bernoulli(&mut self, prob: f32) -> bool {
        if prob <= 0.0 {
            false
        } else if prob >= 1.0 {
            true
        } else {
            self.next_f32_unit() < prob
        }
    }

    /// Deterministically shuffles `slice` in place using Fisher-Yates.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        if slice.len() <= 1 {
            return;
        }
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }

    /// Generates `len` values filled with `value`, rejecting non-finite constants.
    pub fn init_constant(len: usize, value: f32) -> UdpipeResult<Vec<f32>> {
        if !value.is_finite() {
            return Err(UdpipeError::Config(format!(
                "constant initializer value must be finite, got {value}"
            )));
        }
        Ok(vec![value; len])
    }

    /// Generates `len` values uniformly distributed in `[-range, +range]`.
    pub fn init_uniform_range(&mut self, len: usize, range: f32) -> UdpipeResult<Vec<f32>> {
        if !range.is_finite() || range < 0.0 {
            return Err(UdpipeError::Config(format!(
                "uniform initialization range must be finite and >= 0, got {range}"
            )));
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.uniform_f32(-range, range));
        }
        Ok(out)
    }

    /// Generates `fan_in * fan_out` weights using Glorot (Xavier) uniform initialization.
    pub fn init_glorot_uniform(&mut self, fan_in: usize, fan_out: usize) -> UdpipeResult<Vec<f32>> {
        let len = validate_fan_dims(fan_in, fan_out)?;
        let limit = (6.0_f64 / ((fan_in + fan_out) as f64)).sqrt() as f32;
        self.init_uniform_range(len, limit)
    }

    /// Generates `fan_in * fan_out` weights using Glorot (Xavier) normal initialization.
    pub fn init_glorot_normal(&mut self, fan_in: usize, fan_out: usize) -> UdpipeResult<Vec<f32>> {
        let len = validate_fan_dims(fan_in, fan_out)?;
        let std_dev = (2.0_f64 / ((fan_in + fan_out) as f64)).sqrt() as f32;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.normal_f32(0.0, std_dev));
        }
        Ok(out)
    }

    /// Builds a deterministic inverted dropout mask of length `len` (`0.0` or `1 / (1 - dropout)`).
    pub fn dropout_mask(&mut self, len: usize, dropout: f32) -> UdpipeResult<Vec<f32>> {
        if !dropout.is_finite() || !(0.0..1.0).contains(&dropout) {
            return Err(UdpipeError::Config(format!(
                "dropout rate must be in [0.0, 1.0), got {dropout}"
            )));
        }
        if dropout == 0.0 {
            return Ok(vec![1.0_f32; len]);
        }
        let scale = 1.0_f32 / (1.0_f32 - dropout);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            if self.bernoulli(dropout) {
                out.push(0.0_f32);
            } else {
                out.push(scale);
            }
        }
        Ok(out)
    }
}

fn validate_fan_dims(fan_in: usize, fan_out: usize) -> UdpipeResult<usize> {
    if fan_in == 0 || fan_out == 0 {
        return Err(UdpipeError::Config(format!(
            "Glorot initializer requires positive fan_in and fan_out, got ({fan_in}, {fan_out})"
        )));
    }
    fan_in.checked_mul(fan_out).ok_or_else(|| {
        UdpipeError::Config(format!(
            "Glorot initializer shape ({fan_in}, {fan_out}) overflows element count"
        ))
    })
}

/// Loads a validated `f32` buffer into a trainable `candle_core::Var` on `device`.
pub(crate) fn var_from_f32(data: Vec<f32>, shape: &[usize], device: &Device) -> UdpipeResult<Var> {
    Var::from_vec(data, shape, device).map_err(|err| map_candle_err("Var::from_vec", err))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_determinism_holds_for_sequences_shuffles_and_initializers() {
        let mut rng_a = TrainRng::new(12345);
        let mut rng_b = TrainRng::new(12345);

        let seq_a: Vec<u64> = (0..16).map(|_| rng_a.next_u64()).collect();
        let seq_b: Vec<u64> = (0..16).map(|_| rng_b.next_u64()).collect();
        assert_eq!(seq_a, seq_b);

        let mut items_a: Vec<usize> = (0..20).collect();
        let mut items_b: Vec<usize> = (0..20).collect();
        rng_a.shuffle(&mut items_a);
        rng_b.shuffle(&mut items_b);
        assert_eq!(items_a, items_b);

        let gu_a = rng_a.init_glorot_uniform(16, 24).unwrap();
        let gu_b = rng_b.init_glorot_uniform(16, 24).unwrap();
        assert_eq!(gu_a, gu_b);
        assert_eq!(gu_a.len(), 16 * 24);
        let limit = (6.0_f64 / 40.0).sqrt() as f32;
        assert!(gu_a.iter().all(|&v| v.is_finite() && v.abs() <= limit));

        let gn_a = rng_a.init_glorot_normal(16, 24).unwrap();
        let gn_b = rng_b.init_glorot_normal(16, 24).unwrap();
        assert_eq!(gn_a, gn_b);
        assert!(gn_a.iter().all(|v| v.is_finite()));

        assert_eq!(TrainRng::init_constant(4, 1.0).unwrap(), vec![1.0; 4]);
    }

    #[test]
    fn rejects_invalid_initializer_and_dropout_parameters() {
        let mut rng = TrainRng::default();
        assert!(matches!(
            TrainRng::init_constant(4, f32::NAN),
            Err(UdpipeError::Config(_))
        ));
        assert!(matches!(
            rng.init_uniform_range(4, -0.1),
            Err(UdpipeError::Config(_))
        ));
        assert!(matches!(
            rng.init_glorot_uniform(0, 8),
            Err(UdpipeError::Config(_))
        ));
        assert!(matches!(
            rng.init_glorot_normal(8, 0),
            Err(UdpipeError::Config(_))
        ));
        assert!(matches!(
            rng.dropout_mask(8, 1.0),
            Err(UdpipeError::Config(_))
        ));
        assert!(matches!(
            rng.dropout_mask(8, -0.1),
            Err(UdpipeError::Config(_))
        ));
    }
}
