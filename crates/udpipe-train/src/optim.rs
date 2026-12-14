//! Pure safe Rust Adam, AdamW, and LazyAdam optimizers with overflow-safe gradient clipping.
//!
//! Incorporates peak-normalized global L2 norm computation and decoupled weight
//! decay patterns inspired by Burn's optimizer architecture while operating
//! directly over `candle_core::Var` and `GradStore` without exposing `candle_core`
//! in public signatures.

// DD:DQ-14 — Mark AdamConfig and GradClip #[non_exhaustive] for forward evolution.
// DD:DQ-57 — Implement Adam, AdamW, LazyAdam, and overflow-safe GradClip in safe Rust.
// DD:F-1 — Reject non-finite gradients and invalid optimizer hyperparameters explicitly.
// DD:F-2 — Isolate candle_core::Var and GradStore behind crate-internal optimizer methods.

use candle_core::backprop::GradStore;
use candle_core::{Tensor, Var};
use udpipe_resf_infra::{UdpipeError, UdpipeResult};

use crate::device::map_candle_err;

/// Default Adam learning rate (`1e-3`).
pub const DEFAULT_LEARNING_RATE: f32 = 1e-3;
/// Default Adam first-moment decay (`0.9`).
pub const DEFAULT_BETA1: f32 = 0.9;
/// Default Adam second-moment decay (`0.999`).
pub const DEFAULT_BETA2: f32 = 0.999;
/// Default Adam numerical stability constant (`1e-8`).
pub const DEFAULT_EPS: f32 = 1e-8;

/// Gradient clipping strategy applied before each optimizer parameter update.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum GradClip {
    /// Disable gradient clipping.
    #[default]
    None,
    /// Rescale all gradients jointly so their global L2 norm does not exceed the threshold.
    GlobalNorm(f32),
    /// Clamp every gradient element independently into `[-threshold, +threshold]`.
    Value(f32),
}

impl GradClip {
    /// Validates that any configured clipping threshold is finite and strictly positive.
    pub fn validate(&self) -> UdpipeResult<()> {
        match *self {
            Self::None => Ok(()),
            Self::GlobalNorm(max_norm) => {
                if !max_norm.is_finite() || max_norm <= 0.0 {
                    return Err(UdpipeError::Config(format!(
                        "GradClip::GlobalNorm threshold must be finite and > 0, got {max_norm}"
                    )));
                }
                Ok(())
            }
            Self::Value(limit) => {
                if !limit.is_finite() || limit <= 0.0 {
                    return Err(UdpipeError::Config(format!(
                        "GradClip::Value threshold must be finite and > 0, got {limit}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Configuration for the unified Adam / AdamW / LazyAdam optimizer.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamConfig {
    /// Base learning rate (may be overridden per step by a learning-rate schedule).
    pub learning_rate: f32,
    /// Exponential decay rate for the first moment estimate (`[0.0, 1.0)`).
    pub beta1: f32,
    /// Exponential decay rate for the second moment estimate (`[0.0, 1.0)`).
    pub beta2: f32,
    /// Small positive denominator constant preventing division by zero.
    pub eps: f32,
    /// Weight decay coefficient (`>= 0.0`).
    pub weight_decay: f32,
    /// When `true`, applies decoupled weight decay (AdamW); when `false`, adds L2 penalty to gradients.
    pub decoupled_weight_decay: bool,
    /// Gradient clipping mode applied prior to updating moments.
    pub grad_clip: GradClip,
    /// When `true`, skips moment and parameter updates on zero-gradient rows of 2D embedding tables (LazyAdam).
    pub lazy_embedding_updates: bool,
}

impl Default for AdamConfig {
    fn default() -> Self {
        Self {
            learning_rate: DEFAULT_LEARNING_RATE,
            beta1: DEFAULT_BETA1,
            beta2: DEFAULT_BETA2,
            eps: DEFAULT_EPS,
            weight_decay: 0.0,
            decoupled_weight_decay: false,
            grad_clip: GradClip::None,
            lazy_embedding_updates: false,
        }
    }
}

impl AdamConfig {
    /// Creates a standard Adam configuration with the specified `learning_rate`.
    #[must_use]
    pub fn new(learning_rate: f32) -> Self {
        Self {
            learning_rate,
            ..Self::default()
        }
    }

    /// Creates an AdamW configuration with decoupled weight decay.
    #[must_use]
    pub fn adamw(learning_rate: f32, weight_decay: f32) -> Self {
        Self {
            learning_rate,
            weight_decay,
            decoupled_weight_decay: true,
            ..Self::default()
        }
    }

    /// Creates a LazyAdam configuration matching UDPipe 2's sparse embedding updates.
    #[must_use]
    pub fn lazy_adam(learning_rate: f32, beta2: f32) -> Self {
        Self {
            learning_rate,
            beta2,
            lazy_embedding_updates: true,
            ..Self::default()
        }
    }

    /// Returns a copy with an updated `beta1`.
    #[must_use]
    pub const fn with_beta1(mut self, beta1: f32) -> Self {
        self.beta1 = beta1;
        self
    }

    /// Returns a copy with an updated `beta2`.
    #[must_use]
    pub const fn with_beta2(mut self, beta2: f32) -> Self {
        self.beta2 = beta2;
        self
    }

    /// Returns a copy with an updated `eps`.
    #[must_use]
    pub const fn with_eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }

    /// Returns a copy with an updated `weight_decay` and decoupled flag.
    #[must_use]
    pub const fn with_weight_decay(mut self, weight_decay: f32, decoupled: bool) -> Self {
        self.weight_decay = weight_decay;
        self.decoupled_weight_decay = decoupled;
        self
    }

    /// Returns a copy with an updated [`GradClip`] policy.
    #[must_use]
    pub const fn with_grad_clip(mut self, grad_clip: GradClip) -> Self {
        self.grad_clip = grad_clip;
        self
    }

    /// Returns a copy toggling LazyAdam sparse row updates for embedding parameters.
    #[must_use]
    pub const fn with_lazy_embedding_updates(mut self, enabled: bool) -> Self {
        self.lazy_embedding_updates = enabled;
        self
    }

    /// Validates all optimizer hyperparameters.
    pub fn validate(&self) -> UdpipeResult<()> {
        if !self.learning_rate.is_finite() || self.learning_rate < 0.0 {
            return Err(UdpipeError::Config(format!(
                "Adam learning_rate must be finite and >= 0, got {}",
                self.learning_rate
            )));
        }
        if !self.beta1.is_finite() || !(0.0..1.0).contains(&self.beta1) {
            return Err(UdpipeError::Config(format!(
                "Adam beta1 must be in [0.0, 1.0), got {}",
                self.beta1
            )));
        }
        if !self.beta2.is_finite() || !(0.0..1.0).contains(&self.beta2) {
            return Err(UdpipeError::Config(format!(
                "Adam beta2 must be in [0.0, 1.0), got {}",
                self.beta2
            )));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(UdpipeError::Config(format!(
                "Adam eps must be finite and > 0, got {}",
                self.eps
            )));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(UdpipeError::Config(format!(
                "Adam weight_decay must be finite and >= 0, got {}",
                self.weight_decay
            )));
        }
        self.grad_clip.validate()?;
        Ok(())
    }
}

/// Descriptor registering one trainable `candle_core::Var` with [`AdamOptimizer`].
pub(crate) struct ParamSpec {
    pub var: Var,
    pub is_embedding: bool,
    pub apply_weight_decay: bool,
}

impl ParamSpec {
    pub(crate) fn dense(var: Var) -> Self {
        Self {
            var,
            is_embedding: false,
            apply_weight_decay: true,
        }
    }

    pub(crate) fn bias(var: Var) -> Self {
        Self {
            var,
            is_embedding: false,
            apply_weight_decay: false,
        }
    }

    pub(crate) fn embedding(var: Var) -> Self {
        Self {
            var,
            is_embedding: true,
            apply_weight_decay: true,
        }
    }
}

struct ParamState {
    var: Var,
    is_embedding: bool,
    apply_weight_decay: bool,
    m: Tensor,
    v: Tensor,
}

/// Internal stateful Adam / AdamW / LazyAdam optimizer operating on `candle_core::Var`.
pub(crate) struct AdamOptimizer {
    config: AdamConfig,
    step_count: u64,
    params: Vec<ParamState>,
}

impl AdamOptimizer {
    /// Initializes optimizer moment buffers for all registered `params`.
    pub(crate) fn new(params: Vec<ParamSpec>, config: AdamConfig) -> UdpipeResult<Self> {
        config.validate()?;
        let mut states = Vec::with_capacity(params.len());
        for spec in params {
            let m = spec
                .var
                .as_tensor()
                .zeros_like()
                .map_err(|err| map_candle_err("Adam init moment_1", err))?;
            let v = spec
                .var
                .as_tensor()
                .zeros_like()
                .map_err(|err| map_candle_err("Adam init moment_2", err))?;
            states.push(ParamState {
                var: spec.var,
                is_embedding: spec.is_embedding,
                apply_weight_decay: spec.apply_weight_decay,
                m,
                v,
            });
        }
        Ok(Self {
            config,
            step_count: 0,
            params: states,
        })
    }

    /// Performs a single optimization step using gradients from `grads` and explicit `learning_rate`.
    ///
    /// Returns the pre-clip global L2 gradient norm.
    pub(crate) fn step(&mut self, grads: &GradStore, learning_rate: f32) -> UdpipeResult<f32> {
        if !learning_rate.is_finite() || learning_rate < 0.0 {
            return Err(UdpipeError::Config(format!(
                "step learning_rate must be finite and >= 0, got {learning_rate}"
            )));
        }

        // 1. Collect gradients, validate finiteness, and compute overflow-safe peak-normalized L2 norm.
        let mut active_grads: Vec<Option<(Tensor, f64)>> = Vec::with_capacity(self.params.len());
        let mut max_peak = 0.0_f64;

        for state in &self.params {
            let Some(raw_grad) = grads.get(state.var.as_tensor()) else {
                active_grads.push(None);
                continue;
            };
            let grad = raw_grad.detach();
            let peak = validate_grad_finite_and_peak(&grad)?;
            if peak > max_peak {
                max_peak = peak;
            }
            active_grads.push(Some((grad, peak)));
        }

        let global_norm = if max_peak == 0.0 {
            0.0_f64
        } else {
            let mut scaled_sq_sum = 0.0_f64;
            for entry in &active_grads {
                if let Some((grad, peak)) = entry
                    && *peak > 0.0
                {
                    let scaled = grad
                        .affine(1.0 / max_peak, 0.0)
                        .map_err(|err| map_candle_err("global norm scale", err))?;
                    let sq_sum = scaled
                        .sqr()
                        .and_then(|t| t.sum_all())
                        .and_then(|t| t.to_scalar::<f32>())
                        .map_err(|err| map_candle_err("global norm sq_sum", err))?;
                    scaled_sq_sum += f64::from(sq_sum);
                }
            }
            max_peak * scaled_sq_sum.sqrt()
        };

        let global_scale = match self.config.grad_clip {
            GradClip::GlobalNorm(limit) if global_norm > f64::from(limit) => {
                Some(f64::from(limit) / global_norm)
            }
            _ => None,
        };

        self.step_count = self.step_count.saturating_add(1);
        let t = self.step_count as f64;
        let b1 = f64::from(self.config.beta1);
        let b2 = f64::from(self.config.beta2);
        let eps = f64::from(self.config.eps);
        let lr = f64::from(learning_rate);
        let wd = f64::from(self.config.weight_decay);

        let bias_corr1 = 1.0 - b1.powf(t);
        let bias_corr2 = 1.0 - b2.powf(t);
        let step_size = lr * bias_corr2.sqrt() / bias_corr1;
        let eps_scaled = eps * bias_corr2.sqrt();

        // 2. Apply clipping and update moments + variables.
        for (state, entry) in self.params.iter_mut().zip(active_grads) {
            let Some((mut grad, _)) = entry else {
                continue;
            };

            if let Some(scale) = global_scale {
                grad = grad
                    .affine(scale, 0.0)
                    .map_err(|err| map_candle_err("global norm clip", err))?;
            } else if let GradClip::Value(limit) = self.config.grad_clip {
                grad = grad
                    .clamp(-limit, limit)
                    .map_err(|err| map_candle_err("value clip", err))?;
            }

            let param = state.var.as_detached_tensor();
            if !self.config.decoupled_weight_decay && wd > 0.0 && state.apply_weight_decay {
                let decay_term = param
                    .affine(wd, 0.0)
                    .map_err(|err| map_candle_err("Adam L2 decay term", err))?;
                grad = grad
                    .add(&decay_term)
                    .map_err(|err| map_candle_err("Adam L2 grad add", err))?;
            }

            let new_m = state
                .m
                .affine(b1, 0.0)
                .and_then(|m_dec| m_dec.add(&grad.affine(1.0 - b1, 0.0)?))
                .map_err(|err| map_candle_err("Adam moment_1 update", err))?;
            let new_v = state
                .v
                .affine(b2, 0.0)
                .and_then(|v_dec| v_dec.add(&grad.sqr()?.affine(1.0 - b2, 0.0)?))
                .map_err(|err| map_candle_err("Adam moment_2 update", err))?;

            let denom = new_v
                .sqrt()
                .and_then(|s| s.affine(1.0, eps_scaled))
                .map_err(|err| map_candle_err("Adam denominator", err))?;
            let delta = new_m
                .div(&denom)
                .and_then(|d| d.affine(step_size, 0.0))
                .map_err(|err| map_candle_err("Adam update delta", err))?;

            let base_param =
                if self.config.decoupled_weight_decay && wd > 0.0 && state.apply_weight_decay {
                    param
                        .affine(1.0 - lr * wd, 0.0)
                        .map_err(|err| map_candle_err("AdamW decoupled decay", err))?
                } else {
                    param.clone()
                };
            let new_param = base_param
                .sub(&delta)
                .map_err(|err| map_candle_err("Adam parameter subtract", err))?;

            if self.config.lazy_embedding_updates && state.is_embedding && grad.rank() == 2 {
                // LazyAdam: preserve previous moments and weights on rows whose gradient is identically zero.
                let row_norm = grad
                    .abs()
                    .and_then(|g| g.sum_keepdim(1))
                    .map_err(|err| map_candle_err("LazyAdam row activity", err))?;
                let zero_scalar = Tensor::zeros_like(&row_norm)
                    .map_err(|err| map_candle_err("LazyAdam zero scalar", err))?;
                let active_mask = row_norm
                    .gt(&zero_scalar)
                    .and_then(|m| m.broadcast_as(grad.shape()))
                    .map_err(|err| map_candle_err("LazyAdam active mask", err))?;
                state.m = active_mask
                    .where_cond(&new_m, &state.m)
                    .map_err(|err| map_candle_err("LazyAdam m select", err))?;
                state.v = active_mask
                    .where_cond(&new_v, &state.v)
                    .map_err(|err| map_candle_err("LazyAdam v select", err))?;
                let masked_param = active_mask
                    .where_cond(&new_param, &param)
                    .map_err(|err| map_candle_err("LazyAdam param select", err))?;
                state
                    .var
                    .set(&masked_param)
                    .map_err(|err| map_candle_err("LazyAdam Var::set", err))?;
            } else {
                state.m = new_m;
                state.v = new_v;
                state
                    .var
                    .set(&new_param)
                    .map_err(|err| map_candle_err("Adam Var::set", err))?;
            }
        }

        Ok(global_norm as f32)
    }
}

fn validate_grad_finite_and_peak(grad: &Tensor) -> UdpipeResult<f64> {
    if grad.elem_count() == 0 {
        return Ok(0.0);
    }
    let sum = grad
        .sum_all()
        .and_then(|t| t.to_scalar::<f32>())
        .map_err(|err| map_candle_err("grad finiteness sum_all", err))?;
    let peak = grad
        .abs()
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.max(0))
        .and_then(|t| t.to_scalar::<f32>())
        .map_err(|err| map_candle_err("grad finiteness max_abs", err))?;
    if !sum.is_finite() || !peak.is_finite() {
        return Err(UdpipeError::Tensor(format!(
            "non-finite gradient detected during optimization (sum={sum}, max_abs={peak})"
        )));
    }
    Ok(f64::from(peak))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn adam_converges_on_convex_quadratic_and_supports_clipping() {
        let dev = Device::Cpu;
        // Minimize (x - 3)^2 + (y + 2)^2 starting at (0, 0).
        let x = Var::from_slice(&[0.0_f32, 0.0_f32], (2,), &dev).unwrap();
        let target = Tensor::from_slice(&[3.0_f32, -2.0_f32], (2,), &dev).unwrap();

        let cfg = AdamConfig::new(0.15).with_grad_clip(GradClip::GlobalNorm(1.0));
        let mut opt = AdamOptimizer::new(vec![ParamSpec::dense(x.clone())], cfg).unwrap();

        let mut last_loss = f32::INFINITY;
        for _ in 0..150 {
            let diff = x.as_tensor().sub(&target).unwrap();
            let loss = diff.sqr().unwrap().sum_all().unwrap();
            last_loss = loss.to_scalar::<f32>().unwrap();
            let grads = loss.backward().unwrap();
            let norm = opt.step(&grads, cfg.learning_rate).unwrap();
            assert!(norm.is_finite());
        }
        assert!(
            last_loss < 1e-4,
            "expected convergence, got loss={last_loss}"
        );
        let vals = x.as_tensor().to_vec1::<f32>().unwrap();
        assert!((vals[0] - 3.0).abs() < 1e-2);
        assert!((vals[1] + 2.0).abs() < 1e-2);
    }

    #[test]
    fn adamw_value_clip_and_lazy_adam_behave_as_specified() {
        let dev = Device::Cpu;
        let emb = Var::from_slice(&[1.0_f32, 2.0, 3.0, 4.0], (2, 2), &dev).unwrap();
        // Select only row 0 so row 1 receives an identically zero gradient.
        let idx = Tensor::from_slice(&[0u32], (1,), &dev).unwrap();
        let cfg = AdamConfig::lazy_adam(0.1, 0.99)
            .with_weight_decay(0.1, true)
            .with_grad_clip(GradClip::Value(0.5));
        let mut opt = AdamOptimizer::new(vec![ParamSpec::embedding(emb.clone())], cfg).unwrap();

        let selected = emb.as_tensor().index_select(&idx, 0).unwrap();
        let loss = selected.sqr().unwrap().sum_all().unwrap();
        let grads = loss.backward().unwrap();
        opt.step(&grads, cfg.learning_rate).unwrap();

        let rows = emb.as_tensor().to_vec2::<f32>().unwrap();
        // Row 0 moved toward zero, while untouched row 1 is preserved exactly by LazyAdam.
        assert!(rows[0][0] < 1.0 && rows[0][1] < 2.0);
        assert_eq!(rows[1], vec![3.0_f32, 4.0_f32]);
    }

    #[test]
    fn rejects_invalid_config_and_non_finite_gradients() {
        assert!(matches!(
            AdamConfig::new(-0.1).validate(),
            Err(UdpipeError::Config(_))
        ));
        assert!(matches!(
            AdamConfig::new(0.01).with_beta1(1.0).validate(),
            Err(UdpipeError::Config(_))
        ));
        assert!(matches!(
            AdamConfig::new(0.01)
                .with_grad_clip(GradClip::GlobalNorm(0.0))
                .validate(),
            Err(UdpipeError::Config(_))
        ));

        let dev = Device::Cpu;
        let x = Var::from_slice(&[1.0_f32], (1,), &dev).unwrap();
        let mut opt =
            AdamOptimizer::new(vec![ParamSpec::dense(x.clone())], AdamConfig::new(0.1)).unwrap();
        let mut grads = GradStore::default();
        grads.insert(
            x.as_tensor(),
            Tensor::from_slice(&[f32::NAN], (1,), &dev).unwrap(),
        );
        let err = opt.step(&grads, 0.1).unwrap_err();
        assert!(matches!(err, UdpipeError::Tensor(_)));
    }
}
