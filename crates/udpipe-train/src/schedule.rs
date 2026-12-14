//! Deterministic learning-rate schedules for tokenizer and UDPipe 2 training.
//!
//! Provides constant, step decay, piecewise-constant (`"40:1e-3,20:1e-4"`),
//! linear decay, cosine decay, and exponential (log-linear) decay schedules
//! evaluated in `f64` precision.

// DD:DQ-14 — Mark LrSchedule #[non_exhaustive] for forward scheduler additions.
// DD:DQ-57 — Implement Constant, StepDecay, PiecewiseConstant, LinearDecay, CosineDecay, and ExponentialDecay schedules.
// DD:F-1 — Reject invalid schedule parameters and zero denominators explicitly.

use udpipe_resf_infra::{UdpipeError, UdpipeResult};

/// Learning-rate schedule evaluated by 0-based epoch or step index.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum LrSchedule {
    /// Fixed learning rate throughout training.
    Constant(f32),
    /// Multiplies `initial` by `factor^(step / step_size)`.
    StepDecay {
        /// Initial learning rate (`>= 0.0`).
        initial: f32,
        /// Multiplicative decay factor per interval (`> 0.0`).
        factor: f32,
        /// Number of steps per decay interval (`>= 1`).
        step_size: usize,
    },
    /// Sequential `(duration, learning_rate)` stages matching UDPipe 2's `--epochs` syntax.
    PiecewiseConstant(Vec<(usize, f32)>),
    /// Linearly interpolates from `initial` to `final_lr` over `total_steps`, then holds `final_lr`.
    LinearDecay {
        /// Initial learning rate at step `0`.
        initial: f32,
        /// Final learning rate reached at `total_steps.saturating_sub(1)`.
        final_lr: f32,
        /// Total scheduled steps (`>= 1`).
        total_steps: usize,
    },
    /// Cosine annealing from `initial` down to `min_lr` over `total_steps`, then holds `min_lr`.
    CosineDecay {
        /// Initial learning rate at step `0`.
        initial: f32,
        /// Minimum learning rate reached at `total_steps.saturating_sub(1)`.
        min_lr: f32,
        /// Total scheduled steps (`>= 1`).
        total_steps: usize,
    },
    /// Exponential (log-linear) decay from `initial` to `final_lr` over `total_steps`,
    /// matching UDPipe 1's GRU tokenizer schedule with safe handling of `total_steps == 1`.
    ExponentialDecay {
        /// Initial learning rate (`> 0.0`).
        initial: f32,
        /// Final learning rate (`> 0.0`).
        final_lr: f32,
        /// Total scheduled steps (`>= 1`).
        total_steps: usize,
    },
}

impl LrSchedule {
    /// Parses a UDPipe 2 `--epochs` schedule specification such as `"40:1e-3,20:1e-4"`.
    pub fn parse_piecewise(spec: &str) -> UdpipeResult<Self> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(UdpipeError::InvalidOption(
                "piecewise learning-rate schedule cannot be empty".to_string(),
            ));
        }
        let mut stages = Vec::new();
        for part in trimmed.split(',') {
            let part = part.trim();
            let Some((epochs_str, lr_str)) = part.split_once(':') else {
                return Err(UdpipeError::InvalidOption(format!(
                    "invalid piecewise schedule segment '{part}' (expected '<epochs>:<lr>')"
                )));
            };
            let epochs = epochs_str.trim().parse::<usize>().map_err(|_| {
                UdpipeError::InvalidOption(format!(
                    "invalid epoch count '{epochs_str}' in schedule segment '{part}'"
                ))
            })?;
            let lr = lr_str.trim().parse::<f32>().map_err(|_| {
                UdpipeError::InvalidOption(format!(
                    "invalid learning rate '{lr_str}' in schedule segment '{part}'"
                ))
            })?;
            stages.push((epochs, lr));
        }
        let schedule = Self::PiecewiseConstant(stages);
        schedule.validate()?;
        Ok(schedule)
    }

    /// Validates all parameters of this schedule.
    pub fn validate(&self) -> UdpipeResult<()> {
        match self {
            Self::Constant(lr) => validate_non_negative_lr(*lr, "Constant"),
            Self::StepDecay {
                initial,
                factor,
                step_size,
            } => {
                validate_non_negative_lr(*initial, "StepDecay::initial")?;
                if !factor.is_finite() || *factor <= 0.0 {
                    return Err(UdpipeError::Config(format!(
                        "StepDecay factor must be finite and > 0, got {factor}"
                    )));
                }
                if *step_size == 0 {
                    return Err(UdpipeError::Config(
                        "StepDecay step_size must be at least 1".to_string(),
                    ));
                }
                Ok(())
            }
            Self::PiecewiseConstant(stages) => {
                if stages.is_empty() {
                    return Err(UdpipeError::Config(
                        "PiecewiseConstant schedule must contain at least one stage".to_string(),
                    ));
                }
                for (idx, &(duration, lr)) in stages.iter().enumerate() {
                    if duration == 0 {
                        return Err(UdpipeError::Config(format!(
                            "PiecewiseConstant stage {idx} duration must be at least 1"
                        )));
                    }
                    validate_non_negative_lr(lr, "PiecewiseConstant stage")?;
                }
                Ok(())
            }
            Self::LinearDecay {
                initial,
                final_lr,
                total_steps,
            } => {
                validate_non_negative_lr(*initial, "LinearDecay::initial")?;
                validate_non_negative_lr(*final_lr, "LinearDecay::final_lr")?;
                if *total_steps == 0 {
                    return Err(UdpipeError::Config(
                        "LinearDecay total_steps must be at least 1".to_string(),
                    ));
                }
                Ok(())
            }
            Self::CosineDecay {
                initial,
                min_lr,
                total_steps,
            } => {
                validate_non_negative_lr(*initial, "CosineDecay::initial")?;
                validate_non_negative_lr(*min_lr, "CosineDecay::min_lr")?;
                if *min_lr > *initial {
                    return Err(UdpipeError::Config(format!(
                        "CosineDecay min_lr ({min_lr}) must not exceed initial ({initial})"
                    )));
                }
                if *total_steps == 0 {
                    return Err(UdpipeError::Config(
                        "CosineDecay total_steps must be at least 1".to_string(),
                    ));
                }
                Ok(())
            }
            Self::ExponentialDecay {
                initial,
                final_lr,
                total_steps,
            } => {
                if !initial.is_finite() || *initial <= 0.0 {
                    return Err(UdpipeError::Config(format!(
                        "ExponentialDecay initial learning rate must be finite and > 0, got {initial}"
                    )));
                }
                if !final_lr.is_finite() || *final_lr <= 0.0 {
                    return Err(UdpipeError::Config(format!(
                        "ExponentialDecay final learning rate must be finite and > 0, got {final_lr}"
                    )));
                }
                if *total_steps == 0 {
                    return Err(UdpipeError::Config(
                        "ExponentialDecay total_steps must be at least 1".to_string(),
                    ));
                }
                Ok(())
            }
        }
    }

    /// Evaluates the learning rate at 0-based `step`.
    #[must_use]
    pub fn lr_at(&self, step: usize) -> f32 {
        match self {
            Self::Constant(lr) => *lr,
            Self::StepDecay {
                initial,
                factor,
                step_size,
            } => {
                if *step_size == 0 {
                    return *initial;
                }
                let exp = (step / *step_size).min(i32::MAX as usize) as i32;
                (f64::from(*initial) * f64::from(*factor).powi(exp)) as f32
            }
            Self::PiecewiseConstant(stages) => {
                let mut offset = 0usize;
                for &(duration, lr) in stages {
                    let end = offset.saturating_add(duration);
                    if step < end {
                        return lr;
                    }
                    offset = end;
                }
                stages.last().map_or(0.0, |&(_, lr)| lr)
            }
            Self::LinearDecay {
                initial,
                final_lr,
                total_steps,
            } => {
                if *total_steps <= 1 {
                    return *initial;
                }
                let denom = (*total_steps - 1) as f64;
                let progress = (step as f64 / denom).min(1.0);
                let init = f64::from(*initial);
                let fin = f64::from(*final_lr);
                (init + (fin - init) * progress) as f32
            }
            Self::CosineDecay {
                initial,
                min_lr,
                total_steps,
            } => {
                if *total_steps <= 1 {
                    return *initial;
                }
                let denom = (*total_steps - 1) as f64;
                let progress = (step as f64 / denom).min(1.0);
                let init = f64::from(*initial);
                let min = f64::from(*min_lr);
                let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
                (min + (init - min) * cosine) as f32
            }
            Self::ExponentialDecay {
                initial,
                final_lr,
                total_steps,
            } => {
                if *total_steps <= 1 || initial == final_lr {
                    return *initial;
                }
                let denom = (*total_steps - 1) as f64;
                let progress = (step as f64 / denom).min(1.0);
                let ln_init = f64::from(*initial).ln();
                let ln_fin = f64::from(*final_lr).ln();
                (ln_init + (ln_fin - ln_init) * progress).exp() as f32
            }
        }
    }
}

fn validate_non_negative_lr(lr: f32, label: &str) -> UdpipeResult<()> {
    if !lr.is_finite() || lr < 0.0 {
        return Err(UdpipeError::Config(format!(
            "{label} learning rate must be finite and >= 0, got {lr}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluates_all_schedule_variants_at_boundaries() {
        let constant = LrSchedule::Constant(0.01);
        constant.validate().unwrap();
        assert_eq!(constant.lr_at(0), 0.01);
        assert_eq!(constant.lr_at(50), 0.01);

        let step = LrSchedule::StepDecay {
            initial: 0.5,
            factor: 0.1,
            step_size: 3,
        };
        step.validate().unwrap();
        assert!((step.lr_at(0) - 0.5).abs() < 1e-6);
        assert!((step.lr_at(2) - 0.5).abs() < 1e-6);
        assert!((step.lr_at(3) - 0.05).abs() < 1e-6);
        assert!((step.lr_at(6) - 0.005).abs() < 1e-6);

        let pw = LrSchedule::parse_piecewise("40:1e-3,20:1e-4").unwrap();
        assert!((pw.lr_at(0) - 1e-3).abs() < 1e-7);
        assert!((pw.lr_at(39) - 1e-3).abs() < 1e-7);
        assert!((pw.lr_at(40) - 1e-4).abs() < 1e-7);
        assert!((pw.lr_at(99) - 1e-4).abs() < 1e-7);

        let linear = LrSchedule::LinearDecay {
            initial: 1.0,
            final_lr: 0.2,
            total_steps: 5,
        };
        linear.validate().unwrap();
        assert!((linear.lr_at(0) - 1.0).abs() < 1e-6);
        assert!((linear.lr_at(2) - 0.6).abs() < 1e-6);
        assert!((linear.lr_at(4) - 0.2).abs() < 1e-6);
        assert!((linear.lr_at(10) - 0.2).abs() < 1e-6);

        let cosine = LrSchedule::CosineDecay {
            initial: 0.5,
            min_lr: 0.1,
            total_steps: 3,
        };
        cosine.validate().unwrap();
        assert!((cosine.lr_at(0) - 0.5).abs() < 1e-6);
        assert!((cosine.lr_at(1) - 0.3).abs() < 1e-6);
        assert!((cosine.lr_at(2) - 0.1).abs() < 1e-6);
        assert!((cosine.lr_at(5) - 0.1).abs() < 1e-6);

        let exp = LrSchedule::ExponentialDecay {
            initial: 0.01,
            final_lr: 0.0001,
            total_steps: 3,
        };
        exp.validate().unwrap();
        assert!((exp.lr_at(0) - 0.01).abs() < 1e-6);
        assert!((exp.lr_at(1) - 0.001).abs() < 1e-6);
        assert!((exp.lr_at(2) - 0.0001).abs() < 1e-6);

        // Single-step exponential decay must not divide by zero.
        let exp1 = LrSchedule::ExponentialDecay {
            initial: 0.005,
            final_lr: 0.001,
            total_steps: 1,
        };
        exp1.validate().unwrap();
        assert!((exp1.lr_at(0) - 0.005).abs() < 1e-6);
    }

    #[test]
    fn rejects_invalid_schedules() {
        assert!(matches!(
            LrSchedule::Constant(-0.1).validate(),
            Err(UdpipeError::Config(_))
        ));
        assert!(matches!(
            LrSchedule::StepDecay {
                initial: 0.1,
                factor: 0.5,
                step_size: 0
            }
            .validate(),
            Err(UdpipeError::Config(_))
        ));
        assert!(matches!(
            LrSchedule::CosineDecay {
                initial: 0.1,
                min_lr: 0.2,
                total_steps: 5
            }
            .validate(),
            Err(UdpipeError::Config(_))
        ));
        assert!(matches!(
            LrSchedule::parse_piecewise("40:1e-3,bad"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            LrSchedule::parse_piecewise("0:1e-3"),
            Err(UdpipeError::Config(_))
        ));
    }
}
