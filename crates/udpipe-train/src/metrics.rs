//! Epoch reporting, early stopping, and lightweight training observers.
//!
//! Combines Burn's patience-based early stopping structure with CubeCL's
//! zero-overhead observer pattern for deterministic, thread-safe training loops.

// DD:DQ-14 — Mark EpochReport and EarlyStoppingConfig #[non_exhaustive] for forward evolution.
// DD:DQ-57 — Implement EpochReport, EarlyStoppingConfig, EarlyStopper, and TrainObserver.
// DD:F-1 — Validate early-stopping configuration bounds deterministically.

use std::collections::BTreeMap;

use udpipe_resf_infra::{UdpipeError, UdpipeResult};

/// Default early-stopping patience in epochs matching UDPipe 1's GRU tokenizer trainer (`30`).
pub const DEFAULT_EARLY_STOPPING_PATIENCE: usize = 30;

/// Structured per-epoch progress report emitted to [`TrainObserver`] implementations.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct EpochReport {
    /// 1-based epoch number.
    pub epoch: usize,
    /// Mean training loss over the epoch.
    pub train_loss: f64,
    /// Effective learning rate used during the epoch.
    pub learning_rate: f32,
    /// Validation score computed on the heldout dataset, if provided.
    pub dev_score: Option<f64>,
    /// Whether this epoch achieved a new best validation score.
    pub is_best: bool,
    /// Additional trainer-specific scalar diagnostics (deterministic `BTreeMap` order).
    pub details: BTreeMap<String, f64>,
}

impl EpochReport {
    /// Creates a new [`EpochReport`] with an empty `details` map.
    #[must_use]
    pub fn new(
        epoch: usize,
        train_loss: f64,
        learning_rate: f32,
        dev_score: Option<f64>,
        is_best: bool,
    ) -> Self {
        Self {
            epoch,
            train_loss,
            learning_rate,
            dev_score,
            is_best,
            details: BTreeMap::new(),
        }
    }

    /// Inserts a named diagnostic metric into [`Self::details`].
    #[must_use]
    pub fn with_detail(mut self, key: impl Into<String>, value: f64) -> Self {
        self.details.insert(key.into(), value);
        self
    }
}

/// Configuration controlling validation-score early stopping (higher score is better).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EarlyStoppingConfig {
    /// Whether early stopping and best-epoch restoration are active.
    pub enabled: bool,
    /// Maximum number of consecutive epochs without improvement allowed before stopping.
    pub patience: usize,
    /// Minimum strictly positive gain over the current best score required to count as an improvement.
    pub min_delta: f64,
}

impl Default for EarlyStoppingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            patience: DEFAULT_EARLY_STOPPING_PATIENCE,
            min_delta: 0.0,
        }
    }
}

impl EarlyStoppingConfig {
    /// Creates an enabled [`EarlyStoppingConfig`] with the given `patience` and `min_delta = 0.0`.
    #[must_use]
    pub const fn new(patience: usize) -> Self {
        Self {
            enabled: true,
            patience,
            min_delta: 0.0,
        }
    }

    /// Creates a disabled [`EarlyStoppingConfig`].
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            patience: DEFAULT_EARLY_STOPPING_PATIENCE,
            min_delta: 0.0,
        }
    }

    /// Returns a copy with an updated `min_delta`.
    #[must_use]
    pub const fn with_min_delta(mut self, min_delta: f64) -> Self {
        self.min_delta = min_delta;
        self
    }

    /// Validates that `patience >= 1` when enabled and `min_delta` is finite and non-negative.
    pub fn validate(&self) -> UdpipeResult<()> {
        if !self.min_delta.is_finite() || self.min_delta < 0.0 {
            return Err(UdpipeError::Config(format!(
                "EarlyStoppingConfig min_delta must be finite and >= 0, got {}",
                self.min_delta
            )));
        }
        if self.enabled && self.patience == 0 {
            return Err(UdpipeError::Config(
                "EarlyStoppingConfig patience must be at least 1 when enabled".to_string(),
            ));
        }
        Ok(())
    }
}

/// Outcome returned by [`EarlyStopper::observe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EarlyStopDecision {
    pub is_best: bool,
    pub should_stop: bool,
}

/// Stateful higher-is-better early-stopping tracker.
#[derive(Debug, Clone)]
pub(crate) struct EarlyStopper {
    config: EarlyStoppingConfig,
    best_score: Option<f64>,
    best_epoch: usize,
    epochs_since_best: usize,
}

impl EarlyStopper {
    pub(crate) fn new(config: EarlyStoppingConfig) -> UdpipeResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            best_score: None,
            best_epoch: 0,
            epochs_since_best: 0,
        })
    }

    /// Records the validation `score` at 1-based `epoch` and returns whether it is a new best
    /// and whether training should terminate.
    pub(crate) fn observe(&mut self, epoch: usize, score: f64) -> EarlyStopDecision {
        if !self.config.enabled || !score.is_finite() {
            return EarlyStopDecision {
                is_best: false,
                should_stop: false,
            };
        }

        let improved = match self.best_score {
            None => true,
            Some(best) => score > best + self.config.min_delta,
        };

        if improved {
            self.best_score = Some(score);
            self.best_epoch = epoch;
            self.epochs_since_best = 0;
            EarlyStopDecision {
                is_best: true,
                should_stop: false,
            }
        } else {
            self.epochs_since_best = self.epochs_since_best.saturating_add(1);
            EarlyStopDecision {
                is_best: false,
                should_stop: self.epochs_since_best > self.config.patience,
            }
        }
    }

    #[must_use]
    pub(crate) const fn best_epoch(&self) -> usize {
        self.best_epoch
    }

    #[must_use]
    pub(crate) const fn best_score(&self) -> Option<f64> {
        self.best_score
    }
}

/// Callback interface notified after each completed training epoch.
pub trait TrainObserver: Send {
    /// Invoked once per completed epoch with the latest [`EpochReport`].
    fn on_epoch_end(&mut self, report: &EpochReport);
}

/// Zero-overhead [`TrainObserver`] that discards all epoch reports.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopObserver;

impl TrainObserver for NoopObserver {
    fn on_epoch_end(&mut self, _report: &EpochReport) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn early_stopper_tracks_best_and_triggers_after_patience_exceeded() {
        // Patience = 2 means > 2 non-improving epochs triggers stop (matching original `epoch - best > patience`).
        let mut stopper = EarlyStopper::new(EarlyStoppingConfig::new(2)).unwrap();

        let d1 = stopper.observe(1, 0.50);
        assert_eq!(
            d1,
            EarlyStopDecision {
                is_best: true,
                should_stop: false
            }
        );
        let d2 = stopper.observe(2, 0.70);
        assert!(d2.is_best && !d2.should_stop);
        let d3 = stopper.observe(3, 0.70);
        assert!(!d3.is_best && !d3.should_stop);
        let d4 = stopper.observe(4, 0.65);
        assert!(!d4.is_best && !d4.should_stop);
        let d5 = stopper.observe(5, 0.68);
        assert!(!d5.is_best && d5.should_stop);

        assert_eq!(stopper.best_epoch(), 2);
        assert_eq!(stopper.best_score(), Some(0.70));
    }

    #[test]
    fn disabled_and_min_delta_configurations_validate_properly() {
        let mut disabled = EarlyStopper::new(EarlyStoppingConfig::disabled()).unwrap();
        for epoch in 1..=5 {
            let d = disabled.observe(epoch, 0.5);
            assert!(!d.is_best && !d.should_stop);
        }

        let mut delta =
            EarlyStopper::new(EarlyStoppingConfig::new(1).with_min_delta(0.05)).unwrap();
        assert!(delta.observe(1, 0.50).is_best);
        // Gain of 0.02 does not exceed min_delta = 0.05.
        assert!(!delta.observe(2, 0.52).is_best);
        assert!(delta.observe(3, 0.51).should_stop);

        assert!(matches!(
            EarlyStoppingConfig::new(0).validate(),
            Err(UdpipeError::Config(_))
        ));
        assert!(matches!(
            EarlyStoppingConfig::new(1).with_min_delta(-0.1).validate(),
            Err(UdpipeError::Config(_))
        ));
    }
}
