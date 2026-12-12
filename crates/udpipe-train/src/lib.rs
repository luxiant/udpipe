//! UDPipe pure-Rust training infrastructure and model trainers.
//!
//! Isolates `candle-core` automatic differentiation behind internal wrappers and
//! [`udpipe_infra::UdpipeError`], keeping the default `udpipe` inference crate
//! free of heavy ML dependencies unless the optional `train` feature is enabled.

// DD:DQ-56 — Isolate candle-core behind udpipe-train and optional udpipe train/GPU features.
// DD:DQ-57 — Re-export common deterministic training infrastructure modules and types.
// DD:DQ-58 — Re-export GruTokenizerTrainer and its configuration/output types.
// DD:DQ-59 — Re-export MultiwordSplitterTrainer and .udpipe v3 Section 1 packager APIs.
// DD:DQ-60 — Enforce deny(unsafe_code) and missing_docs across udpipe-train.
// DD:DQ-62 — Keep candle-core UDPipe 2 graph module strictly crate-internal.
// DD:DQ-64 — Re-export Udpipe2Trainer, Udpipe2TrainerConfig, Udpipe2TrainOutput, and DevMetric.
// DD:DQ-65 — Re-export ConsistentFeatsMode and dual-path consistent_feats generators.
// DD:DQ-66 — Expose training-2 public APIs through udpipe::train without leaking candle_core.
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod consistent_feats;
pub mod device;
pub mod metrics;
pub mod multiword;
pub mod optim;
pub mod rng;
pub mod schedule;
pub mod tokenizer_gru;
pub(crate) mod udpipe2_graph;
pub mod udpipe2_trainer;
pub mod udpipe_pack;

pub use consistent_feats::{
    ConsistentFeatsMode, consistent_feats_from_sentences, consistent_feats_from_valrules_json,
};
pub use device::TrainDevice;
pub use metrics::{
    DEFAULT_EARLY_STOPPING_PATIENCE, EarlyStoppingConfig, EpochReport, NoopObserver, TrainObserver,
};
pub use multiword::{
    DEFAULT_SUFFIX_NEGATIVE_PENALTY, MultiwordSplitterTrainer, MultiwordSplitterTrainerConfig,
};
pub use optim::{
    AdamConfig, DEFAULT_BETA1, DEFAULT_BETA2, DEFAULT_EPS, DEFAULT_LEARNING_RATE, GradClip,
};
pub use rng::{DEFAULT_SEED, TrainRng};
pub use schedule::LrSchedule;
pub use tokenizer_gru::{
    DEFAULT_GRU_BATCH_SIZE, DEFAULT_GRU_DIMENSION, DEFAULT_GRU_DROPOUT, DEFAULT_GRU_EPOCHS,
    DEFAULT_GRU_INIT_RANGE, DEFAULT_GRU_INSTANCES_PER_EPOCH, DEFAULT_GRU_LEARNING_RATE,
    DEFAULT_GRU_LEARNING_RATE_FINAL, DEFAULT_GRU_SEGMENT_SIZE, GruTokenizerTrainOutput,
    GruTokenizerTrainer, GruTokenizerTrainerConfig, MIN_GRU_SEGMENT_SIZE,
};
pub use udpipe_pack::{
    TokenizerPackInput, pack_tokenizer_udpipe_bytes, pack_tokenizer_udpipe_file,
};
pub use udpipe2_trainer::{
    DEFAULT_UDPIPE2_BATCH_SIZE, DEFAULT_UDPIPE2_BETA1, DEFAULT_UDPIPE2_BETA2,
    DEFAULT_UDPIPE2_CHAR_DROPOUT, DEFAULT_UDPIPE2_CLIP_GRADIENT, DEFAULT_UDPIPE2_DROPOUT,
    DEFAULT_UDPIPE2_EPOCHS_SCHEDULE, DEFAULT_UDPIPE2_EPS, DEFAULT_UDPIPE2_LABEL_SMOOTHING,
    DEFAULT_UDPIPE2_MAX_FORM_LENGTH, DEFAULT_UDPIPE2_MAX_SENTENCE_LEN,
    DEFAULT_UDPIPE2_MIN_EPOCH_BATCHES, DEFAULT_UDPIPE2_MIN_FORM_FREQUENCY,
    DEFAULT_UDPIPE2_WORD_DROPOUT, DevMetric, Udpipe2TrainOutput, Udpipe2Trainer,
    Udpipe2TrainerConfig,
};
