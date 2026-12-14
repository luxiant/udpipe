//! Pure safe Rust Layer 5 training infrastructure, model trainers, and offline model
//! converters for `udpipe-resf`.
//!
//! Isolates `candle-core` automatic differentiation behind internal wrappers and
//! [`udpipe_resf_infra::UdpipeError`], keeping the default `udpipe-resf` inference crate
//! free of training dependencies unless the optional `train` feature is enabled. Most
//! callers should depend on `udpipe-resf` with `features = ["train"]`, which re-exports
//! this crate under `udpipe_resf::train`.
//!
//! # Feature Flags
//!
//! | Feature | Default | Effect | Dependency Impact |
//! | --- | --- | --- | --- |
//! | `default` | Yes | CPU training and offline conversion | `candle-core` (CPU) |
//! | `cuda` | No | Enables CUDA GPU execution via [`TrainDevice`] | Enables `candle-core/cuda` |
//! | `metal` | No | Enables Apple Metal execution via [`TrainDevice`] | Enables `candle-core/metal` |
//!
//! # Modules
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`bundle_pack`] | End-to-end [`BundlePackager`] and [`train_and_package_bundle`] orchestration |
//! | [`consistent_feats`] | Dual-path `consistent_feats` table generation (UD `valrules/feats.json` or corpus) |
//! | [`convert`] | Pure-Rust offline converters for TF BundleV2 checkpoints, `.npz`, gzipped tables, and static `mappings.pickle` |
//! | [`device`] | Explicit CPU/CUDA/Metal [`TrainDevice`] selection |
//! | [`metrics`] | Epoch reporting, early stopping, and [`TrainObserver`] hooks |
//! | [`multiword`] | Deterministic [`MultiwordSplitterTrainer`] |
//! | [`optim`] | Adam/LazyAdam optimizer configuration and gradient clipping |
//! | [`rng`] | Deterministic seeded PRNG ([`TrainRng`]) |
//! | [`schedule`] | Learning-rate decay schedules ([`LrSchedule`]) |
//! | [`tokenizer_gru`] | Bidirectional GRU neural tokenizer trainer ([`GruTokenizerTrainer`]) |
//! | [`udpipe2_trainer`] | Multi-task UDPipe 2 neural trainer ([`Udpipe2Trainer`]) |
//! | [`udpipe_pack`] | `.udpipe` v3 Section 1 tokenizer binary packager |

// DD:DQ-56 — Isolate candle-core behind udpipe-train and optional udpipe train/GPU features.
// DD:DQ-57 — Re-export common deterministic training infrastructure modules and types.
// DD:DQ-58 — Re-export GruTokenizerTrainer and its configuration/output types.
// DD:DQ-59 — Re-export MultiwordSplitterTrainer and .udpipe v3 Section 1 packager APIs.
// DD:DQ-60 — Enforce deny(unsafe_code) and missing_docs across udpipe-train.
// DD:DQ-62 — Keep candle-core UDPipe 2 graph module strictly crate-internal.
// DD:DQ-64 — Re-export Udpipe2Trainer, Udpipe2TrainerConfig, Udpipe2TrainOutput, and DevMetric.
// DD:DQ-65 — Re-export ConsistentFeatsMode and dual-path consistent_feats generators.
// DD:DQ-66 — Expose training-2 public APIs through udpipe::train without leaking candle_core.
// DD:DQ-68 — Expose pure safe Rust offline conversion module (convert) and public conversion APIs.
// DD:DQ-69 — Expose BundlePackager, FullTrainConfig, FullTrainOutput, and train_and_package_bundle.
// DD:DQ-71 — Complete udpipe::train facade with bundle_pack and convert without adding external crates.
// DD:DQ-90 — Document Layer 5 feature flags, module navigation, and facade relationship for docs.rs.
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod bundle_pack;
pub mod consistent_feats;
pub mod convert;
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

pub use bundle_pack::{
    BundlePackager, FullTrainConfig, FullTrainOutput, TokenizerTrainPlan, train_and_package_bundle,
};
pub use consistent_feats::{
    ConsistentFeatsMode, consistent_feats_from_sentences, consistent_feats_from_valrules_json,
};
pub use convert::{
    ConvertLimits, ConvertOptions, ConvertReport, DEFAULT_CONVERT_MAX_FILE_BYTES,
    DEFAULT_CONVERT_MAX_PICKLE_OPS, DEFAULT_CONVERT_MAX_PICKLE_STACK,
    DEFAULT_CONVERT_MAX_TENSOR_ELEMENTS, DEFAULT_CONVERT_MAX_TENSORS,
    DEFAULT_CONVERT_MAX_UNCOMPRESSED_BYTES, convert_udpipe2_dir_to_bundle,
    convert_udpipe2_dir_to_file, convert_udpipe2_npz_to_bundle, load_consistent_feats_gzip_npy,
    load_tf_v2_checkpoint, parse_mappings_pickle_bytes,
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
