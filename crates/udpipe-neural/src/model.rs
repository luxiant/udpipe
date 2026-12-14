//! Unified UDPipe 2 model backend ([`Udpipe2Model`]) and auto-detecting top-level
//! [`Model`] entry point.
//!
//! Bridges [`crate::Udpipe2Bundle`] / [`crate::Udpipe2Network`] and `.udpipe`
//! [`udpipe_resf_tokenizer::TokenizerModel`] into [`udpipe_resf_core::Tokenizer`],
//! [`udpipe_resf_core::Annotator`], and [`udpipe_resf_core::ModelBackend`] so callers can run
//! `.udpipe` tokenizer files and integrated UDPipe 2 native bundles through a single
//! `Model::load -> Pipeline::new -> pipeline.process` surface.

// DD:DQ-5 — Execute shared BiRNN encoder and contextual embeddings once per sentence batch.
// DD:DQ-6 — Preserve ufal.udpipe Model entry point, constants, and tag/parse/new_tokenizer ergonomics.
// DD:DQ-8 — Load .udpipe tokenizers directly and UDPipe 2 models via UDPipe Native Bundle v1.
// DD:DQ-14 — Mark Model, Udpipe2Model, and ModelLimits #[non_exhaustive] with explicit OOM limits.
// DD:DQ-22 — Implement Send + Sync Tokenizer, Annotator, and ModelBackend traits for Pipeline.
// DD:DQ-51 — Implement unified Udpipe2Model combining Udpipe2Network, TokenizerModel, WEmbeddingProvider, and MorphoDictionary.
// DD:DQ-52 — Implement magic-byte auto-detecting Model entry point and ModelLimits.
// DD:DQ-55 — Enforce STOP-0 empty tagger/parser options, eager MorphoDictionary validation, Model constants, and ModelLimits propagation.
// DD:F-1 — Reject unknown magic bytes, corrupt embedded tokenizers, unknown options, and unsupported tasks explicitly.

use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use udpipe_resf_core::{
    AnnotationTasks, Annotator, AnnotatorOptions, DatasetMappings, FactorKind, InputFormat,
    ModelBackend, Sentence, Tokenizer,
};
use udpipe_resf_infra::json::Udpipe2Manifest;
use udpipe_resf_infra::{BinaryLimits, LzmaLimits, NamedValues, UdpipeError, UdpipeResult};
use udpipe_resf_tokenizer::TokenizerModel;

use crate::bundle::{BUNDLE_MAGIC, BundleLimits, Udpipe2Bundle};
use crate::morpho::MorphoDictionary;
use crate::network::{PredictOptions, Udpipe2Network};
use crate::wembedding::{NoneProvider, WEmbeddingProvider};

/// 19-byte length-prefixed header prefix identifying a `.udpipe` container
/// (`0x12` = 18 followed by ASCII `"morphodita_parsito"`).
const UDPIPE_CONTAINER_MAGIC_PREFIX: &[u8] = b"\x12morphodita_parsito";

fn validate_empty_named_values(stage: &str, values: &NamedValues) -> UdpipeResult<()> {
    if values.is_empty() {
        return Ok(());
    }
    let keys: Vec<&str> = values.iter().map(|(k, _)| k).collect();
    Err(UdpipeError::InvalidOption(format!(
        "unsupported {stage} option(s): {} (only empty default options are permitted; configure PredictOptions for inference overrides)",
        keys.join(", ")
    )))
}

fn validate_annotator_options(options: &AnnotatorOptions) -> UdpipeResult<()> {
    validate_empty_named_values("tagger", options.tagger())?;
    validate_empty_named_values("parser", options.parser())?;
    Ok(())
}

/// Combined safety and OOM limits enforced by [`Model::load_with_limits`] and
/// [`Model::from_bytes_with_limits`].
///
/// Covers both `UDPipe Native Bundle` v1 decoding (`bundle`) and `.udpipe`
/// container / embedded tokenizer decoding (`binary`, `lzma`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelLimits {
    /// Allocation and size bounds for `UDPipe Native Bundle` v1 payloads.
    pub bundle: BundleLimits,
    /// Binary codec string and collection bounds for `.udpipe` containers.
    pub binary: BinaryLimits,
    /// Raw LZMA1 decompression and dictionary bounds for `.udpipe` containers.
    pub lzma: LzmaLimits,
}

impl Default for ModelLimits {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelLimits {
    /// Creates default [`ModelLimits`] combining default bundle, binary, and LZMA bounds.
    #[must_use]
    pub fn new() -> Self {
        Self {
            bundle: BundleLimits::default(),
            binary: BinaryLimits::default(),
            lzma: LzmaLimits::default(),
        }
    }

    /// Replaces the [`BundleLimits`] component.
    #[must_use]
    pub const fn with_bundle(mut self, bundle: BundleLimits) -> Self {
        self.bundle = bundle;
        self
    }

    /// Replaces the [`BinaryLimits`] component.
    #[must_use]
    pub const fn with_binary(mut self, binary: BinaryLimits) -> Self {
        self.binary = binary;
        self
    }

    /// Replaces the [`LzmaLimits`] component.
    #[must_use]
    pub const fn with_lzma(mut self, lzma: LzmaLimits) -> Self {
        self.lzma = lzma;
        self
    }
}

// DD:DQ-90 — Document Udpipe2Model thread safety, determinism, and 4-part contract on key entry methods.
/// Combines a UDPipe 2 neural network, optional tokenizer, embedding provider, and morpho dictionary.
///
/// Wraps a validated [`Udpipe2Network`], an optional `.udpipe` [`TokenizerModel`]
/// (decoded automatically from embedded bundle bytes or attached separately), a
/// [`WEmbeddingProvider`] (defaulting to [`NoneProvider`]), an optional Czech PDT-C
/// [`MorphoDictionary`], and [`PredictOptions`].
///
/// # Thread Safety
///
/// `Udpipe2Model` is `Send + Sync` and cheaply cloneable through shared immutable internals,
/// allowing concurrent inference across threads without locking.
///
/// # Determinism
///
/// Given a deterministic [`WEmbeddingProvider`], repeated calls with identical sentences
/// produce identical tags, lemmas, heads, and dependency relations.
///
/// # Examples
///
/// ```rust,no_run
/// use udpipe_resf_core::AnnotationTasks;
/// use udpipe_resf_neural::Udpipe2Model;
///
/// # fn main() -> udpipe_resf_infra::UdpipeResult<()> {
/// let model = Udpipe2Model::load("model.udpipe2")?;
/// let mut reader = model.new_tokenizer("")?;
/// let mut sentences = reader.read_sentences("Hello world.")?;
/// model.annotate(&mut sentences, AnnotationTasks::ALL)?;
/// # Ok(())
/// # }
/// ```
#[non_exhaustive]
#[derive(Clone)]
pub struct Udpipe2Model {
    network: Udpipe2Network,
    tokenizer: Option<TokenizerModel>,
    wembeddings: Arc<dyn WEmbeddingProvider>,
    morpho: Option<Arc<dyn MorphoDictionary>>,
    predict_options: PredictOptions,
}

impl fmt::Debug for Udpipe2Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Udpipe2Model")
            .field("model", &self.network.manifest().model)
            .field("active_tags", &self.network.active_tags())
            .field("supports_parsing", &self.network.supports_parsing())
            .field("has_tokenizer", &self.has_tokenizer())
            .field("has_morpho_dictionary", &self.morpho.is_some())
            .field("predict_options", &self.predict_options)
            .finish()
    }
}

impl Udpipe2Model {
    /// Loads a [`Udpipe2Model`] from a `UDPipe Native Bundle` v1 file using default [`BundleLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`UdpipeError::Io`] if `path` cannot be read, [`UdpipeError::BinaryCodec`] if
    /// the archive magic, checksum, or embedded `.udpipe` tokenizer bytes are invalid, or
    /// [`UdpipeError::Model`] / [`UdpipeError::Tensor`] if manifest or tensor shapes fail validation.
    pub fn load(path: impl AsRef<Path>) -> UdpipeResult<Self> {
        let bundle = Udpipe2Bundle::load(path)?;
        Self::from_bundle(bundle)
    }

    /// Loads a [`Udpipe2Model`] from a `UDPipe Native Bundle` v1 file on disk enforcing
    /// explicit [`BundleLimits`].
    ///
    /// Embedded `.udpipe` tokenizer bytes, if present, are decoded with default
    /// [`BinaryLimits`] and [`LzmaLimits`].
    pub fn load_with_limits(path: impl AsRef<Path>, limits: BundleLimits) -> UdpipeResult<Self> {
        let bundle = Udpipe2Bundle::load_with_limits(path, limits)?;
        Self::from_bundle(bundle)
    }

    /// Decodes a [`Udpipe2Model`] from an in-memory `UDPipe Native Bundle` v1 byte slice
    /// using default [`BundleLimits`].
    pub fn from_bytes(bytes: &[u8]) -> UdpipeResult<Self> {
        let bundle = Udpipe2Bundle::from_bytes(bytes)?;
        Self::from_bundle(bundle)
    }

    /// Decodes a [`Udpipe2Model`] from an in-memory `UDPipe Native Bundle` v1 byte slice
    /// enforcing explicit [`BundleLimits`].
    pub fn from_bytes_with_limits(bytes: &[u8], limits: BundleLimits) -> UdpipeResult<Self> {
        let bundle = Udpipe2Bundle::from_bytes_with_limits(bytes, limits)?;
        Self::from_bundle(bundle)
    }

    /// Builds a [`Udpipe2Model`] from a validated [`Udpipe2Bundle`].
    ///
    /// If the bundle embeds `.udpipe` tokenizer bytes, they are automatically decoded
    /// via [`TokenizerModel::from_bytes`]; corrupt embedded tokenizer bytes propagate
    /// [`UdpipeError::BinaryCodec`] without silent fallback.
    pub fn from_bundle(bundle: Udpipe2Bundle) -> UdpipeResult<Self> {
        Self::from_bundle_with_tokenizer_limits(
            bundle,
            BinaryLimits::default(),
            LzmaLimits::default(),
        )
    }

    fn from_bundle_with_tokenizer_limits(
        bundle: Udpipe2Bundle,
        binary_limits: BinaryLimits,
        lzma_limits: LzmaLimits,
    ) -> UdpipeResult<Self> {
        let tokenizer = match bundle.tokenizer_bytes() {
            Some(tok_bytes) => Some(TokenizerModel::from_bytes_with_limits(
                tok_bytes,
                binary_limits,
                lzma_limits,
            )?),
            None => None,
        };
        let network = bundle.into_network()?;
        Ok(Self {
            network,
            tokenizer,
            wembeddings: Arc::new(NoneProvider::new()),
            morpho: None,
            predict_options: PredictOptions::default(),
        })
    }

    /// Loads a `UDPipe Native Bundle` v1 from `bundle_path` and attaches an external
    /// `.udpipe` tokenizer loaded from `tokenizer_path`.
    pub fn load_with_tokenizer(
        bundle_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
    ) -> UdpipeResult<Self> {
        let model = Self::load(bundle_path)?;
        let tokenizer = TokenizerModel::load(tokenizer_path)?;
        Ok(model.with_tokenizer(tokenizer))
    }

    /// Attaches or replaces the `.udpipe` [`TokenizerModel`] used for tokenization.
    #[must_use]
    pub fn with_tokenizer(mut self, tokenizer: TokenizerModel) -> Self {
        self.tokenizer = Some(tokenizer);
        self
    }

    /// Replaces the contextual word embedding provider (default: [`NoneProvider`]).
    #[must_use]
    pub fn with_wembedding_provider(mut self, provider: Arc<dyn WEmbeddingProvider>) -> Self {
        self.wembeddings = provider;
        self
    }

    /// Attaches an optional Czech PDT-C [`MorphoDictionary`] for post-processing
    /// disambiguation of `XPOS` and `LEMMAS`.
    ///
    /// Eagerly validates that this model contains both `XPOS` and `LEMMAS` heads,
    /// returning [`UdpipeError::Model`] if either is absent.
    pub fn with_morpho_dictionary(mut self, dict: Arc<dyn MorphoDictionary>) -> UdpipeResult<Self> {
        let active = self.network.active_tags();
        if !active.contains(&FactorKind::Xpos) || !active.contains(&FactorKind::Lemmas) {
            return Err(UdpipeError::Model(
                "MorphoDictionary requires both XPOS and LEMMAS heads in the model".to_string(),
            ));
        }
        self.morpho = Some(dict);
        Ok(self)
    }

    /// Replaces the inference-time [`PredictOptions`].
    #[must_use]
    pub fn with_predict_options(mut self, options: PredictOptions) -> Self {
        self.predict_options = options;
        self
    }

    /// Borrows the underlying validated [`Udpipe2Network`].
    #[must_use]
    pub fn network(&self) -> &Udpipe2Network {
        &self.network
    }

    /// Borrows the UDPipe 2 manifest (`options.json` schema).
    #[must_use]
    pub fn manifest(&self) -> &Udpipe2Manifest {
        self.network.manifest()
    }

    /// Borrows the dataset vocabulary and factor mappings.
    #[must_use]
    pub fn mappings(&self) -> &DatasetMappings {
        self.network.mappings()
    }

    /// Borrows the attached [`TokenizerModel`], if present.
    #[must_use]
    pub fn tokenizer_model(&self) -> Option<&TokenizerModel> {
        self.tokenizer.as_ref()
    }

    /// Returns `true` when an attached [`TokenizerModel`] is present and contains a
    /// tokenizer section.
    #[must_use]
    pub fn has_tokenizer(&self) -> bool {
        matches!(&self.tokenizer, Some(tok) if tok.has_tokenizer())
    }

    /// Borrows the active inference-time [`PredictOptions`].
    #[must_use]
    pub fn predict_options(&self) -> &PredictOptions {
        &self.predict_options
    }

    /// Instantiates a streaming [`InputFormat`] tokenizer configured with `options`.
    ///
    /// Returns [`UdpipeError::Model`] if no tokenizer is attached (or if the attached
    /// `.udpipe` container lacks a tokenizer section), and [`UdpipeError::InvalidOption`]
    /// if `options` contains unsupported tokenizer keys.
    pub fn new_tokenizer(&self, options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
        let Some(tokenizer) = &self.tokenizer else {
            return Err(UdpipeError::Model(
                "Udpipe2Model does not contain an attached tokenizer".to_string(),
            ));
        };
        tokenizer.new_tokenizer(options)
    }

    /// Annotates `sentences` in place for all enabled flags in `tasks` using default
    /// empty [`AnnotatorOptions`].
    pub fn annotate(&self, sentences: &mut [Sentence], tasks: AnnotationTasks) -> UdpipeResult<()> {
        Self::annotate_batch(self, sentences, tasks, &AnnotatorOptions::default())
    }

    /// Tags and lemmatizes a single `sentence` in place (`AnnotationTasks::TAG_AND_LEMMA`).
    ///
    /// Only empty `options` (`""` / [`Model::DEFAULT`]) are accepted; any non-empty key
    /// returns [`UdpipeError::InvalidOption`].
    pub fn tag(&self, sentence: &mut Sentence, options: &str) -> UdpipeResult<()> {
        let tagger_opts = NamedValues::parse(options)?;
        let annotator_opts = AnnotatorOptions::new(tagger_opts, NamedValues::new());
        Self::annotate_batch(
            self,
            std::slice::from_mut(sentence),
            AnnotationTasks::TAG_AND_LEMMA,
            &annotator_opts,
        )
    }

    /// Parses a single `sentence` in place (`AnnotationTasks::PARSE`).
    ///
    /// Only empty `options` (`""` / [`Model::DEFAULT`]) are accepted; any non-empty key
    /// (including legacy Parsito `beam_search`) returns [`UdpipeError::InvalidOption`].
    pub fn parse(&self, sentence: &mut Sentence, options: &str) -> UdpipeResult<()> {
        let parser_opts = NamedValues::parse(options)?;
        let annotator_opts = AnnotatorOptions::new(NamedValues::new(), parser_opts);
        Self::annotate_batch(
            self,
            std::slice::from_mut(sentence),
            AnnotationTasks::PARSE,
            &annotator_opts,
        )
    }

    /// Annotates `sentences` in place for all enabled flags in `tasks` using explicit
    /// [`AnnotatorOptions`].
    ///
    /// Runs the shared BiRNN encoder and [`WEmbeddingProvider`] once for the entire
    /// sentence batch and decodes only the requested output heads.
    ///
    /// # Errors
    ///
    /// * Returns [`UdpipeError::InvalidOption`] if any non-empty `tagger` or `parser` option
    ///   is provided.
    /// * Returns [`UdpipeError::Model`] if the model lacks heads required by `tasks`.
    /// * Propagates [`UdpipeError::Tensor`] or [`UdpipeError::Io`] from neural inference or
    ///   contextual embedding retrieval.
    pub fn annotate_batch(
        &self,
        sentences: &mut [Sentence],
        tasks: AnnotationTasks,
        options: &AnnotatorOptions,
    ) -> UdpipeResult<()> {
        validate_annotator_options(options)?;
        if tasks.is_empty() {
            return Ok(());
        }
        if !self.network.supports_tasks(tasks) {
            return Err(UdpipeError::Model(
                "Udpipe2Model does not support all requested annotation tasks".to_string(),
            ));
        }
        if sentences.is_empty() {
            return Ok(());
        }
        let prediction = self.network.predict_sentences_with_options(
            sentences,
            tasks,
            self.wembeddings.as_ref(),
            self.morpho.as_deref(),
            &self.predict_options,
        )?;
        prediction.apply_to_sentences(sentences, tasks)
    }
}

impl Tokenizer for Udpipe2Model {
    fn new_tokenizer(&self, options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
        Self::new_tokenizer(self, options)
    }
}

impl Annotator for Udpipe2Model {
    fn annotate_batch(
        &self,
        sentences: &mut [Sentence],
        tasks: AnnotationTasks,
        options: &AnnotatorOptions,
    ) -> UdpipeResult<()> {
        Self::annotate_batch(self, sentences, tasks, options)
    }
}

impl ModelBackend for Udpipe2Model {
    fn new_tokenizer(&self, options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
        Self::new_tokenizer(self, options)
    }

    fn annotate_batch(
        &self,
        sentences: &mut [Sentence],
        tasks: AnnotationTasks,
        options: &AnnotatorOptions,
    ) -> UdpipeResult<()> {
        Self::annotate_batch(self, sentences, tasks, options)
    }

    fn supports_tokenizer(&self) -> bool {
        self.has_tokenizer()
    }

    fn supports_tasks(&self, tasks: AnnotationTasks) -> bool {
        self.network.supports_tasks(tasks)
    }
}

#[derive(Clone)]
enum ModelInner {
    Udpipe2(Box<Udpipe2Model>),
    TokenizerOnly(TokenizerModel),
}

// DD:DQ-90 — Document unified Model entry point, magic-byte auto-detection, thread safety, and example.
/// Loads and executes either a `UDPipe Native Bundle` v1 model or a legacy `.udpipe` tokenizer.
///
/// Corresponds to `ufal.udpipe.Model`. Automatically inspects header magic bytes
/// (`b"UDPIPE2\0"` versus `b"\x12morphodita_parsito"`) and implements
/// [`udpipe_resf_core::Tokenizer`], [`udpipe_resf_core::Annotator`], and
/// [`udpipe_resf_core::ModelBackend`] for direct [`udpipe_resf_core::Pipeline`] execution.
///
/// # Thread Safety
///
/// `Model` is `Send + Sync` and immutable once loaded, so a single instance can be shared
/// across worker threads via `Arc<Model>`.
///
/// # Determinism
///
/// All tokenization, tagging, lemmatization, and Chu-Liu-Edmonds MST decoding paths are
/// deterministic for fixed inputs and deterministic embedding providers.
///
/// # Differences from Upstream
///
/// Legacy UDPipe 1 `.udpipe` files support Section 1 tokenization and multiword splitting
/// only; tagging, lemmatization, and dependency parsing require a `UDPipe Native Bundle` v1
/// model (converted from UDPipe 2 or trained with `udpipe-resf-train`).
///
/// # Examples
///
/// ```rust,no_run
/// use udpipe_resf_core::Pipeline;
/// use udpipe_resf_neural::Model;
///
/// # fn main() -> udpipe_resf_infra::UdpipeResult<()> {
/// let model = Model::load("model.udpipe2")?;
/// let pipeline = Pipeline::new(&model, "tokenizer", Pipeline::DEFAULT, Pipeline::DEFAULT, "conllu")?;
/// let conllu = pipeline.process("Hello world.")?;
/// assert!(!conllu.is_empty());
/// # Ok(())
/// # }
/// ```
#[non_exhaustive]
#[derive(Clone)]
pub struct Model {
    inner: ModelInner,
}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.inner {
            ModelInner::Udpipe2(m) => f.debug_tuple("Model::Udpipe2").field(m).finish(),
            ModelInner::TokenizerOnly(t) => f.debug_tuple("Model::TokenizerOnly").field(t).finish(),
        }
    }
}

impl Model {
    /// Default option string (`""`), matching `ufal.udpipe.Model.DEFAULT`.
    pub const DEFAULT: &'static str = "";
    /// Normalized spaces tokenizer option (`"normalized_spaces"`), matching
    /// `ufal.udpipe.Model.TOKENIZER_NORMALIZED_SPACES`.
    pub const TOKENIZER_NORMALIZED_SPACES: &'static str = "normalized_spaces";
    /// Presegmented tokenizer option (`"presegmented"`), matching
    /// `ufal.udpipe.Model.TOKENIZER_PRESEGMENTED`.
    pub const TOKENIZER_PRESEGMENTED: &'static str = "presegmented";
    /// Token character ranges option (`"ranges"`), matching
    /// `ufal.udpipe.Model.TOKENIZER_RANGES`.
    pub const TOKENIZER_RANGES: &'static str = "ranges";

    /// Loads a model from `path`, detecting `UDPipe Native Bundle` v1 or `.udpipe` format
    /// from its header magic bytes using default [`ModelLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`UdpipeError::Io`] if `path` cannot be read, [`UdpipeError::BinaryCodec`] if
    /// the magic header, checksum, or LZMA1/binary payload is invalid or exceeds limits, or
    /// [`UdpipeError::Model`] / [`UdpipeError::Tensor`] if model metadata or weights are invalid.
    pub fn load(path: impl AsRef<Path>) -> UdpipeResult<Self> {
        Self::load_with_limits(path, ModelLimits::default())
    }

    /// Loads a model from `path` enforcing explicit [`ModelLimits`].
    ///
    /// For `UDPipe Native Bundle` v1 inputs, `limits.bundle` guards the bundle payload
    /// and `limits.binary` / `limits.lzma` are propagated when decoding embedded `.udpipe`
    /// tokenizer bytes.
    ///
    /// # Errors
    ///
    /// Returns [`UdpipeError::Io`], [`UdpipeError::BinaryCodec`], [`UdpipeError::Model`], or
    /// [`UdpipeError::Tensor`] when reading or validating the file fails.
    pub fn load_with_limits(path: impl AsRef<Path>, limits: ModelLimits) -> UdpipeResult<Self> {
        let path_ref = path.as_ref();
        let bytes = fs::read(path_ref)
            .map_err(|err| UdpipeError::io_with_path(path_ref.display().to_string(), &err))?;
        Self::from_bytes_with_limits(&bytes, limits)
    }

    /// Decodes a model from an in-memory byte slice using default [`ModelLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`UdpipeError::BinaryCodec`], [`UdpipeError::Model`], or [`UdpipeError::Tensor`]
    /// if the bytes do not match a valid model archive.
    pub fn from_bytes(bytes: &[u8]) -> UdpipeResult<Self> {
        Self::from_bytes_with_limits(bytes, ModelLimits::default())
    }

    /// Decodes a model from an in-memory byte slice enforcing explicit [`ModelLimits`].
    ///
    /// Dispatches on magic bytes:
    /// - `b"UDPIPE2\0"` -> [`Udpipe2Model`] (`UDPipe Native Bundle` v1)
    /// - `b"\x12morphodita_parsito"` -> [`TokenizerModel`] (`.udpipe` Section 1)
    ///
    /// # Errors
    ///
    /// Returns [`UdpipeError::BinaryCodec`] for empty inputs, unrecognized magic prefixes,
    /// corrupt checksums, or limit violations, and [`UdpipeError::Model`] /
    /// [`UdpipeError::Tensor`] for invalid model payloads.
    pub fn from_bytes_with_limits(bytes: &[u8], limits: ModelLimits) -> UdpipeResult<Self> {
        if bytes.starts_with(&BUNDLE_MAGIC) {
            let bundle = Udpipe2Bundle::from_bytes_with_limits(bytes, limits.bundle)?;
            let model = Udpipe2Model::from_bundle_with_tokenizer_limits(
                bundle,
                limits.binary,
                limits.lzma,
            )?;
            Ok(Self::from_udpipe2(model))
        } else if bytes.starts_with(UDPIPE_CONTAINER_MAGIC_PREFIX) {
            let tokenizer =
                TokenizerModel::from_bytes_with_limits(bytes, limits.binary, limits.lzma)?;
            Ok(Self::from_tokenizer(tokenizer))
        } else if bytes.is_empty() {
            Err(UdpipeError::BinaryCodec(
                "cannot auto-detect model format from empty input".to_string(),
            ))
        } else {
            let preview_len = bytes.len().min(8);
            Err(UdpipeError::BinaryCodec(format!(
                "unrecognized model magic prefix {:02X?}: expected UDPipe Native Bundle v1 (\"UDPIPE2\\0\") or .udpipe container (\"\\x12morphodita_parsito\")",
                &bytes[..preview_len]
            )))
        }
    }

    /// Loads a `UDPipe Native Bundle` v1 from `bundle_path` combined with an external
    /// `.udpipe` tokenizer from `tokenizer_path`.
    pub fn load_udpipe2_with_tokenizer(
        bundle_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
    ) -> UdpipeResult<Self> {
        Ok(Self::from_udpipe2(Udpipe2Model::load_with_tokenizer(
            bundle_path,
            tokenizer_path,
        )?))
    }

    /// Wraps a [`Udpipe2Model`] into a unified [`Model`].
    #[must_use]
    pub fn from_udpipe2(model: Udpipe2Model) -> Self {
        Self {
            inner: ModelInner::Udpipe2(Box::new(model)),
        }
    }

    /// Wraps a `.udpipe` [`TokenizerModel`] into a unified [`Model`].
    #[must_use]
    pub fn from_tokenizer(model: TokenizerModel) -> Self {
        Self {
            inner: ModelInner::TokenizerOnly(model),
        }
    }

    /// Returns `true` if this model is backed by a [`Udpipe2Model`].
    #[must_use]
    pub const fn is_udpipe2(&self) -> bool {
        matches!(self.inner, ModelInner::Udpipe2(_))
    }

    /// Borrows the inner [`Udpipe2Model`] when backed by a UDPipe 2 bundle.
    #[must_use]
    pub fn as_udpipe2(&self) -> Option<&Udpipe2Model> {
        match &self.inner {
            ModelInner::Udpipe2(model) => Some(model),
            ModelInner::TokenizerOnly(_) => None,
        }
    }

    /// Mutably borrows the inner [`Udpipe2Model`] when backed by a UDPipe 2 bundle.
    #[must_use]
    pub fn as_udpipe2_mut(&mut self) -> Option<&mut Udpipe2Model> {
        match &mut self.inner {
            ModelInner::Udpipe2(model) => Some(model),
            ModelInner::TokenizerOnly(_) => None,
        }
    }

    /// Borrows the [`TokenizerModel`] backing this model (either the standalone `.udpipe`
    /// model or the tokenizer attached to a [`Udpipe2Model`]).
    #[must_use]
    pub fn as_tokenizer_model(&self) -> Option<&TokenizerModel> {
        match &self.inner {
            ModelInner::Udpipe2(model) => model.tokenizer_model(),
            ModelInner::TokenizerOnly(tokenizer) => Some(tokenizer),
        }
    }

    /// Returns `true` if this model can instantiate a tokenizer.
    #[must_use]
    pub fn has_tokenizer(&self) -> bool {
        match &self.inner {
            ModelInner::Udpipe2(model) => model.has_tokenizer(),
            ModelInner::TokenizerOnly(tokenizer) => tokenizer.has_tokenizer(),
        }
    }

    /// Instantiates a streaming [`InputFormat`] tokenizer configured with `options`.
    pub fn new_tokenizer(&self, options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
        match &self.inner {
            ModelInner::Udpipe2(model) => model.new_tokenizer(options),
            ModelInner::TokenizerOnly(tokenizer) => tokenizer.new_tokenizer(options),
        }
    }

    /// Tags and lemmatizes a single `sentence` in place (`AnnotationTasks::TAG_AND_LEMMA`).
    ///
    /// Returns [`UdpipeError::Model`] when called on a tokenizer-only `.udpipe` model.
    pub fn tag(&self, sentence: &mut Sentence, options: &str) -> UdpipeResult<()> {
        match &self.inner {
            ModelInner::Udpipe2(model) => model.tag(sentence, options),
            ModelInner::TokenizerOnly(_) => Err(UdpipeError::Model(
                "tokenizer-only .udpipe Model does not support tagging or lemmatization"
                    .to_string(),
            )),
        }
    }

    /// Parses a single `sentence` in place (`AnnotationTasks::PARSE`).
    ///
    /// Returns [`UdpipeError::Model`] when called on a tokenizer-only `.udpipe` model.
    pub fn parse(&self, sentence: &mut Sentence, options: &str) -> UdpipeResult<()> {
        match &self.inner {
            ModelInner::Udpipe2(model) => model.parse(sentence, options),
            ModelInner::TokenizerOnly(_) => Err(UdpipeError::Model(
                "tokenizer-only .udpipe Model does not support dependency parsing".to_string(),
            )),
        }
    }

    /// Annotates `sentences` in place for all enabled flags in `tasks`.
    ///
    /// Returns [`UdpipeError::Model`] when `!tasks.is_empty()` on a tokenizer-only model.
    pub fn annotate(&self, sentences: &mut [Sentence], tasks: AnnotationTasks) -> UdpipeResult<()> {
        Self::annotate_batch(self, sentences, tasks, &AnnotatorOptions::default())
    }

    /// Annotates `sentences` in place for all enabled flags in `tasks` with explicit
    /// [`AnnotatorOptions`].
    ///
    /// Returns [`UdpipeError::Model`] when `!tasks.is_empty()` on a tokenizer-only model,
    /// and validates that `tagger` and `parser` options are empty otherwise.
    pub fn annotate_batch(
        &self,
        sentences: &mut [Sentence],
        tasks: AnnotationTasks,
        options: &AnnotatorOptions,
    ) -> UdpipeResult<()> {
        match &self.inner {
            ModelInner::Udpipe2(model) => model.annotate_batch(sentences, tasks, options),
            ModelInner::TokenizerOnly(_) => {
                if !tasks.is_empty() {
                    return Err(UdpipeError::Model(
                        "tokenizer-only .udpipe Model does not support tagging, lemmatization, or dependency parsing"
                            .to_string(),
                    ));
                }
                validate_annotator_options(options)?;
                Ok(())
            }
        }
    }
}

impl Tokenizer for Model {
    fn new_tokenizer(&self, options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
        Self::new_tokenizer(self, options)
    }
}

impl Annotator for Model {
    fn annotate_batch(
        &self,
        sentences: &mut [Sentence],
        tasks: AnnotationTasks,
        options: &AnnotatorOptions,
    ) -> UdpipeResult<()> {
        Self::annotate_batch(self, sentences, tasks, options)
    }
}

impl ModelBackend for Model {
    fn new_tokenizer(&self, options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
        Self::new_tokenizer(self, options)
    }

    fn annotate_batch(
        &self,
        sentences: &mut [Sentence],
        tasks: AnnotationTasks,
        options: &AnnotatorOptions,
    ) -> UdpipeResult<()> {
        Self::annotate_batch(self, sentences, tasks, options)
    }

    fn supports_tokenizer(&self) -> bool {
        self.has_tokenizer()
    }

    fn supports_tasks(&self, tasks: AnnotationTasks) -> bool {
        match &self.inner {
            ModelInner::Udpipe2(model) => model.supports_tasks(tasks),
            ModelInner::TokenizerOnly(tokenizer) => tokenizer.supports_tasks(tasks),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use udpipe_resf_core::{DatasetMappings, Pipeline, generate_lemma_rule};
    use udpipe_resf_infra::container::{
        MultiwordSplitterSection, TokenizerSection, UdpipeContainer,
    };
    use udpipe_resf_tokenizer::{GruTokenizer, GruTokenizerParams, MultiwordSplitter};

    use super::*;
    use crate::morpho::{InMemoryMorphoDictionary, MorphoAnalysis};
    use crate::network::{
        ConsistentFeatsTable, DenseWeights, ParserWeights, RnnLayerWeights, TagHeadWeights,
        Udpipe2Weights,
    };
    use crate::ops::{BiaffineArcWeights, BiaffineLabelWeights};
    use crate::rnn::{GruWeights, LstmWeights};
    use crate::tensor::Tensor;
    use crate::wembedding::WEmbeddingBatch;

    fn assert_send_sync<T: Send + Sync>() {}

    struct CountingWEmbeddingProvider {
        dim: usize,
        calls: AtomicUsize,
    }

    impl CountingWEmbeddingProvider {
        fn new(dim: usize) -> Self {
            Self {
                dim,
                calls: AtomicUsize::new(0),
            }
        }

        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl WEmbeddingProvider for CountingWEmbeddingProvider {
        fn embedding_dim(&self) -> Option<usize> {
            Some(self.dim)
        }

        fn compute_embeddings(&self, sentences: &[Vec<String>]) -> UdpipeResult<WEmbeddingBatch> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let mut tensors = Vec::with_capacity(sentences.len());
            for sent in sentences {
                let rows = sent.len();
                let mut data = Vec::with_capacity(rows * self.dim);
                for r in 0..rows {
                    for c in 0..self.dim {
                        data.push(((r + c + 1) as f32) * 0.05);
                    }
                }
                tensors.push(Tensor::from_vec(vec![rows, self.dim], data)?);
            }
            WEmbeddingBatch::new(self.dim, tensors)
        }
    }

    fn build_synthetic_udpipe_tokenizer_bytes() -> Vec<u8> {
        let mut params = GruTokenizerParams::new(2, 2, 50, false, 16).unwrap();
        for j in 0..16 {
            params.gru_fwd.x_z.bias[j] = -10.0;
            params.gru_fwd.x.weights[j * 16 + j] = 2.0;
        }
        params.projection_fwd.bias = vec![1.0, 0.0, 0.0];
        params.projection_fwd.weights[16] = 5.0; // EOT from dim 0
        params.projection_fwd.weights[32 + 1] = 5.0; // EOS from dim 1
        let mut e_eos = vec![0.0_f32; 16];
        e_eos[1] = 1.0;
        params.embeddings.insert('.', e_eos);
        let gru = GruTokenizer::from_params(params).unwrap();
        let tok_section = TokenizerSection::Gru {
            version: 2,
            payload: gru.to_payload_bytes().unwrap(),
        };

        let mut full = BTreeMap::new();
        full.insert("del".to_string(), vec!["de".to_string(), "el".to_string()]);
        let splitter = MultiwordSplitter::new(2, full, BTreeMap::new()).unwrap();
        let mwt_section =
            MultiwordSplitterSection::new(2, splitter.to_payload_bytes().unwrap()).unwrap();

        let container =
            UdpipeContainer::new_tokenizer_only(3, Some(tok_section), Some(mwt_section)).unwrap();
        container.to_tokenizer_only_bytes().unwrap()
    }

    fn build_synthetic_bundle(
        with_parse: bool,
        with_xpos: bool,
        embeddings_size: usize,
        tokenizer_bytes: Option<Vec<u8>>,
    ) -> Udpipe2Bundle {
        let mut manifest = Udpipe2Manifest::new("synthetic-model");
        manifest.we_dim = 4;
        manifest.cle_dim = 2; // 2 * 2 == 4 -> WE + CLE sum
        manifest.variant_dim = 0;
        manifest.rnn_cell = "LSTM".to_string();
        manifest.rnn_cell_dim = 4;
        manifest.rnn_layers = 1;
        manifest.rnn_layers_tagger = 0;
        manifest.rnn_layers_parser = if with_parse { 1 } else { 0 };
        manifest.tags = if with_xpos {
            "UPOS,XPOS,FEATS,LEMMAS".to_string()
        } else {
            "UPOS,FEATS,LEMMAS".to_string()
        };
        manifest.tag_layers = 1;
        manifest.parse = with_parse;
        manifest.parser_layers = 1;
        manifest.parser_deprel_dim = 3;
        manifest.single_root = true;

        let mut mappings = DatasetMappings::new(true);
        mappings.embeddings_size = embeddings_size;
        mappings.variants.get_or_insert("");
        for ch in ["d", "e", "l", "s", "o", "."] {
            mappings.char_vocab.get_or_insert(ch);
        }
        for w in ["de", "el", "sol", "."] {
            mappings
                .factors
                .get_mut(&FactorKind::Forms)
                .unwrap()
                .vocab
                .get_or_insert(w);
        }
        for t in ["ADP", "DET", "NOUN", "PUNCT"] {
            mappings
                .factors
                .get_mut(&FactorKind::Upos)
                .unwrap()
                .vocab
                .get_or_insert(t);
        }
        for t in ["SP", "DA", "NC", "FP"] {
            mappings
                .factors
                .get_mut(&FactorKind::Xpos)
                .unwrap()
                .vocab
                .get_or_insert(t);
        }
        for f in ["_", "Number=Sing"] {
            mappings
                .factors
                .get_mut(&FactorKind::Feats)
                .unwrap()
                .vocab
                .get_or_insert(f);
        }
        for (form, lemma) in [("de", "de"), ("el", "el"), ("sol", "sol"), (".", ".")] {
            let rule = generate_lemma_rule(form, lemma, true);
            mappings
                .factors
                .get_mut(&FactorKind::Lemmas)
                .unwrap()
                .vocab
                .get_or_insert(&rule);
        }
        for d in ["root", "case", "det", "punct"] {
            mappings
                .factors
                .get_mut(&FactorKind::Deprel)
                .unwrap()
                .vocab
                .get_or_insert(d);
        }

        let num_words = mappings.factor_vocab(FactorKind::Forms).unwrap().len();
        let num_chars = mappings.char_vocab.len();
        let num_upos = mappings.factor_vocab(FactorKind::Upos).unwrap().len();
        let num_xpos = mappings.factor_vocab(FactorKind::Xpos).unwrap().len();
        let num_feats = mappings.factor_vocab(FactorKind::Feats).unwrap().len();
        let num_lemmas = mappings.factor_vocab(FactorKind::Lemmas).unwrap().len();
        let num_deprels = mappings.factor_vocab(FactorKind::Deprel).unwrap().len();

        let input_dim = 4 + embeddings_size;
        let mut upos_bias = vec![0.0f32; num_upos];
        upos_bias[5] = 4.0; // NOUN
        let mut xpos_bias = vec![0.0f32; num_xpos];
        xpos_bias[5] = 4.0; // NC
        let mut feats_bias = vec![0.0f32; num_feats];
        feats_bias[4] = 4.0; // Number=Sing
        let mut lemma_bias = vec![0.0f32; num_lemmas];
        lemma_bias[3] = 4.0; // identity rule

        let mut weights = Udpipe2Weights::new()
            .with_word_embeddings(Tensor::full(vec![num_words, 4], 0.1).unwrap())
            .with_cle(
                Tensor::full(vec![num_chars, 2], 0.1).unwrap(),
                GruWeights::zeros(2, 2).unwrap(),
                GruWeights::zeros(2, 2).unwrap(),
            )
            .with_shared_rnn(vec![
                RnnLayerWeights::lstm(
                    LstmWeights::zeros(input_dim, 4).unwrap(),
                    LstmWeights::zeros(input_dim, 4).unwrap(),
                )
                .unwrap(),
            ])
            .with_tag_head(
                FactorKind::Upos,
                TagHeadWeights::new(
                    vec![DenseWeights::zeros(4, 4).unwrap()],
                    DenseWeights::new(
                        Tensor::zeros(vec![4, num_upos]).unwrap(),
                        Tensor::from_vec(vec![num_upos], upos_bias).unwrap(),
                    )
                    .unwrap(),
                ),
            )
            .with_tag_head(
                FactorKind::Feats,
                TagHeadWeights::new(
                    vec![DenseWeights::zeros(4, 4).unwrap()],
                    DenseWeights::new(
                        Tensor::zeros(vec![4, num_feats]).unwrap(),
                        Tensor::from_vec(vec![num_feats], feats_bias).unwrap(),
                    )
                    .unwrap(),
                ),
            )
            .with_tag_head(
                FactorKind::Lemmas,
                TagHeadWeights::new(
                    vec![DenseWeights::zeros(4, 4).unwrap()],
                    DenseWeights::new(
                        Tensor::zeros(vec![8, num_lemmas]).unwrap(),
                        Tensor::from_vec(vec![num_lemmas], lemma_bias).unwrap(),
                    )
                    .unwrap(),
                ),
            )
            .with_consistent_feats(
                ConsistentFeatsTable::new(num_upos, num_feats, vec![true; num_upos * num_feats])
                    .unwrap(),
            );

        if with_xpos {
            weights = weights.with_tag_head(
                FactorKind::Xpos,
                TagHeadWeights::new(
                    vec![DenseWeights::zeros(4, 4).unwrap()],
                    DenseWeights::new(
                        Tensor::zeros(vec![4, num_xpos]).unwrap(),
                        Tensor::from_vec(vec![num_xpos], xpos_bias).unwrap(),
                    )
                    .unwrap(),
                ),
            );
        }

        if with_parse {
            let mut deprel_biaffine_w = vec![0.0f32; 3 * num_deprels * 3];
            deprel_biaffine_w[3 * 3] = 4.0; // "root"
            let parser = ParserWeights::new(
                None,
                vec![
                    RnnLayerWeights::lstm(
                        LstmWeights::zeros(4, 4).unwrap(),
                        LstmWeights::zeros(4, 4).unwrap(),
                    )
                    .unwrap(),
                ],
                vec![DenseWeights::zeros(4, 4).unwrap()],
                vec![DenseWeights::zeros(4, 4).unwrap()],
                BiaffineArcWeights::zeros(4).unwrap(),
                vec![DenseWeights::zeros(4, 3).unwrap()],
                vec![DenseWeights::zeros(4, 3).unwrap()],
                BiaffineLabelWeights::new(
                    num_deprels,
                    Tensor::from_vec(vec![3], vec![1.0, 0.0, 0.0]).unwrap(),
                    Tensor::from_vec(vec![3], vec![1.0, 0.0, 0.0]).unwrap(),
                    Tensor::from_vec(vec![3, num_deprels * 3], deprel_biaffine_w).unwrap(),
                )
                .unwrap(),
            );
            weights = weights.with_parser(parser);
        }

        Udpipe2Bundle::new(manifest, mappings, weights, tokenizer_bytes).unwrap()
    }

    #[test]
    fn model_types_are_send_and_sync_and_expose_constants() {
        assert_send_sync::<Udpipe2Model>();
        assert_send_sync::<Model>();
        assert_send_sync::<ModelLimits>();
        assert_eq!(Model::DEFAULT, "");
        assert_eq!(Model::TOKENIZER_NORMALIZED_SPACES, "normalized_spaces");
        assert_eq!(Model::TOKENIZER_PRESEGMENTED, "presegmented");
        assert_eq!(Model::TOKENIZER_RANGES, "ranges");
    }

    #[test]
    fn auto_detects_bundle_and_udpipe_containers_and_enforces_limits_and_magic_errors() {
        let tok_bytes = build_synthetic_udpipe_tokenizer_bytes();
        let bundle = build_synthetic_bundle(true, true, 0, Some(tok_bytes.clone()));
        let bundle_bytes = bundle.to_bytes().unwrap();

        // 1. Auto-detect UDPipe Native Bundle v1
        let m_bundle = Model::from_bytes(&bundle_bytes).unwrap();
        assert!(m_bundle.is_udpipe2());
        assert!(m_bundle.has_tokenizer());
        assert!(m_bundle.as_udpipe2().is_some());
        assert!(m_bundle.as_tokenizer_model().is_some());
        assert!(m_bundle.supports_tokenizer());
        assert!(m_bundle.supports_tasks(AnnotationTasks::ALL));

        // 2. Auto-detect .udpipe TokenizerModel
        let m_tok = Model::from_bytes(&tok_bytes).unwrap();
        assert!(!m_tok.is_udpipe2());
        assert!(m_tok.has_tokenizer());
        assert!(m_tok.as_udpipe2().is_none());
        assert!(m_tok.as_tokenizer_model().is_some());
        assert!(m_tok.supports_tokenizer());
        assert!(m_tok.supports_tasks(AnnotationTasks::NONE));
        assert!(!m_tok.supports_tasks(AnnotationTasks::TAG_AND_LEMMA));
        assert!(!m_tok.supports_tasks(AnnotationTasks::PARSE));

        // 3. Reject empty and unknown magic prefixes
        assert!(matches!(
            Model::from_bytes(&[]),
            Err(UdpipeError::BinaryCodec(_))
        ));
        assert!(matches!(
            Model::from_bytes(b"NOT_A_UDPIPE_FILE"),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // 4. Reject corrupt embedded tokenizer bytes inside a valid bundle
        let corrupt_tok_bundle =
            build_synthetic_bundle(true, true, 0, Some(b"corrupt-tok".to_vec()));
        let corrupt_bytes = corrupt_tok_bundle.to_bytes().unwrap();
        assert!(matches!(
            Model::from_bytes(&corrupt_bytes),
            Err(UdpipeError::BinaryCodec(_))
        ));
        assert!(matches!(
            Udpipe2Model::from_bundle(corrupt_tok_bundle),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // 5. ModelLimits propagates lzma/binary limits to embedded .udpipe tokenizer decoding
        let tight_lzma =
            ModelLimits::new().with_lzma(LzmaLimits::default().with_max_uncompressed_bytes(8));
        assert!(matches!(
            Model::from_bytes_with_limits(&bundle_bytes, tight_lzma),
            Err(UdpipeError::BinaryCodec(_))
        ));
        let tight_bundle =
            ModelLimits::new().with_bundle(BundleLimits::new().with_max_payload_bytes(16));
        assert!(matches!(
            Model::from_bytes_with_limits(&bundle_bytes, tight_bundle),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // 6. Disk load round-trip and missing file IO error with path
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir();
        let b_path = dir.join(format!(
            "udpipe_model_test_{}_{}.udpipe2",
            std::process::id(),
            nanos
        ));
        let t_path = dir.join(format!(
            "udpipe_model_test_{}_{}.udpipe",
            std::process::id(),
            nanos
        ));
        fs::write(&b_path, &bundle_bytes).unwrap();
        fs::write(&t_path, &tok_bytes).unwrap();

        let loaded_bundle = Model::load(&b_path).unwrap();
        assert!(loaded_bundle.is_udpipe2());
        let loaded_tok = Model::load(&t_path).unwrap();
        assert!(!loaded_tok.is_udpipe2());
        let loaded_combined = Model::load_udpipe2_with_tokenizer(&b_path, &t_path).unwrap();
        assert!(loaded_combined.is_udpipe2());
        assert!(loaded_combined.has_tokenizer());

        fs::remove_file(&b_path).unwrap();
        fs::remove_file(&t_path).unwrap();

        assert!(matches!(
            Model::load(&b_path),
            Err(UdpipeError::Io { path: Some(_), .. })
        ));
    }

    #[test]
    fn pipeline_runs_single_batch_and_enforces_options_and_capability_boundaries() {
        let tok_bytes = build_synthetic_udpipe_tokenizer_bytes();
        let bundle = build_synthetic_bundle(true, true, 2, Some(tok_bytes.clone()));
        let provider = Arc::new(CountingWEmbeddingProvider::new(2));

        let mut dict = InMemoryMorphoDictionary::new();
        dict.add_analysis("sol", MorphoAnalysis::new("sol-1", "NC"));

        let ud2 = Udpipe2Model::from_bundle(bundle)
            .unwrap()
            .with_wembedding_provider(Arc::clone(&provider) as Arc<dyn WEmbeddingProvider>)
            .with_morpho_dictionary(Arc::new(dict))
            .unwrap()
            .with_predict_options(PredictOptions::new().with_max_form_length(32));
        assert_eq!(ud2.predict_options().max_form_length, 32);
        let model = Model::from_udpipe2(ud2);

        // Full tokenize + tag + parse through Pipeline on two sentences -> 1 embed_batch call
        let pipe = Pipeline::new(
            &model,
            "tokenize",
            Pipeline::DEFAULT,
            Pipeline::DEFAULT,
            "conllu",
        )
        .unwrap();
        let out = pipe.process("del sol . del sol .").unwrap();
        assert_eq!(provider.call_count(), 1);
        assert!(out.contains("1-2\tdel\t_\t_\t_\t_\t_\t_\t_\t_\n"));
        assert!(out.contains("3\tsol\tsol-1\tNOUN\tNC\tNumber=Sing\t"));

        // Direct tag/parse/annotate convenience methods
        let mut s = Sentence::new();
        s.add_word("sol");
        model.tag(&mut s, Model::DEFAULT).unwrap();
        assert_eq!(s.words[1].upostag, "NOUN");
        assert_eq!(s.words[1].lemma, "sol-1");
        assert_eq!(s.words[1].head, None);
        model.parse(&mut s, Model::DEFAULT).unwrap();
        assert_eq!(s.words[1].head, Some(0));
        assert_eq!(s.words[1].deprel, "root");

        // Unknown tagger/parser options (including legacy beam_search) fail with InvalidOption
        assert!(matches!(
            model.tag(&mut s, "unknown_flag=1"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            model.parse(&mut s, "beam_search=5"),
            Err(UdpipeError::InvalidOption(_))
        ));
        let bad_pipe = Pipeline::new(
            &model,
            "horizontal",
            Pipeline::DEFAULT,
            "beam_search=5",
            "conllu",
        )
        .unwrap();
        assert!(matches!(
            bad_pipe.process("sol\n"),
            Err(UdpipeError::InvalidOption(_))
        ));

        // Partial tasks: NONE succeeds without invoking provider
        let calls_before = provider.call_count();
        model
            .annotate(std::slice::from_mut(&mut s), AnnotationTasks::NONE)
            .unwrap();
        assert_eq!(provider.call_count(), calls_before);

        // Tokenizer-only model rejects annotation tasks with UdpipeError::Model,
        // allows NONE with empty options, and rejects NONE with unknown options.
        let tok_model = Model::from_bytes(&tok_bytes).unwrap();
        assert!(matches!(
            tok_model.tag(&mut s, ""),
            Err(UdpipeError::Model(_))
        ));
        assert!(matches!(
            tok_model.parse(&mut s, ""),
            Err(UdpipeError::Model(_))
        ));
        assert!(matches!(
            tok_model.annotate(std::slice::from_mut(&mut s), AnnotationTasks::PARSE),
            Err(UdpipeError::Model(_))
        ));
        assert!(
            tok_model
                .annotate(std::slice::from_mut(&mut s), AnnotationTasks::NONE)
                .is_ok()
        );
        let non_empty_opts =
            AnnotatorOptions::new(NamedValues::parse("foo=1").unwrap(), NamedValues::new());
        assert!(matches!(
            tok_model.annotate_batch(
                std::slice::from_mut(&mut s),
                AnnotationTasks::NONE,
                &non_empty_opts
            ),
            Err(UdpipeError::InvalidOption(_))
        ));

        // Model without parser rejects parse; model without XPOS rejects MorphoDictionary;
        // model without tokenizer rejects tokenize.
        let no_parse_no_xpos = build_synthetic_bundle(false, false, 0, None);
        let restricted = Udpipe2Model::from_bundle(no_parse_no_xpos).unwrap();
        assert!(!restricted.has_tokenizer());
        assert!(!restricted.supports_tokenizer());
        assert!(!restricted.supports_tasks(AnnotationTasks::PARSE));
        assert!(restricted.supports_tasks(AnnotationTasks::TAG_AND_LEMMA));
        assert!(matches!(
            restricted.new_tokenizer(""),
            Err(UdpipeError::Model(_))
        ));
        assert!(matches!(
            restricted.parse(&mut s, ""),
            Err(UdpipeError::Model(_))
        ));
        assert!(matches!(
            restricted.with_morpho_dictionary(Arc::new(InMemoryMorphoDictionary::new())),
            Err(UdpipeError::Model(_))
        ));
    }
}
