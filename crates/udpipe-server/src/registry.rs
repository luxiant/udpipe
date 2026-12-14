//! Deterministic multithreaded model registry (`ModelRegistry`) for `udpipe-resf-server`.
//!
//! Manages multiple [`udpipe_resf::Model`] instances keyed by canonical model IDs,
//! explicit aliases, and first-registered hyphen-delimited prefixes in
//! deterministic [`BTreeMap`] order for lock-free read-only sharing across
//! worker threads via [`Arc`].

// DD:DQ-14 — Mark public configuration and metadata types #[non_exhaustive].
// DD:DQ-74 — Implement BTreeMap-backed ModelRegistry with strict config validation and deterministic alias resolution.
// DD:DQ-78 — Enforce explicit ID/alias collision rejection, first-registered hyphen prefixes, empty model default, and resolved default_model.
// DD:F-1 — Reject empty IDs, duplicate IDs, alias collisions, and unknown models explicitly without silent fallback.
// DD:term:model-registry — Define the canonical immutable multithreaded ModelRegistry contract.

use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use udpipe_resf::{
    AnnotationTasks, Model, ModelBackend, ModelLimits, MorphoDictionary, PredictOptions,
    TokenizerModel, Udpipe2Bundle, Udpipe2Model, UdpipeError, UdpipeResult, WEmbeddingProvider,
};

/// Actual runtime capabilities exposed by a registered [`Model`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelCapabilities {
    /// Whether the model provides a tokenizer (`model.supports_tokenizer()`).
    pub tokenizer: bool,
    /// Whether the model supports tagging and lemmatization (`AnnotationTasks::TAG_AND_LEMMA`).
    pub tagger: bool,
    /// Whether the model supports dependency parsing (`AnnotationTasks::PARSE`).
    pub parser: bool,
}

impl ModelCapabilities {
    /// Inspects `model` to determine its actual supported capabilities.
    #[must_use]
    pub fn from_model(model: &Model) -> Self {
        Self {
            tokenizer: model.supports_tokenizer(),
            tagger: model.supports_tasks(AnnotationTasks::TAG_AND_LEMMA),
            parser: model.supports_tasks(AnnotationTasks::PARSE),
        }
    }

    /// Returns the supported capability names in canonical UDPipe REST order
    /// (`"tokenizer"`, `"tagger"`, `"parser"`).
    #[must_use]
    pub fn as_capability_names(self) -> Vec<String> {
        let mut names = Vec::with_capacity(3);
        if self.tokenizer {
            names.push("tokenizer".to_string());
        }
        if self.tagger {
            names.push("tagger".to_string());
        }
        if self.parser {
            names.push("parser".to_string());
        }
        names
    }
}

/// Source used to materialize a [`Model`] when registering a [`ModelSpec`].
#[non_exhaustive]
pub enum ModelSource {
    /// Load a `.udpipe` or `UDPipe Native Bundle` v1 file from disk.
    Path(PathBuf),
    /// Load a `UDPipe Native Bundle` v1 file paired with an external `.udpipe` tokenizer file.
    BundleWithTokenizer {
        /// Path to the `UDPipe Native Bundle` v1 file.
        bundle_path: PathBuf,
        /// Path to the external `.udpipe` tokenizer file.
        tokenizer_path: PathBuf,
    },
    /// Decode a `.udpipe` or `UDPipe Native Bundle` v1 payload from in-memory bytes.
    Bytes(Vec<u8>),
    /// Attach an already loaded [`Model`] directly.
    Loaded(Model),
}

impl fmt::Debug for ModelSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Path(path) => f.debug_tuple("Path").field(path).finish(),
            Self::BundleWithTokenizer {
                bundle_path,
                tokenizer_path,
            } => f
                .debug_struct("BundleWithTokenizer")
                .field("bundle_path", bundle_path)
                .field("tokenizer_path", tokenizer_path)
                .finish(),
            Self::Bytes(bytes) => f.debug_struct("Bytes").field("len", &bytes.len()).finish(),
            Self::Loaded(model) => f.debug_tuple("Loaded").field(model).finish(),
        }
    }
}

/// Declarative specification for registering a model in [`ModelRegistryBuilder`].
#[non_exhaustive]
pub struct ModelSpec {
    /// Canonical model identifier (must be non-empty).
    pub id: String,
    /// Explicit alias names (each must be non-empty and mutually disjoint from all IDs and aliases).
    pub aliases: Vec<String>,
    /// Underlying model source.
    pub source: ModelSource,
    /// Optional model-specific acknowledgement URLs or notices (empty entries are ignored on output).
    pub acknowledgements: Vec<String>,
    /// Optional contextual word embedding provider bound to a `UDPipe 2` model.
    pub wembedding_provider: Option<Arc<dyn WEmbeddingProvider>>,
    /// Optional Czech PDT-C morphological dictionary bound to a `UDPipe 2` model.
    pub morpho_dictionary: Option<Arc<dyn MorphoDictionary>>,
    /// Optional inference-time [`PredictOptions`] override bound to a `UDPipe 2` model.
    pub predict_options: Option<PredictOptions>,
    /// Safety and OOM limits enforced when loading from disk or bytes.
    pub limits: ModelLimits,
}

impl fmt::Debug for ModelSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelSpec")
            .field("id", &self.id)
            .field("aliases", &self.aliases)
            .field("source", &self.source)
            .field("acknowledgements", &self.acknowledgements)
            .field(
                "has_wembedding_provider",
                &self.wembedding_provider.is_some(),
            )
            .field("has_morpho_dictionary", &self.morpho_dictionary.is_some())
            .field("predict_options", &self.predict_options)
            .field("limits", &self.limits)
            .finish()
    }
}

impl ModelSpec {
    /// Creates a [`ModelSpec`] backed by a model file on disk.
    #[must_use]
    pub fn from_path(id: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        Self::new(id, ModelSource::Path(path.into()))
    }

    /// Creates a [`ModelSpec`] backed by a bundle file paired with an external `.udpipe` tokenizer.
    #[must_use]
    pub fn from_bundle_with_tokenizer(
        id: impl Into<String>,
        bundle_path: impl Into<PathBuf>,
        tokenizer_path: impl Into<PathBuf>,
    ) -> Self {
        Self::new(
            id,
            ModelSource::BundleWithTokenizer {
                bundle_path: bundle_path.into(),
                tokenizer_path: tokenizer_path.into(),
            },
        )
    }

    /// Creates a [`ModelSpec`] backed by in-memory model bytes.
    #[must_use]
    pub fn from_bytes(id: impl Into<String>, bytes: Vec<u8>) -> Self {
        Self::new(id, ModelSource::Bytes(bytes))
    }

    /// Creates a [`ModelSpec`] backed by an already loaded [`Model`].
    #[must_use]
    pub fn from_model(id: impl Into<String>, model: Model) -> Self {
        Self::new(id, ModelSource::Loaded(model))
    }

    /// Creates a [`ModelSpec`] with an explicit [`ModelSource`].
    #[must_use]
    pub fn new(id: impl Into<String>, source: ModelSource) -> Self {
        Self {
            id: id.into(),
            aliases: Vec::new(),
            source,
            acknowledgements: Vec::new(),
            wembedding_provider: None,
            morpho_dictionary: None,
            predict_options: None,
            limits: ModelLimits::default(),
        }
    }

    /// Appends a single explicit alias.
    #[must_use]
    pub fn with_alias(mut self, alias: impl Into<String>) -> Self {
        self.aliases.push(alias.into());
        self
    }

    /// Appends multiple explicit aliases.
    #[must_use]
    pub fn with_aliases<I, S>(mut self, aliases: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.aliases.extend(aliases.into_iter().map(Into::into));
        self
    }

    /// Appends a single model-specific acknowledgement entry.
    #[must_use]
    pub fn with_acknowledgement(mut self, acknowledgement: impl Into<String>) -> Self {
        self.acknowledgements.push(acknowledgement.into());
        self
    }

    /// Appends multiple model-specific acknowledgement entries.
    #[must_use]
    pub fn with_acknowledgements<I, S>(mut self, acknowledgements: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.acknowledgements
            .extend(acknowledgements.into_iter().map(Into::into));
        self
    }

    /// Attaches a [`WEmbeddingProvider`] to the model.
    #[must_use]
    pub fn with_wembedding_provider(mut self, provider: Arc<dyn WEmbeddingProvider>) -> Self {
        self.wembedding_provider = Some(provider);
        self
    }

    /// Attaches a [`MorphoDictionary`] to the model.
    #[must_use]
    pub fn with_morpho_dictionary(mut self, dictionary: Arc<dyn MorphoDictionary>) -> Self {
        self.morpho_dictionary = Some(dictionary);
        self
    }

    /// Overrides the inference-time [`PredictOptions`] on the model.
    #[must_use]
    pub fn with_predict_options(mut self, options: PredictOptions) -> Self {
        self.predict_options = Some(options);
        self
    }

    /// Sets explicit [`ModelLimits`] used when decoding `Path` or `Bytes` sources.
    #[must_use]
    pub const fn with_limits(mut self, limits: ModelLimits) -> Self {
        self.limits = limits;
        self
    }

    fn load_model(&self) -> UdpipeResult<Model> {
        let mut model = match &self.source {
            ModelSource::Path(path) => Model::load_with_limits(path, self.limits)?,
            ModelSource::BundleWithTokenizer {
                bundle_path,
                tokenizer_path,
            } => {
                let bundle = Udpipe2Bundle::load_with_limits(bundle_path, self.limits.bundle)?;
                let u2 = Udpipe2Model::from_bundle(bundle)?;
                let tok_bytes = std::fs::read(tokenizer_path).map_err(|err| {
                    UdpipeError::io_with_path(tokenizer_path.display().to_string(), &err)
                })?;
                let tok = TokenizerModel::from_bytes_with_limits(
                    &tok_bytes,
                    self.limits.binary,
                    self.limits.lzma,
                )?;
                Model::from_udpipe2(u2.with_tokenizer(tok))
            }
            ModelSource::Bytes(bytes) => Model::from_bytes_with_limits(bytes, self.limits)?,
            ModelSource::Loaded(loaded) => loaded.clone(),
        };

        let has_udpipe2_override = self.wembedding_provider.is_some()
            || self.morpho_dictionary.is_some()
            || self.predict_options.is_some();

        if has_udpipe2_override {
            let Some(u2_ref) = model.as_udpipe2() else {
                return Err(UdpipeError::Config(format!(
                    "model '{}' is tokenizer-only and cannot accept wembedding_provider, morpho_dictionary, or predict_options",
                    self.id
                )));
            };
            let mut u2 = u2_ref.clone();
            if let Some(provider) = &self.wembedding_provider {
                u2 = u2.with_wembedding_provider(Arc::clone(provider));
            }
            if let Some(dict) = &self.morpho_dictionary {
                u2 = u2.with_morpho_dictionary(Arc::clone(dict))?;
            }
            if let Some(opts) = &self.predict_options {
                u2 = u2.with_predict_options(opts.clone());
            }
            model = Model::from_udpipe2(u2);
        }

        Ok(model)
    }
}

/// Immutable metadata describing a registered model.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    /// Canonical model identifier.
    pub id: String,
    /// Explicit aliases registered for this model.
    pub aliases: Vec<String>,
    /// Actual supported capabilities of the loaded model.
    pub capabilities: ModelCapabilities,
    /// Non-empty model-specific acknowledgements (excluding the default UDPipe URL).
    pub acknowledgements: Vec<String>,
}

impl ModelInfo {
    /// Returns the supported capability names in canonical REST order
    /// (`"tokenizer"`, `"tagger"`, `"parser"`).
    #[must_use]
    pub fn capability_names(&self) -> Vec<String> {
        self.capabilities.as_capability_names()
    }
}

/// A registered model paired with its immutable [`ModelInfo`] metadata.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ModelEntry {
    model: Arc<Model>,
    info: ModelInfo,
}

impl ModelEntry {
    /// Returns the canonical model identifier.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.info.id
    }

    /// Returns the explicit aliases registered for this model.
    #[must_use]
    pub fn aliases(&self) -> &[String] {
        &self.info.aliases
    }

    /// Returns the model's supported capabilities.
    #[must_use]
    pub const fn capabilities(&self) -> ModelCapabilities {
        self.info.capabilities
    }

    /// Returns the non-empty model-specific acknowledgements.
    #[must_use]
    pub fn acknowledgements(&self) -> &[String] {
        &self.info.acknowledgements
    }

    /// Borrows the immutable [`ModelInfo`] metadata.
    #[must_use]
    pub const fn info(&self) -> &ModelInfo {
        &self.info
    }

    /// Borrows the underlying [`Model`].
    #[must_use]
    pub fn model(&self) -> &Model {
        self.model.as_ref()
    }

    /// Clones the shared [`Arc<Model>`] handle.
    #[must_use]
    pub fn model_arc(&self) -> Arc<Model> {
        Arc::clone(&self.model)
    }
}

/// Immutable, thread-safe (`Send + Sync`), deterministic registry of loaded UDPipe models.
#[non_exhaustive]
#[derive(Debug)]
pub struct ModelRegistry {
    models: BTreeMap<String, ModelEntry>,
    explicit_index: BTreeMap<String, String>,
    prefix_index: BTreeMap<String, String>,
    default_model_id: String,
}

impl ModelRegistry {
    /// Starts building a new [`ModelRegistry`].
    #[must_use]
    pub fn builder() -> ModelRegistryBuilder {
        ModelRegistryBuilder::new()
    }

    /// Returns the resolved canonical ID of the default model.
    #[must_use]
    pub fn default_model_id(&self) -> &str {
        &self.default_model_id
    }

    /// Returns the number of registered canonical models.
    #[must_use]
    pub fn len(&self) -> usize {
        self.models.len()
    }

    /// Returns `true` when the registry contains no models (always `false` for validated instances).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    /// Returns all registered models keyed by canonical ID in deterministic [`BTreeMap`] order.
    #[must_use]
    pub const fn models(&self) -> &BTreeMap<String, ModelEntry> {
        &self.models
    }

    /// Resolves `requested` to a registered [`ModelEntry`].
    ///
    /// - `None` or `Some("")` resolves to the configured default model.
    /// - Otherwise, matches explicit canonical IDs and explicit aliases first,
    ///   then first-registered hyphen-delimited prefixes.
    /// - Returns [`UdpipeError::InvalidOption`] if no registered model matches.
    pub fn resolve(&self, requested: Option<&str>) -> UdpipeResult<&ModelEntry> {
        let canonical = match requested {
            None | Some("") => self.default_model_id.as_str(),
            Some(name) => self
                .explicit_index
                .get(name)
                .or_else(|| self.prefix_index.get(name))
                .map(String::as_str)
                .ok_or_else(|| UdpipeError::InvalidOption(format!("unknown model '{name}'")))?,
        };

        self.models.get(canonical).ok_or_else(|| {
            UdpipeError::Internal(format!(
                "resolved canonical model '{canonical}' missing from registry"
            ))
        })
    }

    /// Resolves `requested` and returns only its canonical ID.
    pub fn resolve_id(&self, requested: Option<&str>) -> UdpipeResult<&str> {
        Ok(self.resolve(requested)?.id())
    }
}

/// Builder for constructing a validated, immutable [`ModelRegistry`].
#[non_exhaustive]
#[derive(Debug, Default)]
pub struct ModelRegistryBuilder {
    specs: Vec<ModelSpec>,
    default_model: Option<String>,
}

impl ModelRegistryBuilder {
    /// Creates an empty [`ModelRegistryBuilder`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a [`ModelSpec`] in deterministic registration order.
    #[must_use]
    pub fn add_model(mut self, spec: ModelSpec) -> Self {
        self.specs.push(spec);
        self
    }

    /// Sets the default model by canonical ID, explicit alias, or hyphen-delimited prefix.
    ///
    /// If omitted, the first registered model becomes the default.
    #[must_use]
    pub fn default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = Some(model.into());
        self
    }

    /// Validates all IDs, aliases, prefixes, and default model configuration, loads
    /// all models, and builds an immutable [`ModelRegistry`].
    pub fn build(self) -> UdpipeResult<ModelRegistry> {
        if self.specs.is_empty() {
            return Err(UdpipeError::Config(
                "ModelRegistry requires at least one registered model".to_string(),
            ));
        }

        // Pass 1: Validate all explicit canonical IDs and explicit aliases before loading models.
        let mut explicit_index: BTreeMap<String, String> = BTreeMap::new();
        for spec in &self.specs {
            if spec.id.is_empty() {
                return Err(UdpipeError::Config(
                    "canonical model ID must not be empty".to_string(),
                ));
            }
            if let Some(existing) = explicit_index.insert(spec.id.clone(), spec.id.clone()) {
                return Err(UdpipeError::Config(format!(
                    "duplicate or colliding model identifier '{}' (already bound to '{}')",
                    spec.id, existing
                )));
            }
            for alias in &spec.aliases {
                if alias.is_empty() {
                    return Err(UdpipeError::Config(format!(
                        "model '{}' contains an empty alias",
                        spec.id
                    )));
                }
                if let Some(existing) = explicit_index.insert(alias.clone(), spec.id.clone()) {
                    return Err(UdpipeError::Config(format!(
                        "alias '{}' for model '{}' collides with existing identifier or alias bound to '{}'",
                        alias, spec.id, existing
                    )));
                }
            }
        }

        // Pass 2: Register hyphen-delimited auto-prefixes in registration order for keys
        // that do not collide with any explicit canonical ID or explicit alias.
        let mut prefix_index: BTreeMap<String, String> = BTreeMap::new();
        for spec in &self.specs {
            register_hyphen_prefixes(&spec.id, &spec.id, &explicit_index, &mut prefix_index);
            for alias in &spec.aliases {
                register_hyphen_prefixes(alias, &spec.id, &explicit_index, &mut prefix_index);
            }
        }

        // Validate default model resolution up front before doing expensive model I/O.
        let default_model_id = match self.default_model {
            None => self.specs[0].id.clone(),
            Some(ref requested) if requested.is_empty() => {
                return Err(UdpipeError::Config(
                    "default_model must not be empty when explicitly specified".to_string(),
                ));
            }
            Some(ref requested) => explicit_index
                .get(requested)
                .or_else(|| prefix_index.get(requested))
                .cloned()
                .ok_or_else(|| {
                    UdpipeError::Config(format!(
                        "default_model '{requested}' does not match any registered model"
                    ))
                })?,
        };

        // Pass 3: Materialize models and construct entries.
        let mut models: BTreeMap<String, ModelEntry> = BTreeMap::new();
        for spec in &self.specs {
            let model = spec.load_model()?;
            let capabilities = ModelCapabilities::from_model(&model);
            let acknowledgements: Vec<String> = spec
                .acknowledgements
                .iter()
                .filter(|ack| !ack.is_empty())
                .cloned()
                .collect();
            let info = ModelInfo {
                id: spec.id.clone(),
                aliases: spec.aliases.clone(),
                capabilities,
                acknowledgements,
            };
            models.insert(
                spec.id.clone(),
                ModelEntry {
                    model: Arc::new(model),
                    info,
                },
            );
        }

        Ok(ModelRegistry {
            models,
            explicit_index,
            prefix_index,
            default_model_id,
        })
    }
}

fn register_hyphen_prefixes(
    name: &str,
    canonical_id: &str,
    explicit_index: &BTreeMap<String, String>,
    prefix_index: &mut BTreeMap<String, String>,
) {
    for (idx, byte) in name.bytes().enumerate() {
        if byte == b'-' && idx > 0 {
            let prefix = &name[..idx];
            if !explicit_index.contains_key(prefix) && !prefix_index.contains_key(prefix) {
                prefix_index.insert(prefix.to_string(), canonical_id.to_string());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use udpipe_resf::infra::container::{
        MultiwordSplitterSection, TokenizerSection, UdpipeContainer,
    };
    use udpipe_resf::{MultiwordSplitter, TokenizerModel};

    fn assert_send_sync<T: Send + Sync>() {}

    fn synthetic_tokenizer_bytes() -> Vec<u8> {
        let section = TokenizerSection::Generic { version: 1 };
        let splitter = MultiwordSplitter::new(2, BTreeMap::new(), BTreeMap::new()).unwrap();
        let mwt = MultiwordSplitterSection::new(2, splitter.to_payload_bytes().unwrap()).unwrap();
        let container = UdpipeContainer::new_tokenizer_only(3, Some(section), Some(mwt)).unwrap();
        container.to_tokenizer_only_bytes().unwrap()
    }

    fn synthetic_tokenizer_model() -> Model {
        Model::from_bytes(&synthetic_tokenizer_bytes()).unwrap()
    }

    #[test]
    fn public_registry_types_are_send_and_sync() {
        assert_send_sync::<ModelCapabilities>();
        assert_send_sync::<ModelSource>();
        assert_send_sync::<ModelSpec>();
        assert_send_sync::<ModelInfo>();
        assert_send_sync::<ModelEntry>();
        assert_send_sync::<ModelRegistry>();
        assert_send_sync::<ModelRegistryBuilder>();
    }

    #[test]
    fn resolves_explicit_aliases_auto_prefixes_and_default_model() {
        let m1 = synthetic_tokenizer_model();
        let m2 = synthetic_tokenizer_model();

        let registry = ModelRegistry::builder()
            .add_model(
                ModelSpec::from_model("english-ewt-ud-2.12", m1)
                    .with_alias("en-ewt")
                    .with_acknowledgements(["", "https://example.org/ewt"]),
            )
            .add_model(
                ModelSpec::from_model("english-gum-ud-2.12", m2)
                    .with_alias("en")
                    .with_acknowledgement("https://example.org/gum"),
            )
            .default_model("en")
            .build()
            .unwrap();

        // Explicit alias "en" beats first-model prefix "en" from "en-ewt",
        // and default_model resolves to its canonical ID.
        assert_eq!(registry.default_model_id(), "english-gum-ud-2.12");
        assert_eq!(registry.resolve(None).unwrap().id(), "english-gum-ud-2.12");
        assert_eq!(
            registry.resolve(Some("")).unwrap().id(),
            "english-gum-ud-2.12"
        );
        assert_eq!(
            registry.resolve(Some("en")).unwrap().id(),
            "english-gum-ud-2.12"
        );

        // Hyphen auto-prefix "english" belongs to first-registered model.
        assert_eq!(
            registry.resolve(Some("english")).unwrap().id(),
            "english-ewt-ud-2.12"
        );
        assert_eq!(
            registry.resolve(Some("english-ewt")).unwrap().id(),
            "english-ewt-ud-2.12"
        );
        assert_eq!(
            registry.resolve(Some("english-gum")).unwrap().id(),
            "english-gum-ud-2.12"
        );
        assert_eq!(
            registry.resolve(Some("en-ewt")).unwrap().id(),
            "english-ewt-ud-2.12"
        );

        // Unknown non-empty model fails with InvalidOption.
        assert!(matches!(
            registry.resolve(Some("nonexistent")),
            Err(UdpipeError::InvalidOption(_))
        ));

        // Capabilities report only actual capabilities in canonical order; empty acks stripped.
        let ewt = registry.resolve(Some("english-ewt-ud-2.12")).unwrap();
        assert_eq!(ewt.info().capability_names(), vec!["tokenizer"]);
        assert_eq!(ewt.acknowledgements(), &["https://example.org/ewt"]);

        // TokenizerModel check for completeness.
        let _ = TokenizerModel::from_bytes(&synthetic_tokenizer_bytes()).unwrap();
    }

    #[test]
    fn rejects_empty_registry_empty_ids_collisions_and_missing_default() {
        assert!(matches!(
            ModelRegistry::builder().build(),
            Err(UdpipeError::Config(_))
        ));

        let m = synthetic_tokenizer_model();
        assert!(matches!(
            ModelRegistry::builder()
                .add_model(ModelSpec::from_model("", m.clone()))
                .build(),
            Err(UdpipeError::Config(_))
        ));

        assert!(matches!(
            ModelRegistry::builder()
                .add_model(ModelSpec::from_model("en", m.clone()).with_alias(""))
                .build(),
            Err(UdpipeError::Config(_))
        ));

        // Duplicate canonical ID.
        assert!(matches!(
            ModelRegistry::builder()
                .add_model(ModelSpec::from_model("en", m.clone()))
                .add_model(ModelSpec::from_model("en", m.clone()))
                .build(),
            Err(UdpipeError::Config(_))
        ));

        // Alias colliding with own canonical ID.
        assert!(matches!(
            ModelRegistry::builder()
                .add_model(ModelSpec::from_model("en", m.clone()).with_alias("en"))
                .build(),
            Err(UdpipeError::Config(_))
        ));

        // Alias colliding with another model's canonical ID.
        assert!(matches!(
            ModelRegistry::builder()
                .add_model(ModelSpec::from_model("en-a", m.clone()).with_alias("en-b"))
                .add_model(ModelSpec::from_model("en-b", m.clone()))
                .build(),
            Err(UdpipeError::Config(_))
        ));

        // Alias colliding with another model's alias.
        assert!(matches!(
            ModelRegistry::builder()
                .add_model(ModelSpec::from_model("en-a", m.clone()).with_alias("shared"))
                .add_model(ModelSpec::from_model("en-b", m.clone()).with_alias("shared"))
                .build(),
            Err(UdpipeError::Config(_))
        ));

        // Missing or empty explicit default model.
        assert!(matches!(
            ModelRegistry::builder()
                .add_model(ModelSpec::from_model("en-a", m.clone()))
                .default_model("does-not-exist")
                .build(),
            Err(UdpipeError::Config(_))
        ));
        assert!(matches!(
            ModelRegistry::builder()
                .add_model(ModelSpec::from_model("en-a", m))
                .default_model("")
                .build(),
            Err(UdpipeError::Config(_))
        ));
    }
}
