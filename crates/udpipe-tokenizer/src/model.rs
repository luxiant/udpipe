//! Direct `.udpipe` Section 1 tokenizer model loader and [`udpipe_resf_core::ModelBackend`].
//!
//! Loads existing `.udpipe` binary files via [`udpipe_resf_infra::UdpipeContainer`] without external
//! conversion, decodes the tokenizer section (`Generic`, `Czech`, or `Gru`) and
//! optional [`crate::MultiwordSplitter`], exposes legacy tagger/parser skip diagnostics,
//! and integrates end-to-end with [`udpipe_resf_core::Pipeline`].

// DD:DQ-4 — Load UDPipe 1 tokenizer and multiword splitter while ignoring legacy tagger/parser weights.
// DD:DQ-8 — Load .udpipe tokenizer sections directly without external offline conversion.
// DD:DQ-14 — Mark TokenizerModel #[non_exhaustive] and keep external crate types isolated.
// DD:DQ-37 — Implement TokenizerModel implementing udpipe_core::Tokenizer and ModelBackend.
// DD:DQ-39 — Expose load/from_bytes_with_limits/multiword_splitter and handle missing tokenizer sections cleanly.
// DD:term:tokenizer-model — Define TokenizerModel bridging UdpipeContainer Section 1 to Pipeline.
// DD:F-1 — Reject missing tokenizer sections, unknown options, and unsupported annotation tasks explicitly.

use std::path::Path;
use std::sync::Arc;

use udpipe_resf_core::{
    AnnotationTasks, AnnotatorOptions, InputFormat, ModelBackend, Sentence, Tokenizer,
};
use udpipe_resf_infra::container::{LegacySectionSummary, TokenizerSection, UdpipeContainer};
use udpipe_resf_infra::{BinaryLimits, LzmaLimits, UdpipeError, UdpipeResult};

use crate::czech::CzechTokenizer;
use crate::generic::GenericTokenizer;
use crate::gru::GruTokenizer;
use crate::multiword::MultiwordSplitter;
use crate::raw::{MultiwordExpander, RawTokenizer};
use crate::wrapper::{TokenizerInputFormat, TokenizerOptions};

#[derive(Debug, Clone)]
enum TokenizerKind {
    Generic(GenericTokenizer),
    Czech(CzechTokenizer),
    Gru(GruTokenizer),
}

impl TokenizerKind {
    fn new_raw_tokenizer(&self) -> Box<dyn RawTokenizer> {
        match self {
            Self::Generic(tok) => tok.new_raw_tokenizer(),
            Self::Czech(tok) => tok.new_raw_tokenizer(),
            Self::Gru(tok) => tok.new_raw_tokenizer(),
        }
    }
}

/// Thread-safe (`Send + Sync`) tokenizer model loaded directly from a `.udpipe` container.
///
/// Implements both [`udpipe_resf_core::Tokenizer`] and [`udpipe_resf_core::ModelBackend`] so it
/// can drive [`udpipe_resf_core::Pipeline`] for tokenization and multiword expansion without
/// interpreting legacy MorphoDiTa tagger or Parsito parser sections.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TokenizerModel {
    model_version: u8,
    tokenizer: Option<TokenizerKind>,
    splitter: Option<Arc<MultiwordSplitter>>,
    legacy: LegacySectionSummary,
}

impl TokenizerModel {
    /// Reads and loads a [`TokenizerModel`] directly from a `.udpipe` file on disk.
    ///
    /// File I/O failures propagate as [`UdpipeError::Io`] with the offending path attached.
    pub fn load(path: impl AsRef<Path>) -> UdpipeResult<Self> {
        let container = UdpipeContainer::from_file(path)?;
        Self::from_container(&container)
    }

    /// Decodes a [`TokenizerModel`] from an in-memory `.udpipe` byte slice using default limits.
    pub fn from_bytes(bytes: &[u8]) -> UdpipeResult<Self> {
        let container = UdpipeContainer::from_bytes(bytes)?;
        Self::from_container(&container)
    }

    /// Decodes a [`TokenizerModel`] from `.udpipe` bytes with explicit binary and LZMA limits.
    pub fn from_bytes_with_limits(
        bytes: &[u8],
        binary_limits: BinaryLimits,
        lzma_limits: LzmaLimits,
    ) -> UdpipeResult<Self> {
        let container = UdpipeContainer::from_bytes_with_limits(bytes, binary_limits, lzma_limits)?;
        Self::from_container(&container)
    }

    /// Constructs a [`TokenizerModel`] from an already-parsed [`UdpipeContainer`].
    ///
    /// Containers with `tokenizer == None` (`has_tokenizer == 0`) load cleanly with
    /// [`Self::has_tokenizer`] returning `false`, and subsequent [`Self::new_tokenizer`]
    /// calls return [`UdpipeError::Model`].
    pub fn from_container(container: &UdpipeContainer) -> UdpipeResult<Self> {
        let Some(tok_section) = container.tokenizer.as_ref() else {
            return Ok(Self {
                model_version: container.version,
                tokenizer: None,
                splitter: None,
                legacy: container.legacy,
            });
        };

        let tokenizer = match tok_section {
            TokenizerSection::Generic { .. } => {
                TokenizerKind::Generic(GenericTokenizer::from_section(tok_section)?)
            }
            TokenizerSection::Czech { .. } => {
                TokenizerKind::Czech(CzechTokenizer::from_section(tok_section)?)
            }
            TokenizerSection::Gru { .. } => {
                TokenizerKind::Gru(GruTokenizer::from_section(tok_section)?)
            }
            other => {
                return Err(UdpipeError::Model(format!(
                    "unsupported .udpipe tokenizer section: {other:?}"
                )));
            }
        };

        let splitter = match container.multiword_splitter.as_ref() {
            Some(mwt_section) => Some(Arc::new(MultiwordSplitter::from_section(mwt_section)?)),
            None => None,
        };

        Ok(Self {
            model_version: container.version,
            tokenizer: Some(tokenizer),
            splitter,
            legacy: container.legacy,
        })
    }

    /// Returns the `.udpipe` container format version (`1..=3`).
    #[must_use]
    pub const fn model_version(&self) -> u8 {
        self.model_version
    }

    /// Returns `true` if this model contains a tokenizer section.
    #[must_use]
    pub const fn has_tokenizer(&self) -> bool {
        self.tokenizer.is_some()
    }

    /// Returns `true` if this model contains a decoded [`MultiwordSplitter`] section.
    #[must_use]
    pub const fn has_multiword_splitter(&self) -> bool {
        self.splitter.is_some()
    }

    /// Borrows the attached [`MultiwordSplitter`], if present.
    #[must_use]
    pub fn multiword_splitter(&self) -> Option<&MultiwordSplitter> {
        self.splitter.as_deref()
    }

    /// Returns diagnostic metadata for unparsed legacy tagger/parser bytes after Section 1.
    #[must_use]
    pub const fn legacy_sections(&self) -> &LegacySectionSummary {
        &self.legacy
    }

    /// Instantiates a streaming [`InputFormat`] tokenizer configured with `options`.
    ///
    /// Accepts `"normalized_spaces"`, `"presegmented"`, and `"ranges"`; rejects unknown
    /// options with [`UdpipeError::InvalidOption`] and missing tokenizer sections with
    /// [`UdpipeError::Model`].
    pub fn new_tokenizer(&self, options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
        let Some(tok) = self.tokenizer.as_ref() else {
            return Err(UdpipeError::Model(
                "loaded .udpipe model does not contain a tokenizer section".to_string(),
            ));
        };
        let parsed = TokenizerOptions::parse(options)?;
        let splitter = self
            .splitter
            .as_ref()
            .map(|s| Arc::clone(s) as Arc<dyn MultiwordExpander>);
        Ok(TokenizerInputFormat::build_input_format(
            tok.new_raw_tokenizer(),
            splitter,
            parsed,
        ))
    }
}

impl Tokenizer for TokenizerModel {
    fn new_tokenizer(&self, options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
        Self::new_tokenizer(self, options)
    }
}

impl ModelBackend for TokenizerModel {
    fn new_tokenizer(&self, options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
        Self::new_tokenizer(self, options)
    }

    fn annotate_batch(
        &self,
        _sentences: &mut [Sentence],
        tasks: AnnotationTasks,
        _options: &AnnotatorOptions,
    ) -> UdpipeResult<()> {
        if tasks.is_empty() {
            Ok(())
        } else {
            Err(UdpipeError::Model(
                "TokenizerModel does not support tagging, lemmatization, or dependency parsing"
                    .to_string(),
            ))
        }
    }

    fn supports_tokenizer(&self) -> bool {
        self.has_tokenizer()
    }

    fn supports_tasks(&self, tasks: AnnotationTasks) -> bool {
        tasks.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::env;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    use udpipe_resf_core::Pipeline;
    use udpipe_resf_infra::container::{CzechTokenizerLanguage, MultiwordSplitterSection};

    use super::*;
    use crate::gru::GruTokenizerParams;

    fn make_mwt_section() -> MultiwordSplitterSection {
        let mut full = BTreeMap::new();
        full.insert("del".to_string(), vec!["de".to_string(), "el".to_string()]);
        let mut suffix = BTreeMap::new();
        suffix.insert("lo".to_string(), vec!["".to_string(), "lo".to_string()]);
        let splitter = MultiwordSplitter::new(2, full, suffix).unwrap();
        MultiwordSplitterSection::new(2, splitter.to_payload_bytes().unwrap()).unwrap()
    }

    fn make_gru_section() -> TokenizerSection {
        let mut params = GruTokenizerParams::new(2, 2, 50, false, 16).unwrap();
        for j in 0..16 {
            params.gru_fwd.x_z.bias[j] = -10.0;
            params.gru_fwd.x.weights[j * 16 + j] = 2.0;
        }
        params.projection_fwd.bias = vec![1.0, 0.0, 0.0];
        params.projection_fwd.weights[16] = 5.0; // class 1 (EOT) from dim 0
        params.projection_fwd.weights[32 + 1] = 5.0; // class 2 (EOS) from dim 1

        let mut e_eos = vec![0.0_f32; 16];
        e_eos[1] = 1.0;
        params.embeddings.insert('.', e_eos);

        let gru = GruTokenizer::from_params(params).unwrap();
        TokenizerSection::Gru {
            version: 2,
            payload: gru.to_payload_bytes().unwrap(),
        }
    }

    #[test]
    fn loads_generic_czech_and_gru_containers_with_multiword_and_pipeline() {
        let mwt_sec = make_mwt_section();

        // 1. Generic + MWT + synthetic legacy tail bytes
        let gen_container = UdpipeContainer::new_tokenizer_only(
            3,
            Some(TokenizerSection::Generic { version: 2 }),
            Some(mwt_sec.clone()),
        )
        .unwrap();
        let mut gen_bytes = gen_container.to_tokenizer_only_bytes().unwrap();
        gen_bytes.truncate(gen_bytes.len() - 2);
        gen_bytes.extend_from_slice(&[2u8, 0xDE, 0xAD, 0xBE, 0xEF]);

        let gen_model = TokenizerModel::from_bytes(&gen_bytes).unwrap();
        assert_eq!(gen_model.model_version(), 3);
        assert!(gen_model.has_tokenizer());
        assert!(gen_model.has_multiword_splitter());
        assert_eq!(gen_model.multiword_splitter().unwrap().full_rules_len(), 1);
        assert_eq!(gen_model.legacy_sections().num_taggers, Some(2));
        assert_eq!(gen_model.legacy_sections().remaining_bytes, 5);

        let pipe = Pipeline::new(
            &gen_model,
            "tokenizer=ranges",
            Pipeline::NONE,
            Pipeline::NONE,
            "conllu",
        )
        .unwrap();
        let out = pipe.process("Del sol.").unwrap();
        assert!(out.contains("1-2\tDel\t_\t_\t_\t_\t_\t_\t_\tTokenRange=0:3\n"));
        assert!(out.contains("1\tDe\t_\t_\t_\t_\t_\t_\t_\t_\n"));
        assert!(out.contains("2\tel\t_\t_\t_\t_\t_\t_\t_\t_\n"));

        // 2. Czech + MWT
        let cz_container = UdpipeContainer::new_tokenizer_only(
            2,
            Some(TokenizerSection::Czech {
                language: CzechTokenizerLanguage::Czech,
                version: 2,
            }),
            Some(mwt_sec.clone()),
        )
        .unwrap();
        let cz_model = TokenizerModel::from_container(&cz_container).unwrap();
        let mut cz_reader = cz_model.new_tokenizer("").unwrap();
        let cz_sents = cz_reader.read_sentences("Prof. Novák 3,14.").unwrap();
        assert_eq!(cz_sents.len(), 1);
        assert_eq!(cz_sents[0].words[4].form, "3,14");

        // 3. GRU + MWT via LZMA1-compressed .udpipe bytes
        let gru_container =
            UdpipeContainer::new_tokenizer_only(3, Some(make_gru_section()), Some(mwt_sec))
                .unwrap();
        let gru_bytes = gru_container.to_tokenizer_only_bytes().unwrap();
        let gru_model = TokenizerModel::from_bytes(&gru_bytes).unwrap();
        let gru_pipe = Pipeline::new(
            &gru_model,
            "tokenizer=normalized_spaces",
            Pipeline::NONE,
            Pipeline::NONE,
            "conllu",
        )
        .unwrap();
        let gru_out = gru_pipe.process("del dálo.").unwrap();
        assert!(gru_out.contains("1-2\tdel\t_\t_\t_\t_\t_\t_\t_\t_\n"));
        assert!(gru_out.contains("1\tde\t_\t_\t_\t_\t_\t_\t_\t_\n"));
        assert!(gru_out.contains("2\tel\t_\t_\t_\t_\t_\t_\t_\t_\n"));
    }

    #[test]
    fn handles_missing_tokenizer_annotation_rejection_and_file_io() {
        let empty_container = UdpipeContainer::new_tokenizer_only(3, None, None).unwrap();
        let empty_model = TokenizerModel::from_container(&empty_container).unwrap();
        assert!(!empty_model.has_tokenizer());
        assert!(!empty_model.has_multiword_splitter());
        assert!(empty_model.multiword_splitter().is_none());
        assert!(!empty_model.supports_tokenizer());
        assert!(empty_model.supports_tasks(AnnotationTasks::NONE));
        assert!(!empty_model.supports_tasks(AnnotationTasks::TAG_AND_LEMMA));
        assert!(matches!(
            empty_model.new_tokenizer(""),
            Err(UdpipeError::Model(_))
        ));
        assert!(matches!(
            Pipeline::new(
                &empty_model,
                "tokenizer",
                Pipeline::NONE,
                Pipeline::NONE,
                "conllu"
            ),
            Err(UdpipeError::Model(_))
        ));

        // Requesting tagger or parser on a TokenizerModel fails with UdpipeError::Model
        let gen_container = UdpipeContainer::new_tokenizer_only(
            3,
            Some(TokenizerSection::Generic { version: 2 }),
            Some(make_mwt_section()),
        )
        .unwrap();
        let gen_model = TokenizerModel::from_container(&gen_container).unwrap();
        assert!(matches!(
            Pipeline::new(
                &gen_model,
                "tokenizer",
                Pipeline::DEFAULT,
                Pipeline::NONE,
                "conllu"
            ),
            Err(UdpipeError::Model(_))
        ));
        assert!(matches!(
            gen_model.annotate_batch(
                &mut [],
                AnnotationTasks::PARSE,
                &AnnotatorOptions::default()
            ),
            Err(UdpipeError::Model(_))
        ));
        assert!(
            gen_model
                .annotate_batch(&mut [], AnnotationTasks::NONE, &AnnotatorOptions::default())
                .is_ok()
        );

        // Disk load round-trip and missing file Io error with path
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = env::temp_dir().join(format!(
            "udpipe_tok_model_{}_{}.udpipe",
            std::process::id(),
            nanos
        ));
        fs::write(&path, gen_container.to_tokenizer_only_bytes().unwrap()).unwrap();
        let loaded = TokenizerModel::load(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert!(loaded.has_tokenizer());

        let err = TokenizerModel::load(&path).unwrap_err();
        assert!(matches!(err, UdpipeError::Io { path: Some(_), .. }));
    }
}
