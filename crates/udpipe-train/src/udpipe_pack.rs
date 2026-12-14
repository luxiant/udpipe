//! `.udpipe` v3 Section 1 tokenizer-only binary model packager.
//!
//! Serializes a trained [`GruTokenizer`] (or rule-based [`GenericTokenizer`] /
//! [`CzechTokenizer`]) together with an optional [`MultiwordSplitter`] into a
//! standard `.udpipe` v3 container (`"morphodita_parsito"`, `[0x7F, 0x7F]`
//! sentinel, LZMA1-compressed Section 1 chunks, trailing `num_taggers = 0`,
//! `has_parser = 0`) ready for immediate loading by [`udpipe_resf_tokenizer::TokenizerModel`]
//! and [`udpipe_resf_neural::Model`].

// DD:DQ-14 — Mark TokenizerPackInput #[non_exhaustive] for future tokenizer variants.
// DD:DQ-59 — Package trained tokenizers and multiword splitters into .udpipe v3 Section 1 containers.
// DD:F-1 — Propagate encoding and file I/O errors explicitly with offending file paths.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use udpipe_resf_infra::container::{
    CzechTokenizerLanguage, MULTIWORD_SPLITTER_VERSION_MAX, MultiwordSplitterSection,
    TokenizerSection, UDPIPE_VERSION_MAX, UdpipeContainer,
};
use udpipe_resf_infra::{UdpipeError, UdpipeResult};
use udpipe_resf_tokenizer::{CzechTokenizer, GenericTokenizer, GruTokenizer, MultiwordSplitter};

/// Tokenizer payload to package into Section 1 of a `.udpipe` v3 binary container.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum TokenizerPackInput {
    /// Rule-based generic tokenizer (`tokenizer_id = 2`).
    Generic {
        /// Rule version byte (typically `GenericTokenizer::DEFAULT_VERSION = 2`).
        version: u8,
    },
    /// Rule-based Czech/Slovak tokenizer (`tokenizer_id = 0`).
    Czech {
        /// Czech or Slovak language selector.
        language: CzechTokenizerLanguage,
        /// Rule version byte (typically `CzechTokenizer::DEFAULT_VERSION = 2`).
        version: u8,
    },
    /// Trained neural bidirectional GRU tokenizer (`tokenizer_id = 3`).
    Gru(GruTokenizer),
}

impl TokenizerPackInput {
    /// Creates a [`TokenizerPackInput::Generic`] from an existing [`GenericTokenizer`].
    #[must_use]
    pub const fn from_generic(tokenizer: &GenericTokenizer) -> Self {
        Self::Generic {
            version: tokenizer.version(),
        }
    }

    /// Creates a [`TokenizerPackInput::Czech`] from an existing [`CzechTokenizer`].
    #[must_use]
    pub const fn from_czech(tokenizer: &CzechTokenizer) -> Self {
        Self::Czech {
            language: tokenizer.language(),
            version: tokenizer.version(),
        }
    }

    /// Creates a [`TokenizerPackInput::Gru`] from a [`GruTokenizer`].
    #[must_use]
    pub const fn from_gru(tokenizer: GruTokenizer) -> Self {
        Self::Gru(tokenizer)
    }
}

/// Packages `tokenizer` and an optional `multiword_splitter` into a tokenizer-only
/// `.udpipe` v3 byte buffer (`num_taggers = 0`, `has_parser = 0`).
pub fn pack_tokenizer_udpipe_bytes(
    tokenizer: &TokenizerPackInput,
    multiword_splitter: Option<&MultiwordSplitter>,
) -> UdpipeResult<Vec<u8>> {
    let tok_section = match tokenizer {
        TokenizerPackInput::Generic { version } => TokenizerSection::Generic { version: *version },
        TokenizerPackInput::Czech { language, version } => TokenizerSection::Czech {
            language: *language,
            version: *version,
        },
        TokenizerPackInput::Gru(gru) => TokenizerSection::Gru {
            version: gru.version(),
            payload: gru.to_payload_bytes()?,
        },
    };

    let mwt_section = match multiword_splitter {
        Some(splitter) => {
            MultiwordSplitterSection::new(splitter.version(), splitter.to_payload_bytes()?)?
        }
        None => {
            let empty = MultiwordSplitter::new(
                MULTIWORD_SPLITTER_VERSION_MAX,
                BTreeMap::new(),
                BTreeMap::new(),
            )?;
            MultiwordSplitterSection::new(empty.version(), empty.to_payload_bytes()?)?
        }
    };

    let container = UdpipeContainer::new_tokenizer_only(
        UDPIPE_VERSION_MAX,
        Some(tok_section),
        Some(mwt_section),
    )?;
    container.to_tokenizer_only_bytes()
}

/// Packages `tokenizer` and an optional `multiword_splitter` into a `.udpipe` v3 file at `path`.
pub fn pack_tokenizer_udpipe_file(
    path: impl AsRef<Path>,
    tokenizer: &TokenizerPackInput,
    multiword_splitter: Option<&MultiwordSplitter>,
) -> UdpipeResult<()> {
    let bytes = pack_tokenizer_udpipe_bytes(tokenizer, multiword_splitter)?;
    let path_ref = path.as_ref();
    fs::write(path_ref, &bytes)
        .map_err(|err| UdpipeError::io_with_path(path_ref.display().to_string(), &err))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::time::{SystemTime, UNIX_EPOCH};

    use udpipe_resf_core::{MultiwordToken, Pipeline, Sentence, TokenMisc};
    use udpipe_resf_neural::Model;
    use udpipe_resf_tokenizer::TokenizerModel;

    use crate::multiword::{MultiwordSplitterTrainer, MultiwordSplitterTrainerConfig};
    use crate::tokenizer_gru::{GruTokenizerTrainer, GruTokenizerTrainerConfig};

    fn make_mwt_corpus() -> Vec<Sentence> {
        let mut s1 = Sentence::new();
        s1.add_word("de");
        s1.add_word("el");
        s1.multiword_tokens
            .push(MultiwordToken::new(1, 2, "del", ""));
        let w3 = s1.add_word("sol");
        w3.set_space_after(false);
        s1.add_word(".");

        let mut s2 = Sentence::new();
        s2.add_word("de");
        s2.add_word("el");
        s2.multiword_tokens
            .push(MultiwordToken::new(1, 2, "del", ""));
        let w4 = s2.add_word("rio");
        w4.set_space_after(false);
        s2.add_word("!");

        let mut corpus = Vec::new();
        for _ in 0..5 {
            corpus.push(s1.clone());
            corpus.push(s2.clone());
        }
        corpus
    }

    #[test]
    fn packs_trained_gru_and_mwt_and_round_trips_through_tokenizer_model_model_and_pipeline() {
        let corpus = make_mwt_corpus();

        let gru_cfg = GruTokenizerTrainerConfig::new()
            .with_dimension(16)
            .with_segment_size(16)
            .with_epochs(10)
            .with_batch_size(8)
            .with_instances_per_epoch(32)
            .with_learning_rate(0.04)
            .with_dropout(0.0)
            .with_seed(11);
        let gru_out = GruTokenizerTrainer::new(gru_cfg)
            .unwrap()
            .train(&corpus, None)
            .unwrap();

        let mwt = MultiwordSplitterTrainer::new(MultiwordSplitterTrainerConfig::default())
            .unwrap()
            .train(&corpus)
            .unwrap();

        let bytes = pack_tokenizer_udpipe_bytes(
            &TokenizerPackInput::from_gru(gru_out.tokenizer),
            Some(&mwt),
        )
        .unwrap();

        // Reload via TokenizerModel
        let tok_model = TokenizerModel::from_bytes(&bytes).unwrap();
        assert_eq!(tok_model.model_version(), UDPIPE_VERSION_MAX);
        assert!(tok_model.has_tokenizer());
        assert!(tok_model.has_multiword_splitter());
        assert_eq!(tok_model.legacy_sections().num_taggers, Some(0));
        assert_eq!(tok_model.legacy_sections().remaining_bytes, 2);

        // Reload via top-level auto-detecting Model and execute Pipeline
        let model = Model::from_bytes(&bytes).unwrap();
        assert!(!model.is_udpipe2());
        assert!(model.has_tokenizer());

        let pipe = Pipeline::new(
            &model,
            "tokenizer",
            Pipeline::NONE,
            Pipeline::NONE,
            "conllu",
        )
        .unwrap();
        let conllu = pipe.process("del sol. del rio!").unwrap();
        assert!(
            conllu.contains("1-2\tdel\t_\t_\t_\t_\t_\t_\t_\t_\n"),
            "{conllu}"
        );
        assert!(
            conllu.contains("1\tde\t_\t_\t_\t_\t_\t_\t_\t_\n"),
            "{conllu}"
        );
        assert!(
            conllu.contains("2\tel\t_\t_\t_\t_\t_\t_\t_\t_\n"),
            "{conllu}"
        );

        // File round-trip with Generic tokenizer and no MWT (packs empty MWT section cleanly)
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = env::temp_dir().join(format!(
            "udpipe_pack_test_{}_{}.udpipe",
            std::process::id(),
            nanos
        ));
        let gen_input = TokenizerPackInput::from_generic(&GenericTokenizer::new());
        pack_tokenizer_udpipe_file(&path, &gen_input, None).unwrap();
        let reloaded = Model::load(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert!(reloaded.has_tokenizer());
    }
}
