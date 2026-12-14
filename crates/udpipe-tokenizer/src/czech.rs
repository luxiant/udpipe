//! Pure-Rust Czech and Slovak rule-based tokenizer (`CzechTokenizer`).
//!
//! Mirrors UDPipe 1's `morphodita::czech_tokenizer` (`czech_tokenizer.rl`) with
//! decimal-comma numbers (`[.,]`), the empirical 105-entry Czech and 101-entry Slovak
//! lowercased abbreviation tables, and `merge_hyphenated` disabled (no legacy
//! MorphoDiTa dictionary attached).

// DD:DQ-14 — Keep CzechTokenizer pure safe Rust with deterministic sorted lookup.
// DD:DQ-30 — Implement udpipe_core::Tokenizer as a stateless Send + Sync struct.
// DD:DQ-31 — Implement CzechTokenizer (Czech/Slovak, version 1..=2) with original abbreviations.
// DD:DQ-34 — Keep merge_hyphenated inactive without morpho dictionary and use 105 Czech / 101 Slovak lowercased abbreviations.

use udpipe_resf_core::{InputFormat, Tokenizer};
use udpipe_resf_infra::container::{CzechTokenizerLanguage, TokenizerSection};
use udpipe_resf_infra::{UdpipeError, UdpipeResult};

use crate::generic::{RuleRawTokenizer, url_email_version_for};
use crate::raw::RawTokenizer;
use crate::wrapper::{TokenizerInputFormat, TokenizerOptions};

/// Sorted unique lowercased Czech abbreviations (`czech_tokenizer.rl`, 105 entries).
const ABBREVIATIONS_CZECH: &[&str] = &[
    "adr", "angl", "arch", "bc", "bca", "c", "ces", "cs", "csc", "d", "doc", "dr", "drsc", "eg",
    "ev", "fa", "fr", "fy", "g", "gen", "hod", "ing", "it", "j", "jiz", "již", "judr", "kpt", "kr",
    "m", "mad", "mag", "max", "maď", "mba", "mddr", "mga", "mgr", "min", "miss", "mj", "mjr", "mr",
    "mrs", "ms", "mudr", "mvdr", "napr", "např", "nem", "npor", "něm", "okr", "p", "paeddr",
    "paedr", "ph", "phd", "phdr", "plk", "pls", "pol", "popr", "popř", "por", "pozn", "pplk",
    "ppor", "prof", "pí", "r", "red", "rep", "resp", "rndr", "rsdr", "rus", "s", "sev", "sgt",
    "slov", "srov", "st", "str", "stř", "sv", "tel", "tj", "tr", "tzv", "u", "uh", "ul", "um",
    "vych", "vých", "zap", "zl", "zn", "záp", "ú", "č", "čes", "čs", "ř",
];

/// Sorted unique lowercased Slovak abbreviations (`czech_tokenizer.rl`, 101 entries).
const ABBREVIATIONS_SLOVAK: &[&str] = &[
    "adr", "angl", "arch", "bc", "bca", "c", "ces", "cs", "csc", "d", "doc", "dr", "drsc", "eg",
    "ev", "fa", "fr", "fy", "g", "gen", "hod", "ing", "it", "j", "judr", "juz", "juž", "kpt", "kr",
    "m", "mad", "mag", "max", "maď", "mba", "mddr", "mga", "mgr", "min", "miss", "mj", "mjr", "mr",
    "mrs", "ms", "mudr", "mvdr", "napr", "nem", "npor", "okr", "p", "paeddr", "paedr", "ph", "phd",
    "phdr", "plk", "pls", "pol", "popr", "por", "pozn", "poľ", "pplk", "ppor", "prof", "pí", "r",
    "red", "rep", "resp", "rndr", "rsdr", "rus", "s", "sev", "sgt", "slov", "srov", "st", "str",
    "sv", "tel", "tj", "tr", "tzv", "u", "uh", "ul", "um", "vych", "vých", "zap", "zl", "zn",
    "záp", "ú", "č", "čes", "čs",
];

/// Pure-Rust rule-based Czech and Slovak tokenizer (`morphodita::czech_tokenizer`).
///
/// Operates without a legacy MorphoDiTa dictionary (`merge_hyphenated` inactive)
/// and is stateless and thread-safe (`Send + Sync`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CzechTokenizer {
    language: CzechTokenizerLanguage,
    version: u8,
}

impl CzechTokenizer {
    /// Default tokenizer rule version matching `czech_tokenizer::LATEST = 2`.
    pub const DEFAULT_VERSION: u8 = 2;

    /// Creates a [`CzechTokenizer`] for `language` using [`Self::DEFAULT_VERSION`] (`2`).
    #[must_use]
    pub const fn new(language: CzechTokenizerLanguage) -> Self {
        Self {
            language,
            version: Self::DEFAULT_VERSION,
        }
    }

    /// Creates a [`CzechTokenizer`] with an explicit language and rule `version`.
    ///
    /// `version <= 1` selects URL/email detector v1; `version >= 2` selects v2.
    #[must_use]
    pub const fn with_version(language: CzechTokenizerLanguage, version: u8) -> Self {
        Self { language, version }
    }

    /// Constructs a [`CzechTokenizer`] from a decoded `.udpipe` [`TokenizerSection`].
    ///
    /// Returns [`UdpipeError::Model`] when `section` is not [`TokenizerSection::Czech`].
    pub fn from_section(section: &TokenizerSection) -> UdpipeResult<Self> {
        match section {
            TokenizerSection::Czech { language, version } => {
                Ok(Self::with_version(*language, *version))
            }
            other => Err(UdpipeError::Model(format!(
                "expected TokenizerSection::Czech, found {other:?}"
            ))),
        }
    }

    /// Returns the configured [`CzechTokenizerLanguage`] (`Czech` or `Slovak`).
    #[must_use]
    pub const fn language(&self) -> CzechTokenizerLanguage {
        self.language
    }

    /// Returns the configured rule version byte.
    #[must_use]
    pub const fn version(&self) -> u8 {
        self.version
    }

    /// Instantiates a fresh low-level [`RawTokenizer`] for this configuration.
    #[must_use]
    pub fn new_raw_tokenizer(&self) -> Box<dyn RawTokenizer> {
        let abbrevs = match self.language {
            CzechTokenizerLanguage::Czech => ABBREVIATIONS_CZECH,
            CzechTokenizerLanguage::Slovak => ABBREVIATIONS_SLOVAK,
        };
        Box::new(RuleRawTokenizer::new(
            url_email_version_for(self.version),
            true,
            Some(abbrevs),
        ))
    }
}

impl Tokenizer for CzechTokenizer {
    fn new_tokenizer(&self, options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
        let parsed = TokenizerOptions::parse(options)?;
        Ok(TokenizerInputFormat::build_input_format(
            self.new_raw_tokenizer(),
            None,
            parsed,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abbreviation_tables_are_sorted_and_have_exact_empirical_counts() {
        assert_eq!(ABBREVIATIONS_CZECH.len(), 105);
        assert_eq!(ABBREVIATIONS_SLOVAK.len(), 101);
        assert!(ABBREVIATIONS_CZECH.windows(2).all(|w| w[0] < w[1]));
        assert!(ABBREVIATIONS_SLOVAK.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn handles_czech_slovak_abbreviations_and_decimal_commas() {
        let cz = CzechTokenizer::new(CzechTokenizerLanguage::Czech);
        let mut cz_reader = cz.new_tokenizer("").unwrap();
        let cz_sents = cz_reader
            .read_sentences("Prof. Novák zaplatil 3,14 Kč, např. Brno. Další věta.")
            .unwrap();
        assert_eq!(cz_sents.len(), 2);
        assert_eq!(
            cz_sents[0]
                .real_words()
                .iter()
                .map(|w| w.form.as_str())
                .collect::<Vec<_>>(),
            vec![
                "Prof", ".", "Novák", "zaplatil", "3,14", "Kč", ",", "např", ".", "Brno", "."
            ]
        );

        let sk = CzechTokenizer::new(CzechTokenizerLanguage::Slovak);
        let mut sk_reader = sk.new_tokenizer("").unwrap();
        let sk_sents = sk_reader
            .read_sentences("Poľ. Bratislava. Např. Praha.")
            .unwrap();
        // "poľ" is a Slovak abbreviation (no split), whereas Czech-only "např" splits in Slovak.
        assert_eq!(sk_sents.len(), 3);
        assert_eq!(sk_sents[0].words[1].form, "Poľ");
        assert_eq!(sk_sents[1].words[1].form, "Např");
        assert_eq!(sk_sents[2].words[1].form, "Praha");
    }

    #[test]
    fn constructs_from_section_and_rejects_mismatched_variants() {
        let cz = CzechTokenizer::from_section(&TokenizerSection::Czech {
            language: CzechTokenizerLanguage::Slovak,
            version: 1,
        })
        .unwrap();
        assert_eq!(cz.language(), CzechTokenizerLanguage::Slovak);
        assert_eq!(cz.version(), 1);

        let err =
            CzechTokenizer::from_section(&TokenizerSection::Generic { version: 2 }).unwrap_err();
        assert!(matches!(err, UdpipeError::Model(_)));
    }
}
