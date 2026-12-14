//! Pure-Rust generic rule-based tokenizer (`GenericTokenizer`) and shared rule scanner.
//!
//! Mirrors UDPipe 1's `morphodita::generic_tokenizer` (compiled from
//! `generic_tokenizer.rl`) using [`udpipe_resf_infra::unicode::CategoryMask`] and
//! the shared internal URL/email detector with zero external regex crates or unsafe code.

// DD:DQ-14 — Keep GenericTokenizer pure safe Rust with deterministic behavior.
// DD:DQ-30 — Implement udpipe_core::Tokenizer as a stateless Send + Sync struct.
// DD:DQ-31 — Implement GenericTokenizer matching generic_tokenizer.rl versions 1 and 2.
// DD:DQ-34 — Apply DEFAULT_VERSION = 2, url_email_version clamping, and strict TokenizerSection::Generic validation.

use udpipe_resf_core::{InputFormat, Tokenizer};
use udpipe_resf_infra::container::TokenizerSection;
use udpipe_resf_infra::unicode::CategoryMask;
use udpipe_resf_infra::{UdpipeError, UdpipeResult};

use crate::raw::{
    CharInfo, RawTokenizer, TokenSpan, build_char_table, emergency_sentence_split, is_eos,
    is_tokenizer_space, make_span,
};
use crate::url_detector::tokenize_url_email;
use crate::wrapper::{TokenizerInputFormat, TokenizerOptions};

/// Pure-Rust rule-based generic tokenizer (`morphodita::generic_tokenizer`).
///
/// Stateless and thread-safe (`Send + Sync`), implementing [`udpipe_resf_core::Tokenizer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenericTokenizer {
    version: u8,
}

impl GenericTokenizer {
    /// Default tokenizer rule version matching `generic_tokenizer::LATEST = 2`.
    pub const DEFAULT_VERSION: u8 = 2;

    /// Creates a [`GenericTokenizer`] using [`Self::DEFAULT_VERSION`] (`2`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            version: Self::DEFAULT_VERSION,
        }
    }

    /// Creates a [`GenericTokenizer`] with an explicit serialized rule `version`.
    ///
    /// Matches `generic_tokenizer.rl`: `version <= 1` selects URL/email detector v1,
    /// while `version >= 2` selects v2.
    #[must_use]
    pub const fn with_version(version: u8) -> Self {
        Self { version }
    }

    /// Constructs a [`GenericTokenizer`] from a decoded `.udpipe` [`TokenizerSection`].
    ///
    /// Returns [`UdpipeError::Model`] when `section` is not [`TokenizerSection::Generic`].
    pub fn from_section(section: &TokenizerSection) -> UdpipeResult<Self> {
        match section {
            TokenizerSection::Generic { version } => Ok(Self::with_version(*version)),
            other => Err(UdpipeError::Model(format!(
                "expected TokenizerSection::Generic, found {other:?}"
            ))),
        }
    }

    /// Returns the configured rule version byte.
    #[must_use]
    pub const fn version(&self) -> u8 {
        self.version
    }

    /// Instantiates a fresh low-level [`RawTokenizer`] for this configuration.
    #[must_use]
    pub fn new_raw_tokenizer(&self) -> Box<dyn RawTokenizer> {
        Box::new(RuleRawTokenizer::new(
            url_email_version_for(self.version),
            false,
            None,
        ))
    }
}

impl Default for GenericTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Tokenizer for GenericTokenizer {
    fn new_tokenizer(&self, options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
        let parsed = TokenizerOptions::parse(options)?;
        Ok(TokenizerInputFormat::build_input_format(
            self.new_raw_tokenizer(),
            None,
            parsed,
        ))
    }
}

#[inline]
pub(crate) const fn url_email_version_for(rule_version: u8) -> u8 {
    if rule_version <= 1 { 1 } else { 2 }
}

/// Shared pure-Rust Ragel-equivalent scanner backing [`GenericTokenizer`] and [`crate::CzechTokenizer`].
pub(crate) struct RuleRawTokenizer {
    url_email_version: u8,
    allow_comma_decimal: bool,
    abbreviations: Option<&'static [&'static str]>,
    chars: Vec<CharInfo>,
    current: usize,
    eos_buffer: String,
}

impl RuleRawTokenizer {
    pub(crate) fn new(
        url_email_version: u8,
        allow_comma_decimal: bool,
        abbreviations: Option<&'static [&'static str]>,
    ) -> Self {
        Self {
            url_email_version,
            allow_comma_decimal,
            abbreviations,
            chars: build_char_table(""),
            current: 0,
            eos_buffer: String::new(),
        }
    }

    fn consume_urls_and_check_emergency(&mut self, spans: &mut Vec<TokenSpan>) -> bool {
        loop {
            if emergency_sentence_split(&self.chars, spans) {
                return true;
            }
            if !tokenize_url_email(
                self.url_email_version,
                &self.chars,
                &mut self.current,
                spans,
            ) {
                return false;
            }
        }
    }
}

impl RawTokenizer for RuleRawTokenizer {
    fn set_text(&mut self, text: &str) {
        self.chars = build_char_table(text);
        self.current = 0;
    }

    fn next_sentence(&mut self, spans: &mut Vec<TokenSpan>) -> bool {
        spans.clear();
        let n = self.chars.len().saturating_sub(1);
        if self.current >= n {
            return false;
        }

        while tokenize_url_email(
            self.url_email_version,
            &self.chars,
            &mut self.current,
            spans,
        ) {
            if emergency_sentence_split(&self.chars, spans) {
                return true;
            }
        }

        while self.current < n {
            let ts = self.current;
            let info = self.chars[ts];

            if !is_tokenizer_space(info.ch, info.cat) {
                // Rule 2: eos closing* whitespace+ >mark_whitespace opening* (u_Lu | u_Lt)
                if let Some(whitespace_pos) = match_eos_boundary(&self.chars, n, ts) {
                    let eos = is_eos(
                        &self.chars,
                        spans,
                        self.chars[ts].ch,
                        self.abbreviations,
                        &mut self.eos_buffer,
                    );
                    for idx in ts..whitespace_pos {
                        spans.push(make_span(&self.chars, idx, idx + 1));
                    }
                    self.current = whitespace_pos;
                    if eos {
                        return true;
                    }
                    continue;
                }

                // Rule 1: word | number | (any - whitespace)
                let te = match_word_or_number(&self.chars, n, ts, self.allow_comma_decimal);
                spans.push(make_span(&self.chars, ts, te));
                self.current = te;
                if self.consume_urls_and_check_emergency(spans) {
                    return true;
                }
            } else {
                // Rule 3 (`whitespace+ -- eol eol`) vs Rule 4 (`(whitespace* eol -- eol eol) eol`).
                let (te, is_paragraph_break) = scan_whitespace(&self.chars, n, ts);
                self.current = te;
                if is_paragraph_break && !spans.is_empty() {
                    return true;
                }
                if self.consume_urls_and_check_emergency(spans) {
                    return true;
                }
            }
        }

        !spans.is_empty()
    }
}

#[inline]
fn is_eos_char(ch: char) -> bool {
    matches!(ch, '.' | '!' | '?' | '\u{2026}')
}

#[inline]
fn is_closing_char(info: CharInfo) -> bool {
    matches!(info.ch, '"' | '\'' | ';') || info.cat.intersects(CategoryMask::PE | CategoryMask::PF)
}

#[inline]
fn is_opening_char(info: CharInfo) -> bool {
    matches!(info.ch, '"' | '`') || info.cat.intersects(CategoryMask::PS | CategoryMask::PI)
}

/// Matches `eos closing* whitespace+ >mark_whitespace opening* (u_Lu | u_Lt)` and returns
/// `Some(whitespace_pos)` when matched.
fn match_eos_boundary(chars: &[CharInfo], n: usize, ts: usize) -> Option<usize> {
    if !is_eos_char(chars[ts].ch) {
        return None;
    }

    let mut pos = ts + 1;
    while pos < n && is_closing_char(chars[pos]) {
        pos += 1;
    }

    let whitespace_pos = pos;
    while pos < n && is_tokenizer_space(chars[pos].ch, chars[pos].cat) {
        pos += 1;
    }
    if pos == whitespace_pos {
        return None;
    }

    while pos < n && is_opening_char(chars[pos]) {
        pos += 1;
    }

    if pos < n && chars[pos].cat.intersects(CategoryMask::LUT) {
        Some(whitespace_pos)
    } else {
        None
    }
}

/// Matches `word | number | (any - whitespace)` starting at `ts`.
fn match_word_or_number(
    chars: &[CharInfo],
    n: usize,
    ts: usize,
    allow_comma_decimal: bool,
) -> usize {
    let first = chars[ts];
    if first.cat.intersects(CategoryMask::L) {
        let mut te = ts + 1;
        while te < n && chars[te].cat.intersects(CategoryMask::L | CategoryMask::M) {
            te += 1;
        }
        return te;
    }

    if let Some(num_end) = match_number(chars, n, ts, allow_comma_decimal) {
        return num_end;
    }

    ts + 1
}

/// Matches `('-'[unary_minus] | '+'[unary_plus])? u_Nd+ ([.] u_Nd+)? ([eE] [+\-]? u_Nd+)?`
/// (with `[.,]` when `allow_comma_decimal` is `true`).
fn match_number(
    chars: &[CharInfo],
    n: usize,
    ts: usize,
    allow_comma_decimal: bool,
) -> Option<usize> {
    let mut pos = ts;
    match chars[pos].ch {
        '-' => {
            let allowed = ts == 0
                || !chars[ts - 1].cat.intersects(
                    CategoryMask::L | CategoryMask::M | CategoryMask::N | CategoryMask::PD,
                );
            if !allowed {
                return None;
            }
            pos += 1;
        }
        '+' => {
            let allowed = ts == 0
                || (!chars[ts - 1]
                    .cat
                    .intersects(CategoryMask::L | CategoryMask::M | CategoryMask::N)
                    && chars[ts - 1].ch != '+');
            if !allowed {
                return None;
            }
            pos += 1;
        }
        _ => {}
    }

    let digits_start = pos;
    while pos < n && chars[pos].cat.intersects(CategoryMask::ND) {
        pos += 1;
    }
    if pos == digits_start {
        return None;
    }

    // Optional fractional part: `('.' | ',') u_Nd+`
    if pos + 1 < n {
        let sep = chars[pos].ch;
        let is_sep = sep == '.' || (allow_comma_decimal && sep == ',');
        if is_sep && chars[pos + 1].cat.intersects(CategoryMask::ND) {
            pos += 2;
            while pos < n && chars[pos].cat.intersects(CategoryMask::ND) {
                pos += 1;
            }
        }
    }

    // Optional exponent: `[eE] [+\-]? u_Nd+`
    if pos < n && matches!(chars[pos].ch, 'e' | 'E') {
        let mut exp_pos = pos + 1;
        if exp_pos < n && matches!(chars[exp_pos].ch, '+' | '-') {
            exp_pos += 1;
        }
        let exp_digits_start = exp_pos;
        while exp_pos < n && chars[exp_pos].cat.intersects(CategoryMask::ND) {
            exp_pos += 1;
        }
        if exp_pos > exp_digits_start {
            pos = exp_pos;
        }
    }

    Some(pos)
}

/// Consumes one greedy `eol` (`\r\n`, `\n\r`, `\r`, or `\n`) starting at `pos`.
#[inline]
fn consume_eol(chars: &[CharInfo], n: usize, pos: usize) -> Option<usize> {
    if pos >= n {
        return None;
    }
    match chars[pos].ch {
        '\r' => {
            if pos + 1 < n && chars[pos + 1].ch == '\n' {
                Some(pos + 2)
            } else {
                Some(pos + 1)
            }
        }
        '\n' => {
            if pos + 1 < n && chars[pos + 1].ch == '\r' {
                Some(pos + 2)
            } else {
                Some(pos + 1)
            }
        }
        _ => None,
    }
}

/// Resolves Rule 3 (`whitespace+ -- eol eol`) vs Rule 4 (`(whitespace* eol -- eol eol) eol`).
/// Returns `(te, is_paragraph_break)`.
fn scan_whitespace(chars: &[CharInfo], n: usize, ts: usize) -> (usize, bool) {
    let mut pos = ts;
    while pos < n && is_tokenizer_space(chars[pos].ch, chars[pos].cat) {
        if let Some(after_first_eol) = consume_eol(chars, n, pos) {
            if let Some(after_second_eol) = consume_eol(chars, n, after_first_eol) {
                return (after_second_eol, true);
            }
            pos = after_first_eol;
        } else {
            pos += 1;
        }
    }
    (pos, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use udpipe_resf_infra::container::CzechTokenizerLanguage;

    #[test]
    fn tokenizes_sentences_numbers_urls_and_initials() {
        let tok = GenericTokenizer::new();
        let mut reader = tok.new_tokenizer("ranges").unwrap();
        let sents = reader
            .read_sentences(
                "Hello, world! Visit https://example.com/a_(b). J. Smith paid -3.14e+2.\n\nNext paragraph.",
            )
            .unwrap();

        assert_eq!(sents.len(), 4);
        assert_eq!(
            sents[0]
                .real_words()
                .iter()
                .map(|w| w.form.as_str())
                .collect::<Vec<_>>(),
            vec!["Hello", ",", "world", "!"]
        );
        assert_eq!(
            sents[1]
                .real_words()
                .iter()
                .map(|w| w.form.as_str())
                .collect::<Vec<_>>(),
            vec!["Visit", "https://example.com/a_(b)", "."]
        );
        assert_eq!(
            sents[2]
                .real_words()
                .iter()
                .map(|w| w.form.as_str())
                .collect::<Vec<_>>(),
            vec!["J", ".", "Smith", "paid", "-3.14e+2", "."]
        );
        assert_eq!(
            sents[3]
                .real_words()
                .iter()
                .map(|w| w.form.as_str())
                .collect::<Vec<_>>(),
            vec!["Next", "paragraph", "."]
        );
        assert!(sents[3].has_new_par());
    }

    #[test]
    fn constructs_from_section_and_rejects_mismatched_variants() {
        let generic =
            GenericTokenizer::from_section(&TokenizerSection::Generic { version: 1 }).unwrap();
        assert_eq!(generic.version(), 1);

        let err = GenericTokenizer::from_section(&TokenizerSection::Czech {
            language: CzechTokenizerLanguage::Czech,
            version: 2,
        })
        .unwrap_err();
        assert!(matches!(err, UdpipeError::Model(_)));
    }
}
