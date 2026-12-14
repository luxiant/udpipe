//! Low-level raw tokenization contract and shared Unicode tokenization utilities.
//!
//! Defines [`TokenSpan`], [`RawTokenizer`], and the optional [`MultiwordExpander`]
//! post-processing hook shared by rule-based tokenizers (`GenericTokenizer`,
//! `CzechTokenizer`) and the neural GRU tokenizer (`GruTokenizer`).

// DD:DQ-14 — Keep public traits and types free of external crate dependencies.
// DD:DQ-30 — Define RawTokenizer low-level span contract and MultiwordExpander hook boundary.
// DD:term:raw-tokenizer — Establish RawTokenizer boundary between low-level scanners and TokenizerInputFormat.
// DD:F-1 — Propagate multiword expansion errors explicitly via UdpipeResult without panics.

use udpipe_resf_core::Sentence;
use udpipe_resf_infra::UdpipeResult;
use udpipe_resf_infra::unicode::{CategoryMask, category_mask, to_lowercase_char};

/// Hard token-count threshold for emergency sentence splitting (`unicode_tokenizer.cpp`).
pub(crate) const EMERGENCY_SPLIT_HARD_LIMIT: usize = 500;
/// Token-count threshold for emergency splitting after any punctuation (`unicode::P`).
pub(crate) const EMERGENCY_SPLIT_PUNCT_LIMIT: usize = 450;
/// Token-count threshold for emergency splitting after other punctuation (`unicode::Po`).
pub(crate) const EMERGENCY_SPLIT_OTHER_PUNCT_LIMIT: usize = 400;

/// Byte and Unicode scalar span of a single raw token within the current text buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenSpan {
    /// Start offset in UTF-8 bytes within the tokenizer's current text slice.
    pub byte_start: usize,
    /// Length in UTF-8 bytes.
    pub byte_len: usize,
    /// Start offset in Unicode scalar values within the tokenizer's current text slice.
    pub char_start: usize,
    /// Length in Unicode scalar values.
    pub char_len: usize,
}

impl TokenSpan {
    /// Creates a new [`TokenSpan`] with explicit byte and Unicode scalar ranges.
    #[must_use]
    pub const fn new(
        byte_start: usize,
        byte_len: usize,
        char_start: usize,
        char_len: usize,
    ) -> Self {
        Self {
            byte_start,
            byte_len,
            char_start,
            char_len,
        }
    }

    /// Returns the exclusive end offset in UTF-8 bytes.
    #[must_use]
    pub const fn byte_end(self) -> usize {
        self.byte_start + self.byte_len
    }

    /// Returns the exclusive end offset in Unicode scalar values.
    #[must_use]
    pub const fn char_end(self) -> usize {
        self.char_start + self.char_len
    }

    /// Extracts the token substring from `text`, returning `None` if out of bounds
    /// or not on UTF-8 character boundaries.
    #[must_use]
    pub fn slice(self, text: &str) -> Option<&str> {
        text.get(self.byte_start..self.byte_end())
    }
}

/// Low-level streaming tokenizer interface producing sentence-grouped [`TokenSpan`]s.
///
/// Mirrors `morphodita::tokenizer` while carrying both UTF-8 byte spans and
/// Unicode scalar offsets so [`crate::TokenizerInputFormat`] can emit `MISC`
/// spacing and `TokenRange` attributes without rescanning UTF-8.
pub trait RawTokenizer: Send {
    /// Loads a new text buffer to be tokenized by subsequent [`Self::next_sentence`] calls.
    fn set_text(&mut self, text: &str);

    /// Populates `spans` with the tokens of the next sentence.
    ///
    /// Clears `spans` before writing. Returns `true` when at least one token was
    /// produced, or `false` when the current buffer is exhausted.
    fn next_sentence(&mut self, spans: &mut Vec<TokenSpan>) -> bool;
}

/// Optional thread-safe multiword token expansion hook invoked by [`crate::TokenizerInputFormat`].
///
/// Matches UDPipe 1's `multiword_splitter::append_token(token, misc, sentence)`
/// while returning [`UdpipeResult<()>`] to uphold strict error propagation.
pub trait MultiwordExpander: Send + Sync {
    /// Appends a tokenized surface form and its computed `MISC` string to `sentence`,
    /// expanding it into a [`udpipe_resf_core::MultiwordToken`] and constituent words when applicable.
    fn append_token(&self, form: &str, misc: &str, sentence: &mut Sentence) -> UdpipeResult<()>;
}

/// Pre-decoded Unicode scalar metadata used internally by rule and neural tokenizers.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CharInfo {
    pub(crate) ch: char,
    pub(crate) cat: CategoryMask,
    pub(crate) byte_offset: usize,
}

/// Decodes a UTF-8 string into a [`CharInfo`] table with a trailing NUL sentinel
/// whose `byte_offset` equals `text.len()`.
pub(crate) fn build_char_table(text: &str) -> Vec<CharInfo> {
    let mut chars = Vec::with_capacity(text.len().min(4096) + 1);
    for (byte_offset, ch) in text.char_indices() {
        chars.push(CharInfo {
            ch,
            cat: category_mask(ch),
            byte_offset,
        });
    }
    chars.push(CharInfo {
        ch: '\0',
        cat: CategoryMask::EMPTY,
        byte_offset: text.len(),
    });
    chars
}

/// Returns `true` if `ch` is treated as whitespace by UDPipe's tokenizer wrapper and scanners.
#[inline]
pub(crate) fn is_tokenizer_space(ch: char, cat: CategoryMask) -> bool {
    cat.intersects(CategoryMask::ZS) || matches!(ch, '\r' | '\n' | '\t')
}

/// Constructs a [`TokenSpan`] covering character indices `start..end` in `chars`.
#[inline]
pub(crate) fn make_span(chars: &[CharInfo], start: usize, end: usize) -> TokenSpan {
    let byte_start = chars[start].byte_offset;
    let byte_end = chars[end].byte_offset;
    TokenSpan::new(byte_start, byte_end - byte_start, start, end - start)
}

/// Checks UDPipe's emergency sentence splitting thresholds (`unicode_tokenizer::emergency_sentence_split`).
pub(crate) fn emergency_sentence_split(chars: &[CharInfo], spans: &[TokenSpan]) -> bool {
    let Some(last) = spans.last() else {
        return false;
    };
    let last_cat = chars[last.char_start].cat;
    spans.len() >= EMERGENCY_SPLIT_HARD_LIMIT
        || (spans.len() >= EMERGENCY_SPLIT_PUNCT_LIMIT && last_cat.intersects(CategoryMask::P))
        || (spans.len() >= EMERGENCY_SPLIT_OTHER_PUNCT_LIMIT
            && last_cat.intersects(CategoryMask::PO))
}

/// Evaluates whether `eos_char` closes the current sentence (`unicode_tokenizer::is_eos`).
///
/// `abbreviations`, when provided, must be sorted in ascending lexicographical order
/// of `unilib`-lowercased UTF-8 strings.
pub(crate) fn is_eos(
    chars: &[CharInfo],
    spans: &[TokenSpan],
    eos_char: char,
    abbreviations: Option<&[&str]>,
    eos_buffer: &mut String,
) -> bool {
    if eos_char == '.'
        && let Some(last) = spans.last()
    {
        if last.char_len == 1 && chars[last.char_start].cat.intersects(CategoryMask::LUT) {
            return false;
        }
        if let Some(abbrevs) = abbreviations {
            eos_buffer.clear();
            for info in &chars[last.char_start..last.char_end()] {
                eos_buffer.push(to_lowercase_char(info.ch));
            }
            if abbrevs.binary_search(&eos_buffer.as_str()).is_ok() {
                return false;
            }
        }
    }
    true
}
