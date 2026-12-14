//! Pure-Rust suffix-array statistical detokenizer (`Detokenizer`).
//!
//! Mirrors UDPipe 1's `src/tokenizer/detokenizer.{h,cpp}`: constructs deterministic
//! byte-level suffix arrays over a lowercased and a category-mapped view of the
//! reference plain text, then scores adjacent surface tokens (respecting multiword
//! tokens) using a six-step backoff heuristic to restore `SpaceAfter=No` in `MISC`.

// DD:DQ-14 — Mark Detokenizer #[non_exhaustive] and implement in pure safe Rust.
// DD:DQ-32 — Implement suffix-array statistical Detokenizer with UdpipeResult validation.
// DD:DQ-34 — Build lowercased/categorized suffix arrays, 6-step backoff scoring, and reject malformed MWT ranges.
// DD:F-1 — Reject malformed multiword token ranges without panicking; deterministic suffix sort.

use udpipe_resf_core::{Sentence, TokenMisc};
use udpipe_resf_infra::unicode::{CategoryMask, category_mask, to_lowercase_char};
use udpipe_resf_infra::{UdpipeError, UdpipeResult};

#[derive(Debug, Clone, Copy)]
enum Mode {
    Lowercase,
    Categorize,
}

#[derive(Debug, Clone, Copy)]
enum SurfaceToken {
    Word(usize),
    Mwt(usize),
}

#[derive(Debug, Clone)]
struct SuffixArray {
    data: Vec<u8>,
    sa: Vec<usize>,
}

impl SuffixArray {
    fn new(data: Vec<u8>) -> Self {
        let mut sa: Vec<usize> = (0..data.len()).collect();
        sa.sort_unstable_by(|&a, &b| data[a..].cmp(&data[b..]));
        Self { data, sa }
    }

    fn count(&self, pattern: &[u8]) -> usize {
        let pat_len = pattern.len();
        let lower = self.sa.partition_point(|&start| {
            let slice = &self.data[start..];
            let cmp_len = slice.len().min(pat_len);
            &slice[..cmp_len] < pattern
        });
        let upper = self.sa.partition_point(|&start| {
            let slice = &self.data[start..];
            let cmp_len = slice.len().min(pat_len);
            &slice[..cmp_len] <= pattern
        });
        upper - lower
    }
}

/// Suffix-array statistical detokenizer restoring `SpaceAfter=No` from reference plain text.
///
/// Immutable and thread-safe (`Send + Sync`) after construction.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Detokenizer {
    sa_lowercased: SuffixArray,
    sa_categorized: SuffixArray,
}

impl Detokenizer {
    /// Builds a [`Detokenizer`] by indexing lowercased and category-mapped suffix arrays
    /// of `plain_text`.
    #[must_use]
    pub fn new(plain_text: &str) -> Self {
        let lowercased = perform_lowercase(plain_text).into_bytes();
        let categorized = perform_categorize(plain_text).into_bytes();
        Self {
            sa_lowercased: SuffixArray::new(lowercased),
            sa_categorized: SuffixArray::new(categorized),
        }
    }

    /// Restores `SpaceAfter=No` annotations on `sentence` using the indexed plain-text statistics.
    ///
    /// Unseen tokens, empty sentences, and empty reference texts succeed with `Ok(())`
    /// while preserving default spacing (`space_after == true`). Malformed, out-of-bounds,
    /// unsorted, or overlapping [`udpipe_resf_core::MultiwordToken`] ranges return
    /// [`UdpipeError::Format`].
    pub fn detokenize(&self, sentence: &mut Sentence) -> UdpipeResult<()> {
        validate_multiword_tokens(sentence)?;

        let mut previous: Option<SurfaceToken> = None;
        let mut word_idx = 1usize;
        let mut mwt_idx = 0usize;

        while word_idx < sentence.words.len() {
            let (current, next_word_idx) = if mwt_idx < sentence.multiword_tokens.len()
                && sentence.multiword_tokens[mwt_idx].id_first == word_idx
            {
                let end_id = sentence.multiword_tokens[mwt_idx].id_last;
                let cur = SurfaceToken::Mwt(mwt_idx);
                mwt_idx += 1;
                (cur, end_id + 1)
            } else {
                (SurfaceToken::Word(word_idx), word_idx + 1)
            };

            if let Some(prev) = previous {
                let prev_form = surface_form(sentence, prev);
                let curr_form = surface_form(sentence, current);

                let mut score = self.difference(prev_form, curr_form, true, Mode::Lowercase);
                if score == 0 && has_letters(prev_form) && has_letters(curr_form) {
                    score = -1;
                }
                if score == 0 && only_digits(prev_form) && only_digits(curr_form) {
                    score = -1;
                }
                if score == 0 {
                    score = self.difference(prev_form, curr_form, false, Mode::Lowercase);
                }
                if score == 0 {
                    score = self.difference(prev_form, curr_form, false, Mode::Categorize);
                }
                if score == 0 {
                    score = self.difference(prev_form, curr_form, true, Mode::Categorize);
                }

                if score > 0 {
                    set_surface_space_after(sentence, prev, false);
                }
            }

            set_surface_space_after(sentence, current, true);
            previous = Some(current);
            word_idx = next_word_idx;
        }

        Ok(())
    }

    fn difference(&self, left: &str, right: &str, separate: bool, mode: Mode) -> i64 {
        let (left_mapped, right_mapped, sa) = match mode {
            Mode::Lowercase => (
                perform_lowercase(left),
                perform_lowercase(right),
                &self.sa_lowercased,
            ),
            Mode::Categorize => (
                perform_categorize(left),
                perform_categorize(right),
                &self.sa_categorized,
            ),
        };

        let pad = if separate { " " } else { "" };
        let mut pattern =
            String::with_capacity(left_mapped.len() + right_mapped.len() + 2 * pad.len() + 1);

        pattern.push_str(pad);
        pattern.push_str(&left_mapped);
        pattern.push_str(&right_mapped);
        pattern.push_str(pad);
        let together = sa.count(pattern.as_bytes());

        pattern.clear();
        pattern.push_str(pad);
        pattern.push_str(&left_mapped);
        pattern.push(' ');
        pattern.push_str(&right_mapped);
        pattern.push_str(pad);
        let apart = sa.count(pattern.as_bytes());

        (together as i64) - (apart as i64)
    }
}

fn validate_multiword_tokens(sentence: &Sentence) -> UdpipeResult<()> {
    let mut prev_last = 0usize;
    for mwt in &sentence.multiword_tokens {
        if mwt.id_first == 0 || mwt.id_first > mwt.id_last || mwt.id_last >= sentence.words.len() {
            return Err(UdpipeError::Format {
                format: "sentence".to_string(),
                line: None,
                message: format!(
                    "multiword token range {}-{} is out of bounds for sentence with {} words",
                    mwt.id_first,
                    mwt.id_last,
                    sentence.words.len().saturating_sub(1)
                ),
            });
        }
        if mwt.id_first <= prev_last {
            return Err(UdpipeError::Format {
                format: "sentence".to_string(),
                line: None,
                message: format!(
                    "multiword token range {}-{} overlaps or is not sorted after {}",
                    mwt.id_first, mwt.id_last, prev_last
                ),
            });
        }
        prev_last = mwt.id_last;
    }
    Ok(())
}

fn surface_form(sentence: &Sentence, token: SurfaceToken) -> &str {
    match token {
        SurfaceToken::Word(idx) => &sentence.words[idx].form,
        SurfaceToken::Mwt(idx) => &sentence.multiword_tokens[idx].form,
    }
}

fn set_surface_space_after(sentence: &mut Sentence, token: SurfaceToken, space_after: bool) {
    match token {
        SurfaceToken::Word(idx) => sentence.words[idx].set_space_after(space_after),
        SurfaceToken::Mwt(idx) => sentence.multiword_tokens[idx].set_space_after(space_after),
    }
}

fn perform_lowercase(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        out.push(to_lowercase_char(ch));
    }
    out
}

fn perform_categorize(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        let cat = category_mask(ch);
        if cat.intersects(CategoryMask::C) {
            out.push('C');
        }
        if cat.intersects(CategoryMask::L) {
            out.push('L');
        }
        if cat.intersects(CategoryMask::M) {
            out.push('M');
        }
        if cat.intersects(CategoryMask::N) {
            out.push('N');
        }
        if cat.intersects(CategoryMask::PC) {
            out.push('c');
        }
        if cat.intersects(CategoryMask::PD) {
            out.push('d');
        }
        if cat.intersects(CategoryMask::PE) {
            out.push('e');
        }
        if cat.intersects(CategoryMask::PF) {
            out.push('f');
        }
        if cat.intersects(CategoryMask::PI) {
            out.push('i');
        }
        if cat.intersects(CategoryMask::PO) {
            out.push('o');
        }
        if cat.intersects(CategoryMask::PS) {
            out.push('s');
        }
        if cat.intersects(CategoryMask::S) {
            out.push('S');
        }
        if cat.intersects(CategoryMask::ZL) {
            out.push('Z');
        }
        if cat.intersects(CategoryMask::ZP) {
            out.push('z');
        }
        if cat.intersects(CategoryMask::ZS) {
            out.push(' ');
        }
    }
    out
}

fn has_letters(word: &str) -> bool {
    word.chars()
        .any(|ch| category_mask(ch).intersects(CategoryMask::L))
}

fn only_digits(word: &str) -> bool {
    word.chars()
        .all(|ch| category_mask(ch).intersects(CategoryMask::N))
}

#[cfg(test)]
mod tests {
    use super::*;
    use udpipe_resf_core::MultiwordToken;

    #[test]
    fn restores_space_after_no_for_punctuation_quotes_and_mwts() {
        let corpus = "Hello, world! (Hello, world!) El libro del autor.\n";
        let detok = Detokenizer::new(corpus);

        let mut sent = Sentence::new();
        for tok in [
            "(", "Hello", ",", "world", "!", ")", "de", "el", "autor", ".",
        ] {
            sent.add_word(tok);
        }
        // Group words 7..=8 ("de", "el") under MWT "del".
        sent.multiword_tokens
            .push(MultiwordToken::new(7, 8, "del", ""));
        // Pre-populate a stale SpaceAfter=No on last word to ensure reset.
        sent.words[10].set_space_after(false);

        detok.detokenize(&mut sent).unwrap();

        assert!(!sent.words[1].space_after()); // "(" attached to "Hello"
        assert!(!sent.words[2].space_after()); // "Hello" attached to ","
        assert!(sent.words[3].space_after()); // "," followed by space
        assert!(!sent.words[4].space_after()); // "world" attached to "!"
        assert!(!sent.words[5].space_after()); // "!" attached to ")"
        assert!(sent.words[6].space_after()); // ")" followed by space
        assert!(sent.multiword_tokens[0].space_after()); // "del" followed by space
        assert!(!sent.words[9].space_after()); // "autor" attached to "."
        assert!(sent.words[10].space_after()); // final "." reset to space_after = true

        // Short corpus where "(Test.)" has 4 letters ("sLLLLo") rather than 5 ("sLLLLL"):
        // matches original C++ detokenizer keeping space after "(" before 5-letter "Hello".
        let short_detok = Detokenizer::new("Hello, world! (Test.) El libro del autor.\n");
        short_detok.detokenize(&mut sent).unwrap();
        assert!(sent.words[1].space_after());
        assert!(!sent.words[2].space_after());
        assert!(!sent.words[9].space_after());
    }

    #[test]
    fn handles_empty_inputs_and_rejects_malformed_mwt_ranges() {
        let detok = Detokenizer::new("");
        let mut empty_sent = Sentence::new();
        detok.detokenize(&mut empty_sent).unwrap();

        let mut sent = Sentence::new();
        sent.add_word("Hello");
        sent.add_word(".");
        detok.detokenize(&mut sent).unwrap();
        assert!(sent.words[1].space_after());
        assert!(sent.words[2].space_after());

        // Out-of-bounds MWT.
        let mut bad1 = Sentence::new();
        bad1.add_word("a");
        bad1.multiword_tokens
            .push(MultiwordToken::new(1, 2, "ab", ""));
        assert!(matches!(
            detok.detokenize(&mut bad1).unwrap_err(),
            UdpipeError::Format { .. }
        ));

        // Overlapping MWTs.
        let mut bad2 = Sentence::new();
        bad2.add_word("a");
        bad2.add_word("b");
        bad2.add_word("c");
        bad2.multiword_tokens
            .push(MultiwordToken::new(1, 2, "ab", ""));
        bad2.multiword_tokens
            .push(MultiwordToken::new(2, 3, "bc", ""));
        assert!(matches!(
            detok.detokenize(&mut bad2).unwrap_err(),
            UdpipeError::Format { .. }
        ));
    }
}
