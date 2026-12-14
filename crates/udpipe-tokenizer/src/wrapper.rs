//! High-level streaming tokenizer wrapper converting raw spans into CoNLL-U sentences.
//!
//! Reproduces UDPipe 1's `morphodita_tokenizer_wrapper`: leading and trailing space
//! accumulation across `set_text` calls, Unicode scalar `TokenRange` offsets,
//! internal whitespace normalization, `SpacesBefore`/`SpacesInToken`/`SpacesAfter`/
//! `SpaceAfter=No`/`TokenRange` `MISC` formatting, optional multiword expansion,
//! and `# newdoc`/`# newpar`/`# sent_id`/`# text` sentence comments.

// DD:DQ-14 — Mark TokenizerOptions #[non_exhaustive] for forward compatibility.
// DD:DQ-30 — Implement TokenizerOptions and TokenizerInputFormat implementing udpipe_core::InputFormat.
// DD:DQ-34 — Enforce 3-flag TokenizerOptions, presegmented wrapping, MISC ordering, and UdpipeResult MultiwordExpander hook.
// DD:term:raw-tokenizer — Wrap any RawTokenizer into a full CoNLL-U InputFormat stream.
// DD:F-1 — Reject unknown tokenizer options explicitly without silent fallback.

use std::sync::Arc;

use udpipe_resf_core::{
    InputFormat, Sentence, TokenMisc, Word,
    input_format::{
        GENERIC_TOKENIZER_NORMALIZED_SPACES, GENERIC_TOKENIZER_PRESEGMENTED,
        GENERIC_TOKENIZER_RANGES,
    },
    new_presegmented_tokenizer,
};
use udpipe_resf_infra::unicode::category_mask;
use udpipe_resf_infra::{NamedValues, UdpipeError, UdpipeResult};

use crate::raw::{MultiwordExpander, RawTokenizer, TokenSpan, is_tokenizer_space};

/// Parsed options for UDPipe tokenizers (`normalized_spaces`, `presegmented`, `ranges`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenizerOptions {
    /// Emit only `SpaceAfter=No` instead of lossless `SpacesBefore`/`SpacesAfter`/`SpacesInToken`.
    pub normalized_spaces: bool,
    /// Treat each non-empty input line as a single presegmented sentence.
    pub presegmented: bool,
    /// Emit Unicode scalar `TokenRange=<start>:<end>` attributes in `MISC`.
    pub ranges: bool,
}

impl TokenizerOptions {
    /// Creates default tokenizer options with all flags disabled.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            normalized_spaces: false,
            presegmented: false,
            ranges: false,
        }
    }

    /// Parses a semicolon-separated UDPipe tokenizer option string via [`NamedValues`].
    ///
    /// Accepts only `"normalized_spaces"`, `"presegmented"`, and `"ranges"`.
    /// Any unknown option key (including legacy `"joint_with_parsing"`) returns
    /// [`UdpipeError::InvalidOption`].
    pub fn parse(options: &str) -> UdpipeResult<Self> {
        let parsed = NamedValues::parse(options)?;
        let mut opts = Self::new();

        for (key, _) in parsed.iter() {
            match key {
                GENERIC_TOKENIZER_NORMALIZED_SPACES => opts.normalized_spaces = true,
                GENERIC_TOKENIZER_PRESEGMENTED => opts.presegmented = true,
                GENERIC_TOKENIZER_RANGES => opts.ranges = true,
                other => {
                    return Err(UdpipeError::InvalidOption(format!(
                        "unknown tokenizer option '{other}'"
                    )));
                }
            }
        }

        Ok(opts)
    }
}

/// High-level streaming [`InputFormat`] wrapping a [`RawTokenizer`] and optional
/// [`MultiwordExpander`].
pub struct TokenizerInputFormat {
    tokenizer: Box<dyn RawTokenizer>,
    splitter: Option<Arc<dyn MultiwordExpander>>,
    normalized_spaces: bool,
    token_ranges: bool,

    new_document: bool,
    document_id: String,
    preceding_newlines: usize,
    sentence_id: usize,

    text: String,
    text_pos: usize,
    unicode_offset: usize,
    text_unicode_length: usize,
    saved_spaces: String,
    spans: Vec<TokenSpan>,
}

impl TokenizerInputFormat {
    /// Creates a new [`TokenizerInputFormat`] without a multiword expander.
    #[must_use]
    pub fn new(tokenizer: Box<dyn RawTokenizer>, options: TokenizerOptions) -> Self {
        Self::with_splitter(tokenizer, None, options)
    }

    /// Creates a new [`TokenizerInputFormat`] with an optional [`MultiwordExpander`].
    #[must_use]
    pub fn with_splitter(
        tokenizer: Box<dyn RawTokenizer>,
        splitter: Option<Arc<dyn MultiwordExpander>>,
        options: TokenizerOptions,
    ) -> Self {
        Self {
            tokenizer,
            splitter,
            normalized_spaces: options.normalized_spaces,
            token_ranges: options.ranges,
            new_document: true,
            document_id: String::new(),
            preceding_newlines: 2,
            sentence_id: 1,
            text: String::new(),
            text_pos: 0,
            unicode_offset: 0,
            text_unicode_length: 0,
            saved_spaces: String::new(),
            spans: Vec::new(),
        }
    }

    /// Builds a boxed [`InputFormat`], wrapping with [`new_presegmented_tokenizer`]
    /// when `options.presegmented` is `true`.
    #[must_use]
    pub fn build_input_format(
        tokenizer: Box<dyn RawTokenizer>,
        splitter: Option<Arc<dyn MultiwordExpander>>,
        options: TokenizerOptions,
    ) -> Box<dyn InputFormat> {
        let wrapped: Box<dyn InputFormat> =
            Box::new(Self::with_splitter(tokenizer, splitter, options));
        if options.presegmented {
            new_presegmented_tokenizer(wrapped)
        } else {
            wrapped
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct TrimmedToken {
    byte_start: usize,
    byte_end: usize,
    char_start: usize,
    char_end: usize,
}

impl InputFormat for TokenizerInputFormat {
    fn reset_document(&mut self, id: Option<&str>) {
        self.new_document = true;
        self.document_id.clear();
        if let Some(doc_id) = id {
            self.document_id.push_str(doc_id);
        }
        self.preceding_newlines = 2;
        self.sentence_id = 1;
        self.set_text("");
        self.unicode_offset = 0;
        self.text_unicode_length = 0;
        self.saved_spaces.clear();
    }

    fn set_text(&mut self, input: &str) {
        let mut lead_bytes = 0usize;
        for (byte_idx, ch) in input.char_indices() {
            if is_tokenizer_space(ch, category_mask(ch)) {
                lead_bytes = byte_idx + ch.len_utf8();
                self.unicode_offset += 1;
            } else {
                break;
            }
        }
        self.saved_spaces.push_str(&input[..lead_bytes]);

        let remainder = &input[lead_bytes..];
        self.unicode_offset += self.text_unicode_length;
        self.text_unicode_length = remainder.chars().count();

        self.text.clear();
        self.text.push_str(remainder);
        self.text_pos = 0;
        self.tokenizer.set_text(&self.text);
    }

    fn next_sentence(&mut self, sentence: &mut Sentence) -> UdpipeResult<bool> {
        sentence.clear();

        loop {
            self.spans.clear();
            if !self.tokenizer.next_sentence(&mut self.spans) {
                if self.text_pos < self.text.len() {
                    self.saved_spaces.push_str(&self.text[self.text_pos..]);
                    self.text_pos = self.text.len();
                }
                return Ok(false);
            }

            let bytes = self.text.as_bytes();
            let mut trimmed = Vec::with_capacity(self.spans.len());
            for &span in &self.spans {
                let mut start = span.byte_start;
                let mut end = span.byte_end();
                while start < end && is_ascii_trim_space(bytes[start]) {
                    start += 1;
                }
                while end > start && is_ascii_trim_space(bytes[end - 1]) {
                    end -= 1;
                }
                if start < end {
                    trimmed.push(TrimmedToken {
                        byte_start: start,
                        byte_end: end,
                        char_start: span.char_start,
                        char_end: span.char_end(),
                    });
                }
            }

            if trimmed.is_empty() {
                continue;
            }

            let mut following_newlines = 0usize;
            for (idx, tok_info) in trimmed.iter().enumerate() {
                let raw_form = &self.text[tok_info.byte_start..tok_info.byte_end];
                let norm_form = normalize_internal_spaces(raw_form);
                let mut misc_holder = Word::new(0, String::new());

                if idx == 0 {
                    if tok_info.byte_start > self.text_pos {
                        self.saved_spaces
                            .push_str(&self.text[self.text_pos..tok_info.byte_start]);
                    }
                    self.preceding_newlines +=
                        self.saved_spaces.bytes().filter(|&b| b == b'\n').count();
                }
                if !self.normalized_spaces {
                    misc_holder.set_spaces_before(if idx == 0 { &self.saved_spaces } else { "" });
                }
                self.saved_spaces.clear();

                let is_last = idx + 1 == trimmed.len();
                if is_last {
                    self.text_pos = tok_info.byte_end;
                    let trailing_slice = &self.text[self.text_pos..];
                    let mut consumed = 0usize;
                    for (rel_idx, ch) in trailing_slice.char_indices() {
                        if is_tokenizer_space(ch, category_mask(ch)) {
                            consumed = rel_idx + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    let trailing_spaces = &trailing_slice[..consumed];
                    self.saved_spaces.push_str(trailing_spaces);
                    self.text_pos += consumed;
                    following_newlines += self.saved_spaces.bytes().filter(|&b| b == b'\n').count();
                }

                if self.normalized_spaces {
                    let has_space_after = if is_last {
                        !self.saved_spaces.is_empty()
                    } else {
                        trimmed[idx + 1].byte_start > tok_info.byte_end
                    };
                    misc_holder.set_space_after(has_space_after);
                } else {
                    misc_holder.set_spaces_in_token(if norm_form.len() != raw_form.len() {
                        raw_form
                    } else {
                        ""
                    });
                    let after = if is_last {
                        self.saved_spaces.as_str()
                    } else {
                        &self.text[tok_info.byte_end..trimmed[idx + 1].byte_start]
                    };
                    misc_holder.set_spaces_after(after);
                }
                self.saved_spaces.clear();

                if self.token_ranges {
                    misc_holder.set_token_range(Some((
                        self.unicode_offset + tok_info.char_start,
                        self.unicode_offset + tok_info.char_end,
                    )));
                }

                if let Some(splitter) = &self.splitter {
                    splitter.append_token(&norm_form, &misc_holder.misc, sentence)?;
                } else {
                    sentence.add_word(norm_form).misc = misc_holder.misc;
                }
            }

            if self.new_document {
                let doc_id = if self.document_id.is_empty() {
                    None
                } else {
                    Some(self.document_id.as_str())
                };
                sentence.set_new_doc(true, doc_id);
                self.new_document = false;
            }

            if self.preceding_newlines >= 2 {
                sentence.set_new_par(true, None);
            }
            self.preceding_newlines = following_newlines;

            let sid = self.sentence_id.to_string();
            sentence.set_sent_id(Some(&sid));
            self.sentence_id += 1;

            sentence.comments.push(build_text_comment(sentence));
            return Ok(true);
        }
    }
}

#[inline]
fn is_ascii_trim_space(b: u8) -> bool {
    matches!(b, b' ' | b'\r' | b'\n' | b'\t')
}

fn normalize_internal_spaces(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        let mapped = if matches!(ch, '\r' | '\n' | '\t') {
            ' '
        } else {
            ch
        };
        if mapped != ' ' || !out.ends_with(' ') {
            out.push(mapped);
        }
    }
    out
}

fn build_text_comment(sentence: &Sentence) -> String {
    let mut comment = String::from("# text = ");
    let mut word_idx = 1usize;
    let mut mwt_idx = 0usize;
    while word_idx < sentence.words.len() {
        if mwt_idx < sentence.multiword_tokens.len()
            && sentence.multiword_tokens[mwt_idx].id_first == word_idx
        {
            let mwt = &sentence.multiword_tokens[mwt_idx];
            comment.push_str(&mwt.form);
            let end_id = mwt.id_last;
            if end_id + 1 < sentence.words.len() && mwt.space_after() {
                comment.push(' ');
            }
            word_idx = end_id + 1;
            mwt_idx += 1;
        } else {
            let word = &sentence.words[word_idx];
            comment.push_str(&word.form);
            if word_idx + 1 < sentence.words.len() && word.space_after() {
                comment.push(' ');
            }
            word_idx += 1;
        }
    }
    comment
}

#[cfg(test)]
mod tests {
    use super::*;
    use udpipe_resf_core::MultiwordToken;

    struct WhitespaceSplitRaw {
        text: String,
        sentences: Vec<Vec<TokenSpan>>,
        idx: usize,
    }

    impl WhitespaceSplitRaw {
        fn new() -> Self {
            Self {
                text: String::new(),
                sentences: Vec::new(),
                idx: 0,
            }
        }
    }

    impl RawTokenizer for WhitespaceSplitRaw {
        fn set_text(&mut self, text: &str) {
            self.text = text.to_string();
            self.sentences.clear();
            self.idx = 0;

            let mut char_pos = 0usize;
            let mut cur_sent = Vec::new();
            let mut tok_start: Option<(usize, usize)> = None;

            for (byte_pos, ch) in text.char_indices() {
                if ch == '\n' {
                    if let Some((bs, cs)) = tok_start.take() {
                        cur_sent.push(TokenSpan::new(bs, byte_pos - bs, cs, char_pos - cs));
                    }
                    if !cur_sent.is_empty() {
                        self.sentences.push(std::mem::take(&mut cur_sent));
                    }
                } else if ch == ' ' {
                    if let Some((bs, cs)) = tok_start.take() {
                        cur_sent.push(TokenSpan::new(bs, byte_pos - bs, cs, char_pos - cs));
                    }
                } else if tok_start.is_none() {
                    tok_start = Some((byte_pos, char_pos));
                }
                char_pos += 1;
            }
            if let Some((bs, cs)) = tok_start {
                cur_sent.push(TokenSpan::new(bs, text.len() - bs, cs, char_pos - cs));
            }
            if !cur_sent.is_empty() {
                self.sentences.push(cur_sent);
            }
        }

        fn next_sentence(&mut self, spans: &mut Vec<TokenSpan>) -> bool {
            spans.clear();
            if self.idx < self.sentences.len() {
                spans.extend_from_slice(&self.sentences[self.idx]);
                self.idx += 1;
                true
            } else {
                false
            }
        }
    }

    struct MockMwtExpander;

    impl MultiwordExpander for MockMwtExpander {
        fn append_token(
            &self,
            form: &str,
            misc: &str,
            sentence: &mut Sentence,
        ) -> UdpipeResult<()> {
            if form == "del" {
                let first = sentence.words.len();
                sentence.add_word("de");
                sentence.add_word("el");
                sentence
                    .multiword_tokens
                    .push(MultiwordToken::new(first, first + 1, form, misc));
            } else {
                sentence.add_word(form).misc = misc.to_string();
            }
            Ok(())
        }
    }

    #[test]
    fn parses_valid_options_and_rejects_unknown_keys() {
        let empty = TokenizerOptions::parse("").unwrap();
        assert!(!empty.normalized_spaces && !empty.presegmented && !empty.ranges);

        let all = TokenizerOptions::parse("normalized_spaces;ranges;presegmented").unwrap();
        assert!(all.normalized_spaces && all.presegmented && all.ranges);

        let err = TokenizerOptions::parse("joint_with_parsing").unwrap_err();
        assert!(matches!(err, UdpipeError::InvalidOption(_)));

        let err2 = TokenizerOptions::parse("ranges;unknown_flag=1").unwrap_err();
        assert!(matches!(err2, UdpipeError::InvalidOption(_)));
    }

    #[test]
    fn tracks_spaces_paragraphs_ranges_and_multibyte_offsets() {
        let opts = TokenizerOptions::parse("ranges").unwrap();
        let mut fmt = TokenizerInputFormat::new(Box::new(WhitespaceSplitRaw::new()), opts);
        fmt.reset_document(Some("doc1"));

        let sents = fmt.read_sentences("  한글  😀\n\nPříliš\n").unwrap();
        assert_eq!(sents.len(), 2);

        assert_eq!(sents[0].new_doc(), Some("doc1"));
        assert!(sents[0].has_new_par());
        assert_eq!(sents[0].sent_id(), Some("1"));
        assert_eq!(sents[0].text(), Some("한글 😀"));
        assert_eq!(
            sents[0].words[1].misc,
            "SpacesBefore=\\s\\s|SpacesAfter=\\s\\s|TokenRange=2:4"
        );
        assert_eq!(sents[0].words[2].misc, "SpacesAfter=\\n\\n|TokenRange=6:7");

        assert_eq!(sents[1].new_doc(), None);
        assert!(sents[1].has_new_par());
        assert_eq!(sents[1].sent_id(), Some("2"));
        assert_eq!(sents[1].text(), Some("Příliš"));
        assert_eq!(sents[1].words[1].misc, "SpacesAfter=\\n|TokenRange=9:15");
    }

    #[test]
    fn supports_normalized_spaces_and_multiword_hook() {
        let opts = TokenizerOptions::parse("normalized_spaces;ranges").unwrap();
        let mut fmt = TokenizerInputFormat::with_splitter(
            Box::new(WhitespaceSplitRaw::new()),
            Some(Arc::new(MockMwtExpander)),
            opts,
        );
        fmt.reset_document(None);

        let sents = fmt.read_sentences("  del sol").unwrap();
        assert_eq!(sents.len(), 1);
        assert_eq!(sents[0].multiword_tokens.len(), 1);
        assert_eq!(sents[0].multiword_tokens[0].id_first, 1);
        assert_eq!(sents[0].multiword_tokens[0].id_last, 2);
        assert_eq!(sents[0].multiword_tokens[0].misc, "TokenRange=2:5");
        assert_eq!(sents[0].words[1].form, "de");
        assert_eq!(sents[0].words[1].misc, "");
        assert_eq!(sents[0].words[2].form, "el");
        assert_eq!(sents[0].words[3].form, "sol");
        assert_eq!(sents[0].words[3].misc, "SpaceAfter=No|TokenRange=6:9");
        assert_eq!(sents[0].text(), Some("del sol"));
    }

    #[test]
    fn accumulates_unicode_offsets_across_multiple_set_text_calls() {
        let opts = TokenizerOptions::parse("ranges").unwrap();
        let mut fmt = TokenizerInputFormat::new(Box::new(WhitespaceSplitRaw::new()), opts);
        fmt.reset_document(None);

        let s1 = fmt.read_sentences("Hi ").unwrap();
        let s2 = fmt.read_sentences("  Bye").unwrap();
        assert_eq!(s1[0].words[1].token_range(), Some((0, 2)));
        assert_eq!(s2[0].words[1].token_range(), Some((5, 8)));
        assert_eq!(s2[0].words[1].spaces_before(), "  ");
    }
}
