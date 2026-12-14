//! Streaming input formats for CoNLL-U, horizontal, vertical, and presegmented inputs.
//!
//! Preserves UDPipe 1's streaming lifecycle (`reset_document`, `set_text`,
//! `next_sentence`) alongside Rust convenience helpers (`read_sentences`,
//! `split_immediate_blocks`) and explicit line-numbered
//! [`udpipe_resf_infra::UdpipeError::Format`] reporting.

// DD:DQ-6 — Maintain ufal.udpipe InputFormat lifecycle and factory conventions in idiomatic Rust.
// DD:DQ-21 — Implement CoNLL-U (v1/v2), horizontal, vertical, and presegmented input formats.
// DD:F-1 — Reject malformed CoNLL-U rows and unknown option keys explicitly without silent fallback.

use udpipe_resf_infra::{NamedValues, UdpipeError, UdpipeResult};

use crate::sentence::{EmptyNode, MultiwordToken, Sentence, TokenMisc};

/// CoNLL-U version 1 option flag (`"v1"`).
pub const CONLLU_V1: &str = "v1";
/// CoNLL-U version 2 option flag (`"v2"`).
pub const CONLLU_V2: &str = "v2";
/// Generic tokenizer normalized spaces option flag (`"normalized_spaces"`).
pub const GENERIC_TOKENIZER_NORMALIZED_SPACES: &str = "normalized_spaces";
/// Generic tokenizer presegmented option flag (`"presegmented"`).
pub const GENERIC_TOKENIZER_PRESEGMENTED: &str = "presegmented";
/// Generic tokenizer token ranges option flag (`"ranges"`).
pub const GENERIC_TOKENIZER_RANGES: &str = "ranges";

const CONLLU_COLUMNS: [&str; 10] = [
    "ID", "FORM", "LEMMA", "UPOS", "XPOS", "FEATS", "HEAD", "DEPREL", "DEPS", "MISC",
];

// DD:DQ-90 — Document InputFormat trait contract and runnable CoNLL-U streaming example.
/// Reads sentences incrementally from a text buffer or token stream.
///
/// Corresponds to `ufal.udpipe.InputFormat`. Implementations are [`Send`] and hold
/// per-document streaming state reset via [`InputFormat::reset_document`].
///
/// # Examples
///
/// ```rust
/// use udpipe_resf_core::new_input_format;
///
/// # fn main() -> udpipe_resf_infra::UdpipeResult<()> {
/// let mut reader = new_input_format("conllu")?;
/// let sentences = reader.read_sentences("1\tHello\thello\tINTJ\t_\t_\t0\troot\t_\t_\n\n")?;
/// assert_eq!(sentences.len(), 1);
/// assert_eq!(sentences[0].words[1].form, "Hello");
/// # Ok(())
/// # }
/// ```
pub trait InputFormat: Send {
    /// Resets document-level counters and sets the optional document identifier.
    fn reset_document(&mut self, id: Option<&str>);

    /// Loads a new text buffer to be parsed by subsequent [`Self::next_sentence`] calls.
    fn set_text(&mut self, text: &str);

    /// Parses the next sentence into `sentence`.
    ///
    /// Returns `Ok(true)` when a sentence was produced, `Ok(false)` at end of input,
    /// or an explicit [`UdpipeError::Format`] on malformed input.
    fn next_sentence(&mut self, sentence: &mut Sentence) -> UdpipeResult<bool>;

    /// Splits input text into immediate-mode blocks matching this format's boundary semantics.
    ///
    /// Defaults to blank-line paragraph splitting (`\n\n` / `\r\n\r\n`). Line-oriented
    /// formats (`horizontal`, `presegmented`) override this to split by single lines.
    fn split_immediate_blocks<'a>(&self, text: &'a str) -> Vec<&'a str> {
        split_paragraph_blocks(text)
    }

    /// Reads all remaining sentences from `text` into a vector.
    ///
    /// # Errors
    ///
    /// Returns [`UdpipeError::Format`] if `text` contains malformed input for this format.
    fn read_sentences(&mut self, text: &str) -> UdpipeResult<Vec<Sentence>> {
        self.set_text(text);
        let mut sentences = Vec::new();
        loop {
            let mut sentence = Sentence::new();
            if !self.next_sentence(&mut sentence)? {
                break;
            }
            sentences.push(sentence);
        }
        Ok(sentences)
    }
}

// DD:DQ-24 — Route generic_tokenizer to UdpipeError::Model, reject unknown formats/options, and preserve FORM/LEMMA underscores.
// DD:DQ-90 — Document Layer 2 new_input_format contract, error variants, and Layer 3 boundary.
/// Creates a streaming [`InputFormat`] from a Layer 2 format specification string.
///
/// # Arguments
///
/// * `name` — Format identifier (`"conllu"`, `"horizontal"`, or `"vertical"`), optionally
///   followed by `=<named_values>` (for example `"conllu=v1"` or `"conllu=v2"`).
///
/// # Errors
///
/// * Returns [`UdpipeError::Model`] when `name` specifies `"generic_tokenizer"`, because
///   rule and neural tokenizers live in `udpipe-resf-tokenizer` (use
///   `udpipe_resf::new_input_format` or `udpipe_resf_tokenizer::new_input_format` instead).
/// * Returns [`UdpipeError::InvalidOption`] if the format name (such as `"plaintext"`) or
///   any option key is unknown or malformed.
///
/// # Examples
///
/// ```rust
/// use udpipe_resf_core::new_input_format;
///
/// # fn main() -> udpipe_resf_infra::UdpipeResult<()> {
/// let mut reader = new_input_format("horizontal")?;
/// let sentences = reader.read_sentences("Hello world\n")?;
/// assert_eq!(sentences[0].real_words().len(), 2);
/// # Ok(())
/// # }
/// ```
pub fn new_input_format(name: &str) -> UdpipeResult<Box<dyn InputFormat>> {
    let (format_name, options) = match name.split_once('=') {
        Some((fmt, opts)) => (fmt, opts),
        None => (name, ""),
    };

    match format_name {
        "conllu" => new_conllu_input_format(options),
        "horizontal" => new_horizontal_input_format(options),
        "vertical" => new_vertical_input_format(options),
        "generic_tokenizer" => Err(UdpipeError::Model(
            "input format 'generic_tokenizer' requires the udpipe-resf-tokenizer crate or a model-backed tokenizer"
                .to_string(),
        )),
        other => Err(UdpipeError::InvalidOption(format!(
            "unknown input format '{other}'"
        ))),
    }
}

/// Creates a CoNLL-U [`InputFormat`] accepting optional `v1` or `v2` flags (default `v2`).
pub fn new_conllu_input_format(options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
    let parsed = NamedValues::parse(options)?;
    validate_allowed_keys(&parsed, &[CONLLU_V1, CONLLU_V2], "conllu input format")?;

    let mut version = 2u8;
    if parsed.contains_key(CONLLU_V1) {
        version = 1;
    }
    if parsed.contains_key(CONLLU_V2) {
        version = 2;
    }
    Ok(Box::new(ConlluInputFormat::new(version)))
}

/// Creates a horizontal (one whitespace-separated sentence per line) [`InputFormat`].
pub fn new_horizontal_input_format(options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
    let parsed = NamedValues::parse(options)?;
    validate_allowed_keys(&parsed, &[], "horizontal input format")?;
    Ok(Box::new(HorizontalInputFormat::new()))
}

/// Creates a vertical (one token per line, blank line between sentences) [`InputFormat`].
pub fn new_vertical_input_format(options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
    let parsed = NamedValues::parse(options)?;
    validate_allowed_keys(&parsed, &[], "vertical input format")?;
    Ok(Box::new(VerticalInputFormat::new()))
}

/// Wraps an existing tokenizer [`InputFormat`] so each non-empty input line is
/// combined into a single presegmented sentence.
#[must_use]
pub fn new_presegmented_tokenizer(tokenizer: Box<dyn InputFormat>) -> Box<dyn InputFormat> {
    Box::new(PresegmentedTokenizer::new(tokenizer))
}

fn validate_allowed_keys(
    parsed: &NamedValues,
    allowed: &[&str],
    context: &str,
) -> UdpipeResult<()> {
    for (key, _) in parsed.iter() {
        if !allowed.contains(&key) {
            return Err(UdpipeError::InvalidOption(format!(
                "unknown option '{key}' for {context}"
            )));
        }
    }
    Ok(())
}

/// Splits text into blank-line-delimited paragraph blocks, preserving newlines.
pub(crate) fn split_paragraph_blocks(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let bytes = text.as_bytes();
    let mut blocks = Vec::new();
    let mut block_start = 0usize;
    let mut pos = 0usize;

    while pos < bytes.len() {
        let line_start = pos;
        while pos < bytes.len() && bytes[pos] != b'\r' && bytes[pos] != b'\n' {
            pos += 1;
        }
        let line_len = pos - line_start;
        if pos + 1 < bytes.len() && bytes[pos] == b'\r' && bytes[pos + 1] == b'\n' {
            pos += 2;
        } else if pos < bytes.len() && (bytes[pos] == b'\n' || bytes[pos] == b'\r') {
            pos += 1;
        }

        if line_len == 0 {
            blocks.push(&text[block_start..pos]);
            block_start = pos;
        }
    }

    if block_start < bytes.len() {
        blocks.push(&text[block_start..]);
    }
    blocks
}

/// Splits text into individual lines, preserving line terminators.
pub(crate) fn split_line_blocks(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let bytes = text.as_bytes();
    let mut blocks = Vec::new();
    let mut pos = 0usize;

    while pos < bytes.len() {
        let line_start = pos;
        while pos < bytes.len() && bytes[pos] != b'\r' && bytes[pos] != b'\n' {
            pos += 1;
        }
        if pos + 1 < bytes.len() && bytes[pos] == b'\r' && bytes[pos + 1] == b'\n' {
            pos += 2;
        } else if pos < bytes.len() && (bytes[pos] == b'\n' || bytes[pos] == b'\r') {
            pos += 1;
        }
        blocks.push(&text[line_start..pos]);
    }

    blocks
}

struct ConlluInputFormat {
    version: u8,
    text: String,
    pos: usize,
    line_number: usize,
}

impl ConlluInputFormat {
    fn new(version: u8) -> Self {
        Self {
            version,
            text: String::new(),
            pos: 0,
            line_number: 0,
        }
    }

    fn format_err(line: usize, message: impl Into<String>) -> UdpipeError {
        UdpipeError::Format {
            format: "conllu".to_string(),
            line: Some(line),
            message: message.into(),
        }
    }

    fn next_line(&mut self) -> Option<(usize, &str)> {
        if self.pos >= self.text.len() {
            return None;
        }
        let start = self.pos;
        let bytes = self.text.as_bytes();
        let mut end = start;
        while end < bytes.len() && bytes[end] != b'\r' && bytes[end] != b'\n' {
            end += 1;
        }

        let next_pos = if end + 1 < bytes.len() && bytes[end] == b'\r' && bytes[end + 1] == b'\n' {
            end + 2
        } else if end < bytes.len() && (bytes[end] == b'\n' || bytes[end] == b'\r') {
            end + 1
        } else {
            end
        };

        self.pos = next_pos;
        self.line_number += 1;
        Some((self.line_number, &self.text[start..end]))
    }
}

fn parse_conllu_usize(raw: &str, kind: &str, line: usize) -> UdpipeResult<usize> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ConlluInputFormat::format_err(
            line,
            format!("invalid {kind} value '{raw}'"),
        ));
    }
    raw.parse::<usize>().map_err(|_| {
        ConlluInputFormat::format_err(line, format!("{kind} value '{raw}' overflows usize"))
    })
}

impl InputFormat for ConlluInputFormat {
    fn reset_document(&mut self, _id: Option<&str>) {
        self.text.clear();
        self.pos = 0;
        self.line_number = 0;
    }

    fn set_text(&mut self, text: &str) {
        self.text.clear();
        self.text.push_str(text);
        self.pos = 0;
        self.line_number = 0;
    }

    fn next_sentence(&mut self, sentence: &mut Sentence) -> UdpipeResult<bool> {
        sentence.clear();
        let mut last_multiword_token = 0usize;
        let mut last_mwt_line = 0usize;
        let mut pending_heads: Vec<(usize, usize, String, usize)> = Vec::new();

        while let Some((line_no, line_slice)) = self.next_line() {
            let line = line_slice.to_string();

            if line.is_empty() {
                if sentence.is_empty() {
                    continue;
                }
                break;
            }

            if line.starts_with('#') {
                if sentence.is_empty() {
                    sentence.comments.push(line);
                }
                continue;
            }

            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() != 10 {
                return Err(Self::format_err(
                    line_no,
                    format!(
                        "CoNLL-U line '{}' contains {} columns instead of 10",
                        line,
                        cols.len()
                    ),
                ));
            }

            for (idx, col) in cols.iter().enumerate() {
                if col.is_empty() {
                    return Err(Self::format_err(
                        line_no,
                        format!(
                            "CoNLL-U line '{}' contains empty column {}",
                            line, CONLLU_COLUMNS[idx]
                        ),
                    ));
                }
                let spaces_allowed = self.version >= 2 && matches!(idx, 1 | 2 | 9);
                if !spaces_allowed && col.contains(' ') {
                    return Err(Self::format_err(
                        line_no,
                        format!(
                            "CoNLL-U line '{}' contains spaces in column {}",
                            line, CONLLU_COLUMNS[idx]
                        ),
                    ));
                }
            }

            // Multiword token: `<from>-<to>`
            if cols[0].contains('-') {
                let parts: Vec<&str> = cols[0].split('-').collect();
                if parts.len() != 2 {
                    return Err(Self::format_err(
                        line_no,
                        format!("cannot parse multiword token ID '{}'", cols[0]),
                    ));
                }
                let from = parse_conllu_usize(parts[0], "multiword token start ID", line_no)?;
                let to = parse_conllu_usize(parts[1], "multiword token end ID", line_no)?;

                if from != sentence.words.len() {
                    return Err(Self::format_err(
                        line_no,
                        format!(
                            "incorrect multiword token start ID '{}', expected {}",
                            parts[0],
                            sentence.words.len()
                        ),
                    ));
                }
                if to < from {
                    return Err(Self::format_err(
                        line_no,
                        format!("incorrect multiword token range '{}'", cols[0]),
                    ));
                }
                if from <= last_multiword_token {
                    return Err(Self::format_err(
                        line_no,
                        format!("multiword token '{}' overlaps previous token", cols[0]),
                    ));
                }
                last_multiword_token = to;
                last_mwt_line = line_no;

                for (idx, col) in cols.iter().enumerate().take(9).skip(2) {
                    if self.version >= 2 && idx == 5 {
                        if *col != "_" && *col != "Typo=Yes" {
                            return Err(Self::format_err(
                                line_no,
                                format!(
                                    "column FEATS of multiword token '{}' must be '_' or 'Typo=Yes'",
                                    cols[0]
                                ),
                            ));
                        }
                    } else if *col != "_" {
                        return Err(Self::format_err(
                            line_no,
                            format!(
                                "column {} of multiword token '{}' must be '_'",
                                CONLLU_COLUMNS[idx], cols[0]
                            ),
                        ));
                    }
                }

                let misc = if cols[9] == "_" { "" } else { cols[9] };
                let mut mwt = MultiwordToken::new(from, to, cols[1], misc);
                if cols[5] != "_" {
                    mwt.feats = cols[5].to_string();
                }
                sentence.multiword_tokens.push(mwt);
                continue;
            }

            // Empty node (CoNLL-U v2+): `<id>.<index>`
            if self.version >= 2 && cols[0].contains('.') {
                let parts: Vec<&str> = cols[0].split('.').collect();
                if parts.len() != 2 {
                    return Err(Self::format_err(
                        line_no,
                        format!("cannot parse empty node ID '{}'", cols[0]),
                    ));
                }
                let id = parse_conllu_usize(parts[0], "empty node ID", line_no)?;
                let index = parse_conllu_usize(parts[1], "empty node index", line_no)?;

                let expected_id = sentence.words.len().saturating_sub(1);
                if id != expected_id {
                    return Err(Self::format_err(
                        line_no,
                        format!("incorrect empty node ID '{id}', expected {expected_id}"),
                    ));
                }
                let index_valid = match sentence.empty_nodes.last() {
                    None => index == 1,
                    Some(prev) if prev.id < id => index == 1,
                    Some(prev) if prev.id == id => index == prev.index + 1,
                    Some(_) => false,
                };
                if !index_valid {
                    return Err(Self::format_err(
                        line_no,
                        format!("incorrect empty node index '{index}' for ID '{id}'"),
                    ));
                }
                if cols[6] != "_" || cols[7] != "_" {
                    return Err(Self::format_err(
                        line_no,
                        format!(
                            "columns HEAD and DEPREL of empty node '{}' must be '_'",
                            cols[0]
                        ),
                    ));
                }

                let mut node = EmptyNode::new(id, index);
                // Preserve literal "_" for FORM and LEMMA per UDPipe 1 CoNLL-U parity.
                node.form = cols[1].to_string();
                node.lemma = cols[2].to_string();
                if cols[3] != "_" {
                    node.upostag = cols[3].to_string();
                }
                if cols[4] != "_" {
                    node.xpostag = cols[4].to_string();
                }
                if cols[5] != "_" {
                    node.feats = cols[5].to_string();
                }
                if cols[8] != "_" {
                    node.deps = cols[8].to_string();
                }
                if cols[9] != "_" {
                    node.misc = cols[9].to_string();
                }
                sentence.empty_nodes.push(node);
                continue;
            }

            // Regular syntactic word
            let id = parse_conllu_usize(cols[0], "word ID", line_no)?;
            if id != sentence.words.len() {
                return Err(Self::format_err(
                    line_no,
                    format!(
                        "incorrect word ID '{id}', expected {}",
                        sentence.words.len()
                    ),
                ));
            }

            let head = if cols[6] == "_" {
                None
            } else {
                Some(parse_conllu_usize(cols[6], "HEAD", line_no)?)
            };
            let deprel = if cols[7] == "_" {
                String::new()
            } else {
                cols[7].to_string()
            };

            let word = sentence.add_word(cols[1]);
            // Preserve literal "_" for FORM and LEMMA per UDPipe 1 CoNLL-U parity.
            word.lemma = cols[2].to_string();
            if cols[3] != "_" {
                word.upostag = cols[3].to_string();
            }
            if cols[4] != "_" {
                word.xpostag = cols[4].to_string();
            }
            if cols[5] != "_" {
                word.feats = cols[5].to_string();
            }
            if cols[8] != "_" {
                word.deps = cols[8].to_string();
            }
            if cols[9] != "_" {
                word.misc = cols[9].to_string();
            }

            if let Some(h) = head {
                pending_heads.push((id, h, deprel, line_no));
            } else {
                word.deprel = deprel;
            }
        }

        if last_multiword_token >= sentence.words.len() {
            let missing_form = sentence
                .multiword_tokens
                .last()
                .map_or("", |mwt| mwt.form.as_str());
            return Err(Self::format_err(
                last_mwt_line,
                format!("missing syntactic words for multiword token '{missing_form}'"),
            ));
        }

        for (id, head, deprel, line_no) in pending_heads {
            if head >= sentence.words.len() {
                return Err(Self::format_err(
                    line_no,
                    format!(
                        "word ID '{id}' has out-of-range HEAD '{head}' (sentence has {} words)",
                        sentence.words.len() - 1
                    ),
                ));
            }
            sentence.set_head(id, Some(head), deprel)?;
        }

        Ok(!sentence.is_empty())
    }
}

struct HorizontalInputFormat {
    text: String,
    pos: usize,
    new_document: bool,
    document_id: String,
    preceding_newlines: usize,
    sentence_id: usize,
}

impl HorizontalInputFormat {
    fn new() -> Self {
        Self {
            text: String::new(),
            pos: 0,
            new_document: true,
            document_id: String::new(),
            preceding_newlines: 2,
            sentence_id: 1,
        }
    }
}

impl InputFormat for HorizontalInputFormat {
    fn reset_document(&mut self, id: Option<&str>) {
        self.new_document = true;
        self.document_id = id.unwrap_or("").to_string();
        self.preceding_newlines = 2;
        self.sentence_id = 1;
        self.text.clear();
        self.pos = 0;
    }

    fn set_text(&mut self, text: &str) {
        self.text.clear();
        self.text.push_str(text);
        self.pos = 0;
    }

    fn split_immediate_blocks<'a>(&self, text: &'a str) -> Vec<&'a str> {
        split_line_blocks(text)
    }

    fn next_sentence(&mut self, sentence: &mut Sentence) -> UdpipeResult<bool> {
        sentence.clear();
        let bytes = self.text.as_bytes();

        while self.pos < bytes.len() && matches!(bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n') {
            if bytes[self.pos] == b'\n' {
                self.preceding_newlines += 1;
            }
            self.pos += 1;
        }

        while self.pos < bytes.len() && bytes[self.pos] != b'\r' && bytes[self.pos] != b'\n' {
            let word_start = self.pos;
            while self.pos < bytes.len() && !matches!(bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
            {
                self.pos += 1;
            }
            let raw_word = &self.text[word_start..self.pos];
            // Replace UTF-8 non-breaking spaces (U+00A0) with ASCII spaces, matching UDPipe 1.
            if raw_word.contains('\u{00A0}') {
                sentence.add_word(raw_word.replace('\u{00A0}', " "));
            } else {
                sentence.add_word(raw_word);
            }

            while self.pos < bytes.len() && matches!(bytes[self.pos], b' ' | b'\t') {
                self.pos += 1;
            }
        }

        if !sentence.is_empty() {
            if self.new_document {
                let doc_id = if self.document_id.is_empty() {
                    None
                } else {
                    Some(self.document_id.as_str())
                };
                sentence.set_new_doc(true, doc_id);
            }
            self.new_document = false;

            if self.preceding_newlines >= 2 {
                sentence.set_new_par(true, None);
            }
            self.preceding_newlines = 0;

            let sid = self.sentence_id.to_string();
            sentence.set_sent_id(Some(&sid));
            self.sentence_id += 1;
        }

        Ok(!sentence.is_empty())
    }
}

struct VerticalInputFormat {
    text: String,
    pos: usize,
    new_document: bool,
    document_id: String,
    preceding_newlines: usize,
    sentence_id: usize,
}

impl VerticalInputFormat {
    fn new() -> Self {
        Self {
            text: String::new(),
            pos: 0,
            new_document: true,
            document_id: String::new(),
            preceding_newlines: 2,
            sentence_id: 1,
        }
    }
}

impl InputFormat for VerticalInputFormat {
    fn reset_document(&mut self, id: Option<&str>) {
        self.new_document = true;
        self.document_id = id.unwrap_or("").to_string();
        self.preceding_newlines = 2;
        self.sentence_id = 1;
        self.text.clear();
        self.pos = 0;
    }

    fn set_text(&mut self, text: &str) {
        self.text.clear();
        self.text.push_str(text);
        self.pos = 0;
    }

    fn next_sentence(&mut self, sentence: &mut Sentence) -> UdpipeResult<bool> {
        sentence.clear();
        let bytes = self.text.as_bytes();

        while self.pos < bytes.len() && matches!(bytes[self.pos], b'\t' | b'\r' | b'\n') {
            if bytes[self.pos] == b'\n' {
                self.preceding_newlines += 1;
            }
            self.pos += 1;
        }

        while self.pos < bytes.len() && bytes[self.pos] != b'\r' && bytes[self.pos] != b'\n' {
            let word_start = self.pos;
            while self.pos < bytes.len() && !matches!(bytes[self.pos], b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            }
            sentence.add_word(&self.text[word_start..self.pos]);

            // Ignore remaining tab-separated columns on the same line.
            while self.pos < bytes.len() && bytes[self.pos] != b'\r' && bytes[self.pos] != b'\n' {
                self.pos += 1;
            }

            if self.pos + 1 < bytes.len()
                && bytes[self.pos] == b'\r'
                && bytes[self.pos + 1] == b'\n'
            {
                self.pos += 2;
            } else if self.pos < bytes.len() && bytes[self.pos] == b'\n' {
                self.pos += 1;
            }

            while self.pos < bytes.len() && bytes[self.pos] == b'\t' {
                self.pos += 1;
            }
        }

        if !sentence.is_empty() {
            if self.new_document {
                let doc_id = if self.document_id.is_empty() {
                    None
                } else {
                    Some(self.document_id.as_str())
                };
                sentence.set_new_doc(true, doc_id);
            }
            self.new_document = false;

            if self.preceding_newlines >= 2 {
                sentence.set_new_par(true, None);
            }
            self.preceding_newlines = 0;

            let sid = self.sentence_id.to_string();
            sentence.set_sent_id(Some(&sid));
            self.sentence_id += 1;
        }

        Ok(!sentence.is_empty())
    }
}

struct PresegmentedTokenizer {
    tokenizer: Box<dyn InputFormat>,
    text: String,
    pos: usize,
    new_document: bool,
    document_id: String,
    preceding_newlines: usize,
    sentence_id: usize,
}

impl PresegmentedTokenizer {
    fn new(tokenizer: Box<dyn InputFormat>) -> Self {
        Self {
            tokenizer,
            text: String::new(),
            pos: 0,
            new_document: true,
            document_id: String::new(),
            preceding_newlines: 2,
            sentence_id: 1,
        }
    }
}

impl InputFormat for PresegmentedTokenizer {
    fn reset_document(&mut self, id: Option<&str>) {
        self.new_document = true;
        self.document_id = id.unwrap_or("").to_string();
        self.preceding_newlines = 2;
        self.sentence_id = 1;
        self.tokenizer.reset_document(None);
        self.text.clear();
        self.pos = 0;
    }

    fn set_text(&mut self, text: &str) {
        self.text.clear();
        self.text.push_str(text);
        self.pos = 0;
    }

    fn split_immediate_blocks<'a>(&self, text: &'a str) -> Vec<&'a str> {
        split_line_blocks(text)
    }

    fn next_sentence(&mut self, sentence: &mut Sentence) -> UdpipeResult<bool> {
        sentence.clear();
        let mut partial = Sentence::new();
        let mut following_newlines = 0usize;

        while self.pos < self.text.len() && sentence.is_empty() {
            let bytes = self.text.as_bytes();
            let line_start = self.pos;
            while self.pos < bytes.len() && matches!(bytes[self.pos], b'\n' | b'\r') {
                if bytes[self.pos] == b'\n' {
                    self.preceding_newlines += 1;
                }
                self.pos += 1;
            }
            while self.pos < bytes.len() && !matches!(bytes[self.pos], b'\n' | b'\r') {
                self.pos += 1;
            }
            while self.pos < bytes.len() && matches!(bytes[self.pos], b'\n' | b'\r') {
                if bytes[self.pos] == b'\n' {
                    following_newlines += 1;
                }
                self.pos += 1;
            }

            let line = self.text[line_start..self.pos].to_string();
            self.tokenizer.set_text(&line);
            while self.tokenizer.next_sentence(&mut partial)? {
                let offset = sentence.words.len() - 1;
                for mut word in partial.words.drain(1..) {
                    word.id += offset;
                    if let Some(h) = word.head
                        && h > 0
                    {
                        word.head = Some(h + offset);
                    }
                    for child in &mut word.children {
                        *child += offset;
                    }
                    sentence.words.push(word);
                }
                for mut mwt in partial.multiword_tokens.drain(..) {
                    mwt.id_first += offset;
                    mwt.id_last += offset;
                    sentence.multiword_tokens.push(mwt);
                }
                for mut node in partial.empty_nodes.drain(..) {
                    node.id += offset;
                    sentence.empty_nodes.push(node);
                }
            }

            if sentence.is_empty() {
                self.preceding_newlines += following_newlines;
                following_newlines = 0;
            }
        }

        if !sentence.is_empty() {
            if self.new_document {
                let doc_id = if self.document_id.is_empty() {
                    None
                } else {
                    Some(self.document_id.as_str())
                };
                sentence.set_new_doc(true, doc_id);
            }
            self.new_document = false;

            if self.preceding_newlines >= 2 {
                sentence.set_new_par(true, None);
            }
            self.preceding_newlines = following_newlines;

            let sid = self.sentence_id.to_string();
            sentence.set_sent_id(Some(&sid));
            self.sentence_id += 1;

            let mut text_comment = String::from("# text = ");
            let mut i = 1usize;
            let mut j = 0usize;
            while i < sentence.words.len() {
                if j < sentence.multiword_tokens.len() && sentence.multiword_tokens[j].id_first == i
                {
                    let mwt = &sentence.multiword_tokens[j];
                    text_comment.push_str(&mwt.form);
                    let end_id = mwt.id_last;
                    if end_id + 1 < sentence.words.len() && mwt.space_after() {
                        text_comment.push(' ');
                    }
                    i = end_id + 1;
                    j += 1;
                } else {
                    let word = &sentence.words[i];
                    text_comment.push_str(&word.form);
                    if i + 1 < sentence.words.len() && word.space_after() {
                        text_comment.push(' ');
                    }
                    i += 1;
                }
            }
            sentence.comments.push(text_comment);
        }

        Ok(!sentence.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CZECH_GOLDEN_CONLLU: &str = "\
# newdoc
# newpar
# sent_id = 1
# text = Znamená to, že realitě nepodléhá.
1\tZnamená\tznamenat\tVERB\tVB-S---3P-AA---\tAspect=Imp|Mood=Ind|Negative=Pos|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin|Voice=Act\t0\troot\t_\t_
2\tto\tten\tPRON\tPDNS1----------\tCase=Nom|Gender=Neut|Number=Sing|PronType=Dem\t1\tnsubj\t_\tSpaceAfter=No
3\t,\t,\tPUNCT\tZ:-------------\t_\t6\tpunct\t_\t_
4\tže\tže\tSCONJ\tJ,-------------\t_\t6\tmark\t_\t_
5\trealitě\trealita\tNOUN\tNNFS3-----A----\tCase=Dat|Gender=Fem|Negative=Pos|Number=Sing\t6\tdobj\t_\t_
6\tnepodléhá\tpodléhat\tVERB\tVB-S---3P-NA---\tAspect=Imp|Mood=Ind|Negative=Neg|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin|Voice=Act\t1\tccomp\t_\tSpaceAfter=No
7\t.\t.\tPUNCT\tZ:-------------\t_\t1\tpunct\t_\t_

";

    #[test]
    fn parses_czech_golden_conllu_and_v2_features() {
        let mut reader = new_input_format("conllu").unwrap();
        let sentences = reader.read_sentences(CZECH_GOLDEN_CONLLU).unwrap();
        assert_eq!(sentences.len(), 1);
        let s = &sentences[0];
        assert!(s.has_new_doc());
        assert_eq!(s.new_doc(), Some(""));
        assert!(s.has_new_par());
        assert_eq!(s.sent_id(), Some("1"));
        assert_eq!(s.text(), Some("Znamená to, že realitě nepodléhá."));
        assert_eq!(s.real_words().len(), 7);
        assert_eq!(s.words[0].children, vec![1]);
        assert_eq!(s.words[1].children, vec![2, 6, 7]);
        assert_eq!(s.words[6].children, vec![3, 4, 5]);
        assert!(!s.words[2].space_after());
        assert!(!s.words[6].space_after());
        assert!(s.words[7].space_after());

        // Multiword token with Typo=Yes, empty nodes at 0.1 and 2.1, literal "_" form/lemma
        let v2_input = "\
# sent_id = mwt-1
0.1\t_\t_\tVERB\t_\t_\t_\t_\t0:root\t_
1-2\tdel\t_\t_\t_\tTypo=Yes\t_\t_\t_\tSpaceAfter=No
1\tde\tde\tADP\t_\t_\t2\tcase\t_\t_
2\tel\tel\tDET\t_\t_\t0\troot\t_\t_
2.1\te2\t_\tNOUN\t_\t_\t_\t_\t2:conj\t_

";
        let v2_sents = reader.read_sentences(v2_input).unwrap();
        assert_eq!(v2_sents.len(), 1);
        let s2 = &v2_sents[0];
        assert_eq!(s2.multiword_tokens.len(), 1);
        assert_eq!(s2.multiword_tokens[0].feats, "Typo=Yes");
        assert_eq!(s2.empty_nodes.len(), 2);
        assert_eq!(s2.empty_nodes[0].id, 0);
        assert_eq!(s2.empty_nodes[0].index, 1);
        assert_eq!(s2.empty_nodes[0].form, "_");
        assert_eq!(s2.empty_nodes[0].lemma, "_");
        assert_eq!(s2.empty_nodes[1].id, 2);
        assert_eq!(s2.empty_nodes[1].index, 1);
    }

    #[test]
    fn rejects_malformed_conllu_with_line_numbers_and_unknown_options() {
        let mut reader = new_input_format("conllu").unwrap();

        // 9 columns
        let err = reader
            .read_sentences("1\ta\ta\tNOUN\t_\t_\t0\troot\t_\n")
            .unwrap_err();
        assert!(matches!(err, UdpipeError::Format { line: Some(1), .. }));

        // 11 columns on line 2
        let err = reader
            .read_sentences("# c\n1\ta\ta\tNOUN\t_\t_\t0\troot\t_\t_\textra\n")
            .unwrap_err();
        assert!(matches!(err, UdpipeError::Format { line: Some(2), .. }));

        // Out-of-order ID
        let err = reader
            .read_sentences("2\ta\ta\tNOUN\t_\t_\t0\troot\t_\t_\n")
            .unwrap_err();
        assert!(matches!(err, UdpipeError::Format { line: Some(1), .. }));

        // Invalid MWT range (3-2)
        let err = reader
            .read_sentences("1-0\tab\t_\t_\t_\t_\t_\t_\t_\t_\n")
            .unwrap_err();
        assert!(matches!(err, UdpipeError::Format { line: Some(1), .. }));

        // Out-of-range HEAD
        let err = reader
            .read_sentences("1\ta\ta\tNOUN\t_\t_\t5\troot\t_\t_\n")
            .unwrap_err();
        assert!(matches!(err, UdpipeError::Format { line: Some(1), .. }));

        // Spaces in FORM rejected in v1
        let mut v1_reader = new_input_format("conllu=v1").unwrap();
        let err = v1_reader
            .read_sentences("1\tNew York\tNew York\tPROPN\t_\t_\t0\troot\t_\t_\n")
            .unwrap_err();
        assert!(matches!(err, UdpipeError::Format { line: Some(1), .. }));

        // Factory error contracts
        assert!(matches!(
            new_input_format("generic_tokenizer"),
            Err(UdpipeError::Model(_))
        ));
        assert!(matches!(
            new_input_format("plaintext"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            new_input_format("conllu=unknown_flag"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            new_input_format("horizontal=bogus"),
            Err(UdpipeError::InvalidOption(_))
        ));
    }

    #[test]
    fn parses_horizontal_vertical_and_presegmented_streams() {
        let mut horiz = new_input_format("horizontal").unwrap();
        horiz.reset_document(Some("doc1"));
        let sents = horiz
            .read_sentences("Hello\u{00A0}world there\n\nSecond line\n")
            .unwrap();
        assert_eq!(sents.len(), 2);
        assert_eq!(sents[0].new_doc(), Some("doc1"));
        assert!(sents[0].has_new_par());
        assert_eq!(sents[0].sent_id(), Some("1"));
        assert_eq!(sents[0].words[1].form, "Hello world");
        assert_eq!(sents[0].words[2].form, "there");
        assert!(!sents[1].has_new_doc());
        assert!(sents[1].has_new_par());
        assert_eq!(sents[1].sent_id(), Some("2"));

        let mut vert = new_input_format("vertical").unwrap();
        vert.reset_document(None);
        let vsents = vert
            .read_sentences("Alpha\tignored\nBeta\n\nGamma\n")
            .unwrap();
        assert_eq!(vsents.len(), 2);
        assert_eq!(vsents[0].real_words().len(), 2);
        assert_eq!(vsents[0].words[1].form, "Alpha");
        assert_eq!(vsents[1].words[1].form, "Gamma");

        // Presegmented wraps an inner InputFormat per line
        let inner = new_input_format("horizontal").unwrap();
        let mut pre = new_presegmented_tokenizer(inner);
        pre.reset_document(Some("pdoc"));
        let psents = pre.read_sentences("One two\nThree\n").unwrap();
        assert_eq!(psents.len(), 2);
        assert_eq!(psents[0].new_doc(), Some("pdoc"));
        assert_eq!(psents[0].text(), Some("One two"));
        assert_eq!(psents[1].text(), Some("Three"));
    }
}
