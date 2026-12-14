//! Streaming output formats for CoNLL-U, EPE, Matxin, horizontal, plaintext, and vertical text.
//!
//! Isolates `serde_json` strictly inside the EPE serializer and implements Matxin
//! XML serialization in pure safe Rust with zero external XML dependencies.

// DD:DQ-6 — Maintain ufal.udpipe OutputFormat lifecycle and 6-format factory surface.
// DD:DQ-21 — Implement CoNLL-U, EPE, Matxin, horizontal, plaintext, and vertical serializers.
// DD:F-1 — Guarantee deterministic output ordering and explicit option validation.
// DD:F-2 — Keep serde and serde_json types completely isolated from public API signatures.

use std::io::Write;

use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};
use udpipe_resf_infra::{NamedValues, UdpipeError, UdpipeResult};

use crate::sentence::{Sentence, TokenMisc};

/// CoNLL-U version 1 option flag (`"v1"`).
pub const CONLLU_V1: &str = "v1";
/// CoNLL-U version 2 option flag (`"v2"`).
pub const CONLLU_V2: &str = "v2";
/// Horizontal output paragraph separator option flag (`"paragraphs"`).
pub const HORIZONTAL_PARAGRAPHS: &str = "paragraphs";
/// Plaintext output normalized spaces option flag (`"normalized_spaces"`).
pub const PLAINTEXT_NORMALIZED_SPACES: &str = "normalized_spaces";
/// Vertical output paragraph separator option flag (`"paragraphs"`).
pub const VERTICAL_PARAGRAPHS: &str = "paragraphs";

// DD:DQ-90 — Document OutputFormat trait contract and runnable example.
/// Writes [`Sentence`] records incrementally to a byte stream or UTF-8 string.
///
/// Corresponds to `ufal.udpipe.OutputFormat`. Implementations are [`Send`] and track
/// document-level formatting state finalized by [`OutputFormat::finish_document`].
///
/// # Examples
///
/// ```rust
/// use udpipe_resf_core::{Sentence, new_output_format};
///
/// # fn main() -> udpipe_resf_infra::UdpipeResult<()> {
/// let mut sentence = Sentence::new();
/// sentence.add_word("Hello");
/// let mut writer = new_output_format("horizontal")?;
/// let out = writer.write_sentences_to_string(&[sentence])?;
/// assert_eq!(out.trim(), "Hello");
/// # Ok(())
/// # }
/// ```
pub trait OutputFormat: Send {
    /// Serializes a single [`Sentence`] to `writer`.
    fn write_sentence(&mut self, sentence: &Sentence, writer: &mut dyn Write) -> UdpipeResult<()>;

    /// Finalizes the current document stream and resets document-level state.
    fn finish_document(&mut self, writer: &mut dyn Write) -> UdpipeResult<()>;

    /// Serializes a single [`Sentence`] into a UTF-8 `String`.
    fn write_sentence_to_string(&mut self, sentence: &Sentence) -> UdpipeResult<String> {
        let mut buf = Vec::new();
        self.write_sentence(sentence, &mut buf)?;
        bytes_to_utf8_string(buf)
    }

    /// Finalizes the current document into a UTF-8 `String`.
    fn finish_document_to_string(&mut self) -> UdpipeResult<String> {
        let mut buf = Vec::new();
        self.finish_document(&mut buf)?;
        bytes_to_utf8_string(buf)
    }

    /// Serializes a slice of sentences followed by [`Self::finish_document`] into a `String`.
    fn write_sentences_to_string(&mut self, sentences: &[Sentence]) -> UdpipeResult<String> {
        let mut buf = Vec::new();
        for sentence in sentences {
            self.write_sentence(sentence, &mut buf)?;
        }
        self.finish_document(&mut buf)?;
        bytes_to_utf8_string(buf)
    }
}

fn bytes_to_utf8_string(buf: Vec<u8>) -> UdpipeResult<String> {
    String::from_utf8(buf).map_err(|err| UdpipeError::Unicode(err.to_string()))
}

// DD:DQ-90 — Document new_output_format 6-format contract, arguments, errors, and runnable example.
/// Creates a streaming [`OutputFormat`] from a UDPipe format specification string.
///
/// # Arguments
///
/// * `name` — One of `"conllu"`, `"epe"`, `"matxin"`, `"horizontal"`, `"plaintext"`, or
///   `"vertical"`, optionally followed by `=<named_values>`.
///
/// # Errors
///
/// Returns [`UdpipeError::InvalidOption`] if `name` specifies an unknown output format
/// or contains invalid option keys.
///
/// # Examples
///
/// ```rust
/// use udpipe_resf_core::{Sentence, new_output_format};
///
/// # fn main() -> udpipe_resf_infra::UdpipeResult<()> {
/// let mut sentence = Sentence::new();
/// sentence.add_word("Prague");
/// let mut writer = new_output_format("plaintext")?;
/// let text = writer.write_sentences_to_string(&[sentence])?;
/// assert_eq!(text.trim(), "Prague");
/// # Ok(())
/// # }
/// ```
pub fn new_output_format(name: &str) -> UdpipeResult<Box<dyn OutputFormat>> {
    let (format_name, options) = match name.split_once('=') {
        Some((fmt, opts)) => (fmt, opts),
        None => (name, ""),
    };

    match format_name {
        "conllu" => new_conllu_output_format(options),
        "epe" => new_epe_output_format(options),
        "matxin" => new_matxin_output_format(options),
        "horizontal" => new_horizontal_output_format(options),
        "plaintext" => new_plaintext_output_format(options),
        "vertical" => new_vertical_output_format(options),
        other => Err(UdpipeError::InvalidOption(format!(
            "unknown output format '{other}'"
        ))),
    }
}

/// Creates a CoNLL-U [`OutputFormat`] accepting optional `v1` or `v2` flags (default `v2`).
pub fn new_conllu_output_format(options: &str) -> UdpipeResult<Box<dyn OutputFormat>> {
    let parsed = NamedValues::parse(options)?;
    validate_allowed_keys(&parsed, &[CONLLU_V1, CONLLU_V2], "conllu output format")?;

    let mut version = 2u8;
    if parsed.contains_key(CONLLU_V1) {
        version = 1;
    }
    if parsed.contains_key(CONLLU_V2) {
        version = 2;
    }
    Ok(Box::new(ConlluOutputFormat { version }))
}

/// Creates an EPE JSONL [`OutputFormat`] (accepts no options).
pub fn new_epe_output_format(options: &str) -> UdpipeResult<Box<dyn OutputFormat>> {
    let parsed = NamedValues::parse(options)?;
    validate_allowed_keys(&parsed, &[], "epe output format")?;
    Ok(Box::new(EpeOutputFormat { sentences: 0 }))
}

/// Creates a Matxin XML [`OutputFormat`] (accepts no options).
pub fn new_matxin_output_format(options: &str) -> UdpipeResult<Box<dyn OutputFormat>> {
    let parsed = NamedValues::parse(options)?;
    validate_allowed_keys(&parsed, &[], "matxin output format")?;
    Ok(Box::new(MatxinOutputFormat { sentences: 0 }))
}

/// Creates a horizontal [`OutputFormat`] accepting the optional `paragraphs` flag.
pub fn new_horizontal_output_format(options: &str) -> UdpipeResult<Box<dyn OutputFormat>> {
    let parsed = NamedValues::parse(options)?;
    validate_allowed_keys(
        &parsed,
        &[HORIZONTAL_PARAGRAPHS],
        "horizontal output format",
    )?;
    Ok(Box::new(HorizontalOutputFormat {
        paragraphs: parsed.contains_key(HORIZONTAL_PARAGRAPHS),
        empty: true,
    }))
}

/// Creates a plaintext [`OutputFormat`] accepting the optional `normalized_spaces` flag.
pub fn new_plaintext_output_format(options: &str) -> UdpipeResult<Box<dyn OutputFormat>> {
    let parsed = NamedValues::parse(options)?;
    validate_allowed_keys(
        &parsed,
        &[PLAINTEXT_NORMALIZED_SPACES],
        "plaintext output format",
    )?;
    Ok(Box::new(PlaintextOutputFormat {
        normalized: parsed.contains_key(PLAINTEXT_NORMALIZED_SPACES),
        empty: true,
    }))
}

/// Creates a vertical [`OutputFormat`] accepting the optional `paragraphs` flag.
pub fn new_vertical_output_format(options: &str) -> UdpipeResult<Box<dyn OutputFormat>> {
    let parsed = NamedValues::parse(options)?;
    validate_allowed_keys(&parsed, &[VERTICAL_PARAGRAPHS], "vertical output format")?;
    Ok(Box::new(VerticalOutputFormat {
        paragraphs: parsed.contains_key(VERTICAL_PARAGRAPHS),
        empty: true,
    }))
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

// --- 1. CoNLL-U output format ---

struct ConlluOutputFormat {
    version: u8,
}

impl ConlluOutputFormat {
    fn underscore_on_empty(value: &str) -> &str {
        if value.is_empty() { "_" } else { value }
    }

    fn write_with_spaces(&self, writer: &mut dyn Write, value: &str) -> UdpipeResult<()> {
        if self.version >= 2 || !value.contains(' ') {
            writer.write_all(value.as_bytes())?;
        } else {
            let replaced = value.replace(' ', "_");
            writer.write_all(replaced.as_bytes())?;
        }
        Ok(())
    }
}

impl OutputFormat for ConlluOutputFormat {
    fn write_sentence(&mut self, sentence: &Sentence, writer: &mut dyn Write) -> UdpipeResult<()> {
        for comment in &sentence.comments {
            writer.write_all(comment.as_bytes())?;
            writer.write_all(b"\n")?;
        }

        let mut mwt_idx = 0usize;
        let mut empty_idx = 0usize;

        for i in 0..sentence.words.len() {
            if i > 0 {
                if mwt_idx < sentence.multiword_tokens.len()
                    && sentence.multiword_tokens[mwt_idx].id_first == i
                {
                    let mwt = &sentence.multiword_tokens[mwt_idx];
                    write!(writer, "{}-{}\t", mwt.id_first, mwt.id_last)?;
                    self.write_with_spaces(writer, &mwt.form)?;
                    writeln!(
                        writer,
                        "\t_\t_\t_\t{}\t_\t_\t_\t{}",
                        Self::underscore_on_empty(&mwt.feats),
                        Self::underscore_on_empty(&mwt.misc),
                    )?;
                    mwt_idx += 1;
                }

                let word = &sentence.words[i];
                write!(writer, "{i}\t")?;
                self.write_with_spaces(writer, &word.form)?;
                writer.write_all(b"\t")?;
                self.write_with_spaces(writer, Self::underscore_on_empty(&word.lemma))?;
                write!(
                    writer,
                    "\t{}\t{}\t{}\t",
                    Self::underscore_on_empty(&word.upostag),
                    Self::underscore_on_empty(&word.xpostag),
                    Self::underscore_on_empty(&word.feats),
                )?;
                match word.head {
                    Some(head) => write!(writer, "{head}")?,
                    None => writer.write_all(b"_")?,
                }
                writeln!(
                    writer,
                    "\t{}\t{}\t{}",
                    Self::underscore_on_empty(&word.deprel),
                    Self::underscore_on_empty(&word.deps),
                    Self::underscore_on_empty(&word.misc),
                )?;
            }

            if self.version >= 2 {
                while empty_idx < sentence.empty_nodes.len()
                    && sentence.empty_nodes[empty_idx].id == i
                {
                    let node = &sentence.empty_nodes[empty_idx];
                    writeln!(
                        writer,
                        "{}.{}\t{}\t{}\t{}\t{}\t{}\t_\t_\t{}\t{}",
                        i,
                        node.index,
                        node.form,
                        Self::underscore_on_empty(&node.lemma),
                        Self::underscore_on_empty(&node.upostag),
                        Self::underscore_on_empty(&node.xpostag),
                        Self::underscore_on_empty(&node.feats),
                        Self::underscore_on_empty(&node.deps),
                        Self::underscore_on_empty(&node.misc),
                    )?;
                    empty_idx += 1;
                }
            }
        }

        writer.write_all(b"\n")?;
        Ok(())
    }

    fn finish_document(&mut self, _writer: &mut dyn Write) -> UdpipeResult<()> {
        Ok(())
    }
}

// --- 2. EPE JSONL output format ---

struct EpeOutputFormat {
    sentences: usize,
}

#[derive(Serialize)]
struct EpeSentence<'a> {
    id: usize,
    nodes: Vec<EpeNode<'a>>,
}

#[derive(Serialize)]
struct EpeNode<'a> {
    id: usize,
    form: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    start: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    end: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top: Option<bool>,
    properties: EpeProperties<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    edges: Option<Vec<EpeEdge<'a>>>,
}

struct EpeProperties<'a> {
    lemma: &'a str,
    upos: &'a str,
    xpos: &'a str,
    feats: &'a str,
}

// DD:DQ-24 — Serialize EPE properties with deterministic original key order via isolated serde_json.
impl Serialize for EpeProperties<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("lemma", self.lemma)?;
        map.serialize_entry("upos", self.upos)?;
        map.serialize_entry("xpos", self.xpos)?;
        if !self.feats.is_empty() {
            for feat in self.feats.split('|') {
                if let Some((key, val)) = feat.split_once('=')
                    && !val.is_empty()
                {
                    map.serialize_entry(key, val)?;
                }
            }
        }
        map.end()
    }
}

#[derive(Serialize)]
struct EpeEdge<'a> {
    label: &'a str,
    target: usize,
}

impl OutputFormat for EpeOutputFormat {
    fn write_sentence(&mut self, sentence: &Sentence, writer: &mut dyn Write) -> UdpipeResult<()> {
        self.sentences += 1;
        let mut nodes = Vec::with_capacity(sentence.real_words().len());

        for i in 1..sentence.words.len() {
            let word = &sentence.words[i];
            let (start, end) = match word.token_range() {
                Some((s, e)) => (Some(s), Some(e)),
                None => (None, None),
            };
            let top = if word.head == Some(0) {
                Some(true)
            } else {
                None
            };
            let edges = if word.children.is_empty() {
                None
            } else {
                let mut list = Vec::with_capacity(word.children.len());
                for &child in &word.children {
                    if let Some(child_word) = sentence.words.get(child) {
                        list.push(EpeEdge {
                            label: &child_word.deprel,
                            target: child,
                        });
                    }
                }
                Some(list)
            };

            nodes.push(EpeNode {
                id: i,
                form: &word.form,
                start,
                end,
                top,
                properties: EpeProperties {
                    lemma: &word.lemma,
                    upos: &word.upostag,
                    xpos: &word.xpostag,
                    feats: &word.feats,
                },
                edges,
            });
        }

        let epe = EpeSentence {
            id: self.sentences,
            nodes,
        };
        serde_json::to_writer(&mut *writer, &epe)?;
        writer.write_all(b"\n")?;
        Ok(())
    }

    fn finish_document(&mut self, _writer: &mut dyn Write) -> UdpipeResult<()> {
        self.sentences = 0;
        Ok(())
    }
}

// --- 3. Matxin XML output format ---

struct MatxinOutputFormat {
    sentences: usize,
}

impl MatxinOutputFormat {
    fn write_xml_attr(writer: &mut dyn Write, value: &str) -> UdpipeResult<()> {
        let mut chunk_start = 0usize;
        for (idx, ch) in value.char_indices() {
            let entity = match ch {
                '<' => Some("&lt;"),
                '>' => Some("&gt;"),
                '&' => Some("&amp;"),
                '"' => Some("&quot;"),
                _ => None,
            };
            if let Some(ent) = entity {
                if chunk_start < idx {
                    writer.write_all(&value.as_bytes()[chunk_start..idx])?;
                }
                writer.write_all(ent.as_bytes())?;
                chunk_start = idx + ch.len_utf8();
            }
        }
        if chunk_start < value.len() {
            writer.write_all(&value.as_bytes()[chunk_start..])?;
        }
        Ok(())
    }

    fn write_node(
        sentence: &Sentence,
        node: usize,
        pad: &mut String,
        visited: &mut [bool],
        writer: &mut dyn Write,
    ) -> UdpipeResult<()> {
        let Some(word) = sentence.words.get(node) else {
            return Ok(());
        };
        if visited[node] {
            return Ok(());
        }
        visited[node] = true;
        pad.push(' ');

        write!(writer, "{pad}<NODE ord=\"{node}\" alloc=\"0\" form=\"")?;
        Self::write_xml_attr(writer, &word.form)?;
        writer.write_all(b"\" lem=\"")?;
        Self::write_xml_attr(writer, &word.lemma)?;
        writer.write_all(b"\" mi=\"")?;
        Self::write_xml_attr(writer, &word.feats)?;
        writer.write_all(b"\" si=\"")?;
        Self::write_xml_attr(writer, &word.deprel)?;
        writer.write_all(b"\"")?;

        if word.children.is_empty() {
            writer.write_all(b"/>\n")?;
        } else {
            writer.write_all(b">\n")?;
            for &child in &word.children {
                Self::write_node(sentence, child, pad, visited, writer)?;
            }
            writeln!(writer, "{pad}</NODE>")?;
        }

        pad.pop();
        visited[node] = false;
        Ok(())
    }
}

impl OutputFormat for MatxinOutputFormat {
    fn write_sentence(&mut self, sentence: &Sentence, writer: &mut dyn Write) -> UdpipeResult<()> {
        if self.sentences == 0 {
            writer.write_all(b"<corpus>")?;
        }
        self.sentences += 1;
        writeln!(
            writer,
            "\n<SENTENCE ord=\"{}\" alloc=\"0\">",
            self.sentences
        )?;

        if let Some(root) = sentence.words.first() {
            let mut pad = String::new();
            let mut visited = vec![false; sentence.words.len()];
            for &node in &root.children {
                Self::write_node(sentence, node, &mut pad, &mut visited, writer)?;
            }
        }

        writer.write_all(b"</SENTENCE>\n")?;
        Ok(())
    }

    // DD:DQ-24 — Emit closing </corpus> only for non-empty Matxin documents and escape four XML entities.
    fn finish_document(&mut self, writer: &mut dyn Write) -> UdpipeResult<()> {
        if self.sentences > 0 {
            writer.write_all(b"</corpus>\n")?;
        }
        self.sentences = 0;
        Ok(())
    }
}

// --- 4. Horizontal output format ---

struct HorizontalOutputFormat {
    paragraphs: bool,
    empty: bool,
}

impl OutputFormat for HorizontalOutputFormat {
    fn write_sentence(&mut self, sentence: &Sentence, writer: &mut dyn Write) -> UdpipeResult<()> {
        if self.paragraphs && !self.empty && (sentence.has_new_doc() || sentence.has_new_par()) {
            writer.write_all(b"\n")?;
        }
        self.empty = false;

        let words = sentence.real_words();
        for (idx, word) in words.iter().enumerate() {
            if idx > 0 {
                writer.write_all(b" ")?;
            }
            if word.form.contains(' ') {
                let escaped = word.form.replace(' ', "\u{00A0}");
                writer.write_all(escaped.as_bytes())?;
            } else {
                writer.write_all(word.form.as_bytes())?;
            }
        }
        writer.write_all(b"\n")?;
        Ok(())
    }

    fn finish_document(&mut self, _writer: &mut dyn Write) -> UdpipeResult<()> {
        self.empty = true;
        Ok(())
    }
}

// --- 5. Plaintext output format ---

struct PlaintextOutputFormat {
    normalized: bool,
    empty: bool,
}

impl OutputFormat for PlaintextOutputFormat {
    fn write_sentence(&mut self, sentence: &Sentence, writer: &mut dyn Write) -> UdpipeResult<()> {
        if self.normalized {
            if !self.empty && (sentence.has_new_doc() || sentence.has_new_par()) {
                writer.write_all(b"\n")?;
            }
            let mut i = 1usize;
            let mut j = 0usize;
            while i < sentence.words.len() {
                if j < sentence.multiword_tokens.len() && sentence.multiword_tokens[j].id_first == i
                {
                    let mwt = &sentence.multiword_tokens[j];
                    writer.write_all(mwt.form.as_bytes())?;
                    let end_id = mwt.id_last;
                    if end_id + 1 < sentence.words.len() && mwt.space_after() {
                        writer.write_all(b" ")?;
                    }
                    i = end_id + 1;
                    j += 1;
                } else {
                    let word = &sentence.words[i];
                    writer.write_all(word.form.as_bytes())?;
                    if i + 1 < sentence.words.len() && word.space_after() {
                        writer.write_all(b" ")?;
                    }
                    i += 1;
                }
            }
            writer.write_all(b"\n")?;
        } else {
            let mut i = 1usize;
            let mut j = 0usize;
            while i < sentence.words.len() {
                if j < sentence.multiword_tokens.len() && sentence.multiword_tokens[j].id_first == i
                {
                    let mwt = &sentence.multiword_tokens[j];
                    writer.write_all(mwt.spaces_before().as_bytes())?;
                    let in_tok = mwt.spaces_in_token();
                    if in_tok.is_empty() {
                        writer.write_all(mwt.form.as_bytes())?;
                    } else {
                        writer.write_all(in_tok.as_bytes())?;
                    }
                    writer.write_all(mwt.spaces_after().as_bytes())?;
                    i = mwt.id_last + 1;
                    j += 1;
                } else {
                    let word = &sentence.words[i];
                    writer.write_all(word.spaces_before().as_bytes())?;
                    let in_tok = word.spaces_in_token();
                    if in_tok.is_empty() {
                        writer.write_all(word.form.as_bytes())?;
                    } else {
                        writer.write_all(in_tok.as_bytes())?;
                    }
                    writer.write_all(word.spaces_after().as_bytes())?;
                    i += 1;
                }
            }
        }
        self.empty = false;
        Ok(())
    }

    fn finish_document(&mut self, _writer: &mut dyn Write) -> UdpipeResult<()> {
        self.empty = true;
        Ok(())
    }
}

// --- 6. Vertical output format ---

struct VerticalOutputFormat {
    paragraphs: bool,
    empty: bool,
}

impl OutputFormat for VerticalOutputFormat {
    fn write_sentence(&mut self, sentence: &Sentence, writer: &mut dyn Write) -> UdpipeResult<()> {
        if self.paragraphs && !self.empty && (sentence.has_new_doc() || sentence.has_new_par()) {
            writer.write_all(b"\n")?;
        }
        self.empty = false;

        for word in sentence.real_words() {
            writer.write_all(word.form.as_bytes())?;
            writer.write_all(b"\n")?;
        }
        writer.write_all(b"\n")?;
        Ok(())
    }

    fn finish_document(&mut self, _writer: &mut dyn Write) -> UdpipeResult<()> {
        self.empty = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input_format::new_input_format;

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
    fn conllu_round_trips_czech_golden_and_v2_constructs_losslessly() {
        let mut reader = new_input_format("conllu").unwrap();
        let sentences = reader.read_sentences(CZECH_GOLDEN_CONLLU).unwrap();
        let mut writer = new_output_format("conllu").unwrap();
        let serialized = writer.write_sentences_to_string(&sentences).unwrap();
        assert_eq!(serialized, CZECH_GOLDEN_CONLLU);

        let v2_complex = "\
# newdoc id = d1
# newpar id = p1
# sent_id = s1
# text = del New York
0.1\t_\t_\tVERB\t_\t_\t_\t_\t0:root\t_
1-2\tdel\t_\t_\t_\tTypo=Yes\t_\t_\t_\tSpaceAfter=No
1\tde\tde\tADP\t_\t_\t2\tcase\t_\t_
2\tel\tel\tDET\t_\t_\t3\tdet\t_\t_
3\tNew York\tNew York\tPROPN\t_\t_\t0\troot\t_\tSpacesAfter=\\n

";
        let sents_v2 = reader.read_sentences(v2_complex).unwrap();
        assert_eq!(
            writer.write_sentences_to_string(&sents_v2).unwrap(),
            v2_complex
        );

        // CoNLL-U v1 replaces spaces in FORM/LEMMA with '_' and omits empty nodes.
        let mut writer_v1 = new_output_format("conllu=v1").unwrap();
        let v1_out = writer_v1.write_sentences_to_string(&sents_v2).unwrap();
        assert!(!v1_out.contains("0.1\t"));
        assert!(v1_out.contains("3\tNew_York\tNew_York\tPROPN"));
    }

    #[test]
    fn horizontal_vertical_and_plaintext_outputs_honor_options_and_misc() {
        let mut reader = new_input_format("conllu").unwrap();
        let mut sents = reader.read_sentences(CZECH_GOLDEN_CONLLU).unwrap();
        let mut s2 = Sentence::new();
        s2.set_new_par(true, None);
        s2.add_word("New York").set_spaces_after("\n");
        sents.push(s2);

        let mut horiz = new_output_format("horizontal=paragraphs").unwrap();
        assert_eq!(
            horiz.write_sentences_to_string(&sents).unwrap(),
            "Znamená to , že realitě nepodléhá .\n\nNew\u{00A0}York\n"
        );

        let mut vert = new_output_format("vertical=paragraphs").unwrap();
        let vert_out = vert.write_sentences_to_string(&sents).unwrap();
        assert!(
            vert_out.starts_with("Znamená\nto\n,\nže\nrealitě\nnepodléhá\n.\n\n\nNew York\n\n")
        );

        let mut plain_norm = new_output_format("plaintext=normalized_spaces").unwrap();
        assert_eq!(
            plain_norm.write_sentences_to_string(&sents).unwrap(),
            "Znamená to, že realitě nepodléhá.\n\nNew York\n"
        );

        let mut plain_raw = new_output_format("plaintext").unwrap();
        assert_eq!(
            plain_raw.write_sentences_to_string(&sents).unwrap(),
            "Znamená to, že realitě nepodléhá. New York\n"
        );
    }

    #[test]
    fn epe_produces_valid_deterministic_json_in_original_key_order() {
        let mut s = Sentence::new();
        {
            let w1 = s.add_word("Hello\x01");
            w1.lemma = "hello".to_string();
            w1.upostag = "INTJ".to_string();
            w1.xpostag = "UH".to_string();
            w1.feats = "Mood=Imp|Number=Sing".to_string();
            w1.set_token_range(Some((0, 5)));
        }
        {
            let w2 = s.add_word("world");
            w2.lemma = "world".to_string();
            w2.upostag = "NOUN".to_string();
            w2.xpostag = "NN".to_string();
        }
        s.set_head(1, Some(0), "root").unwrap();
        s.set_head(2, Some(1), "vocative").unwrap();

        let mut epe = new_output_format("epe").unwrap();
        let line = epe.write_sentences_to_string(&[s]).unwrap();

        // Standard RFC 8259 control character escaping (\u0001) and exact field ordering
        assert!(line.contains(r#""form":"Hello\u0001""#));
        let idx_lemma = line.find(r#""lemma":"hello""#).unwrap();
        let idx_upos = line.find(r#""upos":"INTJ""#).unwrap();
        let idx_xpos = line.find(r#""xpos":"UH""#).unwrap();
        let idx_mood = line.find(r#""Mood":"Imp""#).unwrap();
        let idx_number = line.find(r#""Number":"Sing""#).unwrap();
        assert!(
            idx_lemma < idx_upos
                && idx_upos < idx_xpos
                && idx_xpos < idx_mood
                && idx_mood < idx_number
        );

        // Parse back with serde_json to verify valid JSON structure
        let parsed: serde_json::Value = serde_json::from_str(line.trim_end()).unwrap();
        assert_eq!(parsed["id"], 1);
        assert_eq!(parsed["nodes"][0]["start"], 0);
        assert_eq!(parsed["nodes"][0]["end"], 5);
        assert_eq!(parsed["nodes"][0]["top"], true);
        assert_eq!(parsed["nodes"][0]["edges"][0]["label"], "vocative");
        assert_eq!(parsed["nodes"][0]["edges"][0]["target"], 2);
    }

    #[test]
    fn matxin_escapes_xml_entities_nests_tree_and_handles_empty_document() {
        // Empty document must not emit an unmatched closing </corpus> tag.
        let mut matxin = new_output_format("matxin").unwrap();
        assert_eq!(matxin.finish_document_to_string().unwrap(), "");

        let mut s = Sentence::new();
        {
            let w1 = s.add_word("a<b&c\"d>");
            w1.lemma = "x&y".to_string();
            w1.feats = "Key=\"Val\"".to_string();
        }
        {
            let w2 = s.add_word("leaf");
            w2.lemma = "leaf".to_string();
        }
        s.set_head(1, Some(0), "root").unwrap();
        s.set_head(2, Some(1), "dep").unwrap();

        let xml = matxin.write_sentences_to_string(&[s]).unwrap();
        assert_eq!(
            xml,
            concat!(
                "<corpus>\n",
                "<SENTENCE ord=\"1\" alloc=\"0\">\n",
                " <NODE ord=\"1\" alloc=\"0\" form=\"a&lt;b&amp;c&quot;d&gt;\" lem=\"x&amp;y\" mi=\"Key=&quot;Val&quot;\" si=\"root\">\n",
                "  <NODE ord=\"2\" alloc=\"0\" form=\"leaf\" lem=\"leaf\" mi=\"\" si=\"dep\"/>\n",
                " </NODE>\n",
                "</SENTENCE>\n",
                "</corpus>\n",
            )
        );
    }

    #[test]
    fn rejects_unknown_output_formats_and_unknown_options() {
        assert!(matches!(
            new_output_format("unknown"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            new_output_format("conllu=bad"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            new_output_format("epe=bad"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            new_output_format("matxin=bad"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            new_output_format("plaintext=ranges"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            new_output_format("horizontal=bad"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            new_output_format("vertical=bad"),
            Err(UdpipeError::InvalidOption(_))
        ));
    }
}
