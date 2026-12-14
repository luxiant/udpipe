//! Official Universal Dependencies CoNLL-18 / UDPipe 2 evaluation metrics and formatter.
//!
//! Implements character-offset token and sentence scoring, multiword LCS alignment,
//! and all 13 UDPipe 2 evaluation metrics (`Tokens` through `BLEX`, including `AllTags`)
//! matching `udpipe2_eval.py`.

// DD:DQ-27 — Implement official Universal Dependencies 13-metric evaluator and table formatters.
// DD:DQ-29 — Match udpipe2_eval.py 13 metrics, EvaluationOptions, Zs/DEPREL/FEATS/LCS rules, and EOF-tolerant strict validation.
// DD:DQ-14 — Mark public evaluator structs #[non_exhaustive] for forward compatibility.
// DD:F-1 — Reject character mismatches, cyclic trees, and malformed CoNLL-U inputs with UdpipeError::Format.

use std::collections::BTreeMap;

use udpipe_resf_infra::unicode::{GeneralCategory, general_category};
use udpipe_resf_infra::{UdpipeError, UdpipeResult};

use crate::sentence::Sentence;

/// Official metric names in canonical `udpipe2_eval.py` display order.
pub const METRIC_NAMES: [&str; 13] = [
    "Tokens",
    "Sentences",
    "Words",
    "UPOS",
    "XPOS",
    "UFeats",
    "AllTags",
    "Lemmas",
    "UAS",
    "LAS",
    "CLAS",
    "MLAS",
    "BLEX",
];

const CONTENT_DEPRELS: [&str; 29] = [
    "acl",
    "advcl",
    "advmod",
    "amod",
    "appos",
    "ccomp",
    "compound",
    "conj",
    "csubj",
    "dep",
    "discourse",
    "dislocated",
    "expl",
    "fixed",
    "flat",
    "goeswith",
    "iobj",
    "list",
    "nmod",
    "nsubj",
    "nummod",
    "obj",
    "obl",
    "orphan",
    "parataxis",
    "reparandum",
    "root",
    "vocative",
    "xcomp",
];

const FUNCTIONAL_DEPRELS: [&str; 7] = ["aux", "case", "cc", "clf", "cop", "det", "mark"];

const UNIVERSAL_FEATURES: [&str; 21] = [
    "Abbr", "Animacy", "Aspect", "Case", "Definite", "Degree", "Evident", "Foreign", "Gender",
    "Mood", "NumType", "Number", "Person", "Polarity", "Polite", "Poss", "PronType", "Reflex",
    "Tense", "VerbForm", "Voice",
];

/// Configuration options controlling Universal Dependencies evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct EvaluationOptions {
    /// Whether sentences with more than one root (`HEAD == 0`) are rejected (default `true`).
    pub single_root: bool,
}

impl Default for EvaluationOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl EvaluationOptions {
    /// Creates default evaluation options (`single_root = true`).
    #[must_use]
    pub const fn new() -> Self {
        Self { single_root: true }
    }

    /// Sets whether multiple roots per sentence are forbidden.
    #[must_use]
    pub const fn with_single_root(mut self, single_root: bool) -> Self {
        self.single_root = single_root;
        self
    }
}

/// Precision, recall, F1, aligned accuracy, and raw counts for a single UD metric.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MetricScore {
    /// Precision (`correct / system_total`, or `0.0` when `system_total == 0`).
    pub precision: f64,
    /// Recall (`correct / gold_total`, or `0.0` when `gold_total == 0`).
    pub recall: f64,
    /// Harmonic F1 score (`2 * correct / (gold_total + system_total)`, or `0.0` when both are `0`).
    pub f1: f64,
    /// Accuracy over aligned gold words (`None` for span/word metrics).
    pub aligned_accuracy: Option<f64>,
    /// Total gold items evaluated for this metric.
    pub gold_total: usize,
    /// Total system items evaluated for this metric.
    pub system_total: usize,
    /// Total matching items.
    pub correct: usize,
    /// Total aligned gold items for word-level annotation metrics (`None` for span/word metrics).
    pub aligned_total: Option<usize>,
}

impl MetricScore {
    fn from_counts(
        gold_total: usize,
        system_total: usize,
        correct: usize,
        aligned_total: Option<usize>,
    ) -> Self {
        let precision = if system_total > 0 {
            (correct as f64) / (system_total as f64)
        } else {
            0.0
        };
        let recall = if gold_total > 0 {
            (correct as f64) / (gold_total as f64)
        } else {
            0.0
        };
        let denom = system_total + gold_total;
        let f1 = if denom > 0 {
            (2.0 * (correct as f64)) / (denom as f64)
        } else {
            0.0
        };
        let aligned_accuracy = aligned_total.map(|aligned| {
            if aligned > 0 {
                (correct as f64) / (aligned as f64)
            } else {
                0.0
            }
        });
        Self {
            precision,
            recall,
            f1,
            aligned_accuracy,
            gold_total,
            system_total,
            correct,
            aligned_total,
        }
    }
}

// DD:DQ-90 — Document EvaluationReport 13-metric ordering and table formatters.
/// Holds all 13 official Universal Dependencies CoNLL-18 / UDPipe 2 evaluation metrics.
///
/// Metrics follow the canonical order listed in [`METRIC_NAMES`] (`Tokens` through `BLEX`)
/// and can be rendered as percentages via [`EvaluationReport::format_table`] or raw counts
/// via [`EvaluationReport::format_counts_table`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct EvaluationReport {
    /// Token span segmentation score (`Tokens`).
    pub tokens: MetricScore,
    /// Sentence span segmentation score (`Sentences`).
    pub sentences: MetricScore,
    /// Syntactic word alignment score (`Words`).
    pub words: MetricScore,
    /// Universal POS tag score (`UPOS`).
    pub upos: MetricScore,
    /// Language-specific POS tag score (`XPOS`).
    pub xpos: MetricScore,
    /// Universal morphological features score (`UFeats`).
    pub ufeats: MetricScore,
    /// Combined `UPOS + XPOS + UFeats` score (`AllTags`).
    pub all_tags: MetricScore,
    /// Lemma score (`Lemmas`).
    pub lemmas: MetricScore,
    /// Unlabeled attachment score (`UAS`).
    pub uas: MetricScore,
    /// Labeled attachment score (`LAS`).
    pub las: MetricScore,
    /// Content-word labeled attachment score (`CLAS`).
    pub clas: MetricScore,
    /// Morphology-aware labeled attachment score (`MLAS`).
    pub mlas: MetricScore,
    /// Bi-lexical dependency score (`BLEX`).
    pub blex: MetricScore,
}

impl EvaluationReport {
    /// Looks up a metric by its official `udpipe2_eval.py` name.
    #[must_use]
    pub fn metric(&self, name: &str) -> Option<&MetricScore> {
        match name {
            "Tokens" => Some(&self.tokens),
            "Sentences" => Some(&self.sentences),
            "Words" => Some(&self.words),
            "UPOS" => Some(&self.upos),
            "XPOS" => Some(&self.xpos),
            "UFeats" => Some(&self.ufeats),
            "AllTags" => Some(&self.all_tags),
            "Lemmas" => Some(&self.lemmas),
            "UAS" => Some(&self.uas),
            "LAS" => Some(&self.las),
            "CLAS" => Some(&self.clas),
            "MLAS" => Some(&self.mlas),
            "BLEX" => Some(&self.blex),
            _ => None,
        }
    }

    /// Returns all 13 metrics in canonical `udpipe2_eval.py` order.
    #[must_use]
    pub fn metrics(&self) -> Vec<(&'static str, &MetricScore)> {
        vec![
            ("Tokens", &self.tokens),
            ("Sentences", &self.sentences),
            ("Words", &self.words),
            ("UPOS", &self.upos),
            ("XPOS", &self.xpos),
            ("UFeats", &self.ufeats),
            ("AllTags", &self.all_tags),
            ("Lemmas", &self.lemmas),
            ("UAS", &self.uas),
            ("LAS", &self.las),
            ("CLAS", &self.clas),
            ("MLAS", &self.mlas),
            ("BLEX", &self.blex),
        ]
    }

    /// Formats all 13 metrics as the official `udpipe2_eval.py -v` percentage table.
    #[must_use]
    pub fn format_table(&self) -> String {
        let mut out = String::new();
        out.push_str("Metric     | Precision |    Recall |  F1 Score | AligndAcc\n");
        out.push_str("-----------+-----------+-----------+-----------+-----------\n");
        for (name, score) in self.metrics() {
            let aligned = match score.aligned_accuracy {
                Some(acc) => format!("{:10.2}", 100.0 * acc),
                None => String::new(),
            };
            out.push_str(&format!(
                "{name:<11}|{:10.2} |{:10.2} |{:10.2} |{aligned}\n",
                100.0 * score.precision,
                100.0 * score.recall,
                100.0 * score.f1,
            ));
        }
        out
    }

    /// Formats all 13 metrics as the official `udpipe2_eval.py -c` raw count table.
    #[must_use]
    pub fn format_counts_table(&self) -> String {
        let mut out = String::new();
        out.push_str("Metric     | Correct   |      Gold | Predicted | Aligned\n");
        out.push_str("-----------+-----------+-----------+-----------+-----------\n");
        for (name, score) in self.metrics() {
            let aligned = match score.aligned_total {
                Some(n) if n > 0 => format!("{n:>10}"),
                _ if name == "Words" && score.correct > 0 => format!("{:>10}", score.correct),
                _ => format!("{:<10}", ""),
            };
            out.push_str(&format!(
                "{name:<11}|{:>10} |{:>10} |{:>10} |{aligned}\n",
                score.correct, score.gold_total, score.system_total,
            ));
        }
        out
    }
}

// DD:DQ-90 — Document Evaluator contract, determinism, error variants, and runnable example.
/// Computes the 13 official Universal Dependencies CoNLL-18 / UDPipe 2 evaluation metrics.
///
/// Aligns gold and system token/word spans by character offsets (ignoring whitespace) and
/// validates tree structure before scoring segmentation, tagging, lemmatization, and
/// dependency attachment.
///
/// # Determinism
///
/// Evaluation is pure and deterministic with no global state.
///
/// # Examples
///
/// ```rust
/// use udpipe_resf_core::Evaluator;
///
/// # fn main() -> udpipe_resf_infra::UdpipeResult<()> {
/// let conllu = "1\tHello\thello\tINTJ\t_\t_\t0\troot\t_\t_\n\n";
/// let report = Evaluator::evaluate_conllu(conllu, conllu)?;
/// assert!((report.las.f1 - 1.0).abs() < 1e-12);
/// assert!((report.tokens.f1 - 1.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Default, Clone, Copy)]
pub struct Evaluator;

impl Evaluator {
    /// Evaluates `system_conllu` against `gold_conllu` with default options (`single_root = true`).
    ///
    /// # Errors
    ///
    /// Returns [`udpipe_resf_infra::UdpipeError::Format`] if either CoNLL-U input is malformed,
    /// contains cycles or missing/multiple roots (when `single_root` is enabled), or if the
    /// concatenation of non-whitespace characters differs between gold and system inputs.
    pub fn evaluate_conllu(
        gold_conllu: &str,
        system_conllu: &str,
    ) -> UdpipeResult<EvaluationReport> {
        Self::evaluate_conllu_with_options(gold_conllu, system_conllu, &EvaluationOptions::new())
    }

    /// Evaluates `system_conllu` against `gold_conllu` with explicit [`EvaluationOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`udpipe_resf_infra::UdpipeError::Format`] on malformed CoNLL-U input, invalid
    /// dependency trees, or mismatched underlying character sequences.
    pub fn evaluate_conllu_with_options(
        gold_conllu: &str,
        system_conllu: &str,
        options: &EvaluationOptions,
    ) -> UdpipeResult<EvaluationReport> {
        let gold_ud = load_conllu_representation(gold_conllu, options.single_root)?;
        let system_ud = load_conllu_representation(system_conllu, options.single_root)?;
        evaluate_representations(&gold_ud, &system_ud)
    }

    /// Evaluates `system` sentences against `gold` sentences with default options (`single_root = true`).
    ///
    /// # Errors
    ///
    /// Returns [`udpipe_resf_infra::UdpipeError::Format`] if dependency trees fail validation
    /// or if the non-whitespace character sequence differs between `gold` and `system`.
    pub fn evaluate_sentences(
        gold: &[Sentence],
        system: &[Sentence],
    ) -> UdpipeResult<EvaluationReport> {
        Self::evaluate_sentences_with_options(gold, system, &EvaluationOptions::new())
    }

    /// Evaluates `system` sentences against `gold` sentences with explicit [`EvaluationOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`udpipe_resf_infra::UdpipeError::Format`] if dependency trees fail validation
    /// (respecting `options.single_root`) or if character sequences do not match.
    pub fn evaluate_sentences_with_options(
        gold: &[Sentence],
        system: &[Sentence],
        options: &EvaluationOptions,
    ) -> UdpipeResult<EvaluationReport> {
        let gold_ud = load_sentences_representation(gold, options.single_root)?;
        let system_ud = load_sentences_representation(system, options.single_root)?;
        evaluate_representations(&gold_ud, &system_ud)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct UdSpan {
    start: usize,
    end: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawHead {
    Missing,
    Root,
    Word(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedParent {
    Missing,
    Root,
    Word(usize),
}

#[derive(Debug, Clone)]
struct UdWord {
    span: UdSpan,
    form: String,
    lemma: String,
    upos: String,
    xpos: String,
    feats: String,
    raw_head: RawHead,
    deprel: String,
    is_multiword: bool,
    is_content_deprel: bool,
    is_functional_deprel: bool,
    parent: ResolvedParent,
    functional_children: Vec<usize>,
}

impl UdWord {
    #[allow(clippy::too_many_arguments)]
    fn new(
        span: UdSpan,
        form: String,
        lemma: String,
        upos: String,
        xpos: String,
        raw_feats: &str,
        raw_head: RawHead,
        raw_deprel: &str,
        is_multiword: bool,
    ) -> Self {
        let feats = filter_universal_feats(raw_feats);
        let deprel = strip_deprel_subtype(raw_deprel).to_string();
        let is_content_deprel = CONTENT_DEPRELS.binary_search(&deprel.as_str()).is_ok();
        let is_functional_deprel = FUNCTIONAL_DEPRELS.binary_search(&deprel.as_str()).is_ok();
        Self {
            span,
            form,
            lemma,
            upos,
            xpos,
            feats,
            raw_head,
            deprel,
            is_multiword,
            is_content_deprel,
            is_functional_deprel,
            parent: ResolvedParent::Missing,
            functional_children: Vec::new(),
        }
    }
}

#[derive(Debug, Default)]
struct UdRepresentation {
    characters: Vec<char>,
    tokens: Vec<UdSpan>,
    words: Vec<UdWord>,
    sentences: Vec<UdSpan>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VisitState {
    Unvisited,
    Visiting,
    Visited,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AlignedRef {
    Root,
    GoldWord(usize),
    GoldMissing,
    SystemNotAligned,
}

struct Alignment {
    matched_words: Vec<(usize, usize)>,
    system_to_gold: BTreeMap<usize, usize>,
}

impl Alignment {
    fn new() -> Self {
        Self {
            matched_words: Vec::new(),
            system_to_gold: BTreeMap::new(),
        }
    }

    fn push(&mut self, gold_idx: usize, system_idx: usize) {
        self.matched_words.push((gold_idx, system_idx));
        self.system_to_gold.insert(system_idx, gold_idx);
    }

    fn gold_parent_ref(parent: ResolvedParent) -> AlignedRef {
        match parent {
            ResolvedParent::Root => AlignedRef::Root,
            ResolvedParent::Word(idx) => AlignedRef::GoldWord(idx),
            ResolvedParent::Missing => AlignedRef::GoldMissing,
        }
    }

    fn system_parent_ref(&self, parent: ResolvedParent) -> AlignedRef {
        match parent {
            ResolvedParent::Root => AlignedRef::Root,
            ResolvedParent::Word(idx) => self
                .system_to_gold
                .get(&idx)
                .copied()
                .map_or(AlignedRef::SystemNotAligned, AlignedRef::GoldWord),
            ResolvedParent::Missing => AlignedRef::SystemNotAligned,
        }
    }

    fn system_word_ref(&self, system_idx: usize) -> AlignedRef {
        self.system_to_gold
            .get(&system_idx)
            .copied()
            .map_or(AlignedRef::SystemNotAligned, AlignedRef::GoldWord)
    }
}

fn strip_zs_spaces(form: &str) -> Vec<char> {
    form.chars()
        .filter(|&ch| general_category(ch) != GeneralCategory::SpaceSeparator)
        .collect()
}

fn filter_universal_feats(raw_feats: &str) -> String {
    if raw_feats.is_empty() || raw_feats == "_" {
        return String::new();
    }
    let mut kept: Vec<&str> = raw_feats
        .split('|')
        .filter(|feat| {
            let key = feat.split_once('=').map_or(*feat, |(k, _)| k);
            UNIVERSAL_FEATURES.binary_search(&key).is_ok()
        })
        .collect();
    kept.sort_unstable();
    kept.join("|")
}

fn strip_deprel_subtype(raw_deprel: &str) -> &str {
    raw_deprel
        .split_once(':')
        .map_or(raw_deprel, |(main, _)| main)
}

fn parse_raw_head(head_col: &str, line_no: usize) -> UdpipeResult<RawHead> {
    if head_col == "_" {
        return Ok(RawHead::Missing);
    }
    let head_id: i64 = head_col
        .parse()
        .map_err(|_| eval_format_error(Some(line_no), format!("Cannot parse HEAD '{head_col}'")))?;
    if head_id < 0 {
        return Err(eval_format_error(Some(line_no), "HEAD cannot be negative"));
    }
    if head_id == 0 {
        Ok(RawHead::Root)
    } else {
        let head_usize = usize::try_from(head_id).map_err(|_| {
            eval_format_error(Some(line_no), format!("HEAD '{head_col}' out of range"))
        })?;
        Ok(RawHead::Word(head_usize))
    }
}

fn finalize_sentence_tree(
    words: &mut [UdWord],
    sentence_start: usize,
    single_root: bool,
    line_no: Option<usize>,
) -> UdpipeResult<()> {
    let sentence_len = words.len() - sentence_start;
    let mut states = vec![VisitState::Unvisited; sentence_len];

    for local_idx in 0..sentence_len {
        resolve_word_parent(
            words,
            sentence_start,
            sentence_len,
            local_idx,
            &mut states,
            line_no,
        )?;
    }

    // Populate functional_children in sentence order without duplicate entries.
    for global_idx in sentence_start..words.len() {
        let parent = words[global_idx].parent;
        let is_func = words[global_idx].is_functional_deprel;
        if let ResolvedParent::Word(parent_idx) = parent
            && is_func
        {
            words[parent_idx].functional_children.push(global_idx);
        }
    }

    if single_root {
        let root_count = words[sentence_start..]
            .iter()
            .filter(|w| w.parent == ResolvedParent::Root)
            .count();
        if root_count > 1 {
            return Err(eval_format_error(
                line_no,
                "There are multiple roots in a sentence",
            ));
        }
    }

    Ok(())
}

fn resolve_word_parent(
    words: &mut [UdWord],
    sentence_start: usize,
    sentence_len: usize,
    local_idx: usize,
    states: &mut [VisitState],
    line_no: Option<usize>,
) -> UdpipeResult<()> {
    let mut chain = Vec::new();
    let mut curr = local_idx;

    loop {
        match states[curr] {
            VisitState::Visited => break,
            VisitState::Visiting => {
                return Err(eval_format_error(line_no, "There is a cycle in a sentence"));
            }
            VisitState::Unvisited => {
                states[curr] = VisitState::Visiting;
                chain.push(curr);
                let global_idx = sentence_start + curr;
                match words[global_idx].raw_head {
                    RawHead::Missing => {
                        words[global_idx].parent = ResolvedParent::Missing;
                        break;
                    }
                    RawHead::Root => {
                        words[global_idx].parent = ResolvedParent::Root;
                        break;
                    }
                    RawHead::Word(head_1based) => {
                        if head_1based > sentence_len {
                            return Err(eval_format_error(
                                line_no,
                                format!("HEAD '{head_1based}' points outside of the sentence"),
                            ));
                        }
                        let parent_local = head_1based - 1;
                        words[global_idx].parent =
                            ResolvedParent::Word(sentence_start + parent_local);
                        curr = parent_local;
                    }
                }
            }
        }
    }

    for node in chain {
        states[node] = VisitState::Visited;
    }
    Ok(())
}

fn load_conllu_representation(text: &str, single_root: bool) -> UdpipeResult<UdRepresentation> {
    let mut ud = UdRepresentation::default();
    let lines: Vec<&str> = text.split('\n').collect();
    let total_lines = if text.ends_with('\n') && !lines.is_empty() {
        lines.len() - 1
    } else {
        lines.len()
    };

    let mut line_idx = 0usize;
    let mut char_index = 0usize;
    let mut sentence_start: Option<usize> = None;

    while line_idx < total_lines {
        let line_no = line_idx + 1;
        let line = lines[line_idx].trim_end_matches('\r');
        line_idx += 1;

        if sentence_start.is_none() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            ud.sentences.push(UdSpan {
                start: char_index,
                end: 0,
            });
            sentence_start = Some(ud.words.len());
        }

        if line.is_empty() {
            if let Some(start) = sentence_start.take() {
                finalize_sentence_tree(&mut ud.words, start, single_root, Some(line_no))?;
                if let Some(last_sent) = ud.sentences.last_mut() {
                    last_sent.end = char_index;
                }
            }
            continue;
        }

        let columns: Vec<&str> = line.split('\t').collect();
        if columns.len() != 10 {
            return Err(eval_format_error(
                Some(line_no),
                format!("The CoNLL-U line does not contain 10 tab-separated columns: '{line}'"),
            ));
        }

        // Skip empty nodes.
        if columns[0].contains('.') {
            continue;
        }

        let stripped_form = strip_zs_spaces(columns[1]);
        if stripped_form.is_empty() {
            return Err(eval_format_error(
                Some(line_no),
                "There is an empty FORM in the CoNLL-U file",
            ));
        }

        let token_span = UdSpan {
            start: char_index,
            end: char_index + stripped_form.len(),
        };
        ud.characters.extend(&stripped_form);
        ud.tokens.push(token_span);
        char_index = token_span.end;

        if columns[0].contains('-') {
            let (start_str, end_str) = columns[0].split_once('-').ok_or_else(|| {
                eval_format_error(
                    Some(line_no),
                    format!("Cannot parse multi-word token ID '{}'", columns[0]),
                )
            })?;
            let mwt_start: usize = start_str.parse().map_err(|_| {
                eval_format_error(
                    Some(line_no),
                    format!("Cannot parse multi-word token ID '{}'", columns[0]),
                )
            })?;
            let mwt_end: usize = end_str.parse().map_err(|_| {
                eval_format_error(
                    Some(line_no),
                    format!("Cannot parse multi-word token ID '{}'", columns[0]),
                )
            })?;
            if mwt_start == 0 || mwt_end < mwt_start {
                return Err(eval_format_error(
                    Some(line_no),
                    format!("Invalid multi-word token range '{}'", columns[0]),
                ));
            }

            let count = mwt_end - mwt_start + 1;
            for _ in 0..count {
                loop {
                    if line_idx >= total_lines {
                        return Err(eval_format_error(
                            Some(line_no),
                            format!(
                                "Unexpected end of input while reading multi-word token '{}'",
                                columns[0]
                            ),
                        ));
                    }
                    let word_line_no = line_idx + 1;
                    let word_line = lines[line_idx].trim_end_matches('\r');
                    line_idx += 1;

                    let word_cols: Vec<&str> = word_line.split('\t').collect();
                    if word_cols.len() != 10 {
                        return Err(eval_format_error(
                            Some(word_line_no),
                            format!(
                                "The CoNLL-U line does not contain 10 tab-separated columns: '{word_line}'"
                            ),
                        ));
                    }
                    if word_cols[0].contains('.') {
                        continue;
                    }
                    let raw_head = parse_raw_head(word_cols[6], word_line_no)?;
                    ud.words.push(UdWord::new(
                        token_span,
                        word_cols[1].to_string(),
                        word_cols[2].to_string(),
                        word_cols[3].to_string(),
                        word_cols[4].to_string(),
                        word_cols[5],
                        raw_head,
                        word_cols[7],
                        true,
                    ));
                    break;
                }
            }
        } else {
            let sent_start = sentence_start.unwrap_or(0);
            let word_id: usize = columns[0].parse().map_err(|_| {
                eval_format_error(
                    Some(line_no),
                    format!("Cannot parse word ID '{}'", columns[0]),
                )
            })?;
            let expected_id = ud.words.len() - sent_start + 1;
            if word_id != expected_id {
                return Err(eval_format_error(
                    Some(line_no),
                    format!(
                        "Incorrect word ID '{}' for word '{}', expected '{expected_id}'",
                        columns[0],
                        stripped_form.iter().collect::<String>()
                    ),
                ));
            }

            let raw_head = parse_raw_head(columns[6], line_no)?;
            let form_string: String = stripped_form.into_iter().collect();
            ud.words.push(UdWord::new(
                token_span,
                form_string,
                columns[2].to_string(),
                columns[3].to_string(),
                columns[4].to_string(),
                columns[5],
                raw_head,
                columns[7],
                false,
            ));
        }
    }

    // Allow EOF-terminated final sentence consistently with core-1's CoNLL-U reader.
    if let Some(start) = sentence_start.take() {
        finalize_sentence_tree(&mut ud.words, start, single_root, None)?;
        if let Some(last_sent) = ud.sentences.last_mut() {
            last_sent.end = char_index;
        }
    }

    Ok(ud)
}

fn load_sentences_representation(
    sentences: &[Sentence],
    single_root: bool,
) -> UdpipeResult<UdRepresentation> {
    let mut ud = UdRepresentation::default();
    let mut char_index = 0usize;

    for (sent_idx, sentence) in sentences.iter().enumerate() {
        let words = sentence.real_words();
        if words.is_empty() {
            continue;
        }

        let sentence_start = ud.words.len();
        let sentence_char_start = char_index;

        let mut mwt_by_start: BTreeMap<usize, (usize, &str)> = BTreeMap::new();
        for mwt in &sentence.multiword_tokens {
            if mwt.id_first == 0 || mwt.id_last < mwt.id_first || mwt.id_last > words.len() {
                return Err(eval_format_error(
                    None,
                    format!(
                        "Sentence {} has invalid multiword token range {}-{}",
                        sent_idx + 1,
                        mwt.id_first,
                        mwt.id_last
                    ),
                ));
            }
            if mwt_by_start
                .insert(mwt.id_first, (mwt.id_last, mwt.form.as_str()))
                .is_some()
            {
                return Err(eval_format_error(
                    None,
                    format!(
                        "Sentence {} has duplicate multiword token starting at {}",
                        sent_idx + 1,
                        mwt.id_first
                    ),
                ));
            }
        }

        let mut word_id = 1usize;
        while word_id <= words.len() {
            if let Some(&(mwt_end, mwt_form)) = mwt_by_start.get(&word_id) {
                let stripped = strip_zs_spaces(mwt_form);
                if stripped.is_empty() {
                    return Err(eval_format_error(
                        None,
                        format!(
                            "Sentence {} has an empty multiword token FORM at {word_id}-{mwt_end}",
                            sent_idx + 1
                        ),
                    ));
                }
                let token_span = UdSpan {
                    start: char_index,
                    end: char_index + stripped.len(),
                };
                ud.characters.extend(&stripped);
                ud.tokens.push(token_span);
                char_index = token_span.end;

                for sub_id in word_id..=mwt_end {
                    let word = &words[sub_id - 1];
                    ud.words.push(build_ud_word_from_sentence_word(
                        token_span,
                        word.form.clone(),
                        word,
                        true,
                    ));
                }
                word_id = mwt_end + 1;
            } else {
                let word = &words[word_id - 1];
                let stripped = strip_zs_spaces(&word.form);
                if stripped.is_empty() {
                    return Err(eval_format_error(
                        None,
                        format!(
                            "Sentence {} has an empty FORM at word {word_id}",
                            sent_idx + 1
                        ),
                    ));
                }
                let token_span = UdSpan {
                    start: char_index,
                    end: char_index + stripped.len(),
                };
                ud.characters.extend(&stripped);
                ud.tokens.push(token_span);
                char_index = token_span.end;

                let form_string: String = stripped.into_iter().collect();
                ud.words.push(build_ud_word_from_sentence_word(
                    token_span,
                    form_string,
                    word,
                    false,
                ));
                word_id += 1;
            }
        }

        finalize_sentence_tree(&mut ud.words, sentence_start, single_root, None)?;
        ud.sentences.push(UdSpan {
            start: sentence_char_start,
            end: char_index,
        });
    }

    Ok(ud)
}

fn build_ud_word_from_sentence_word(
    span: UdSpan,
    form: String,
    word: &crate::sentence::Word,
    is_multiword: bool,
) -> UdWord {
    let raw_head = match word.head {
        None => RawHead::Missing,
        Some(0) => RawHead::Root,
        Some(h) => RawHead::Word(h),
    };
    UdWord::new(
        span,
        form,
        non_empty_or_underscore(&word.lemma).to_string(),
        non_empty_or_underscore(&word.upostag).to_string(),
        non_empty_or_underscore(&word.xpostag).to_string(),
        &word.feats,
        raw_head,
        non_empty_or_underscore(&word.deprel),
        is_multiword,
    )
}

fn non_empty_or_underscore(value: &str) -> &str {
    if value.is_empty() { "_" } else { value }
}

fn evaluate_representations(
    gold_ud: &UdRepresentation,
    system_ud: &UdRepresentation,
) -> UdpipeResult<EvaluationReport> {
    if gold_ud.characters != system_ud.characters {
        let mut diff_idx = 0usize;
        while diff_idx < gold_ud.characters.len()
            && diff_idx < system_ud.characters.len()
            && gold_ud.characters[diff_idx] == system_ud.characters[diff_idx]
        {
            diff_idx += 1;
        }
        let gold_snippet: String = gold_ud.characters[diff_idx..].iter().take(20).collect();
        let system_snippet: String = system_ud.characters[diff_idx..].iter().take(20).collect();
        return Err(eval_format_error(
            None,
            format!(
                "The concatenation of tokens in gold file and in system file differ! \
                 First 20 differing characters in gold file: '{gold_snippet}' and system file: '{system_snippet}'"
            ),
        ));
    }

    let alignment = align_words(&gold_ud.words, &system_ud.words);

    let tokens = spans_score(&gold_ud.tokens, &system_ud.tokens);
    let sentences = spans_score(&gold_ud.sentences, &system_ud.sentences);
    let words = MetricScore::from_counts(
        gold_ud.words.len(),
        system_ud.words.len(),
        alignment.matched_words.len(),
        None,
    );

    let upos = score_aligned(gold_ud, system_ud, &alignment, None, |g, s| {
        g.upos == s.upos
    });
    let xpos = score_aligned(gold_ud, system_ud, &alignment, None, |g, s| {
        g.xpos == s.xpos
    });
    let ufeats = score_aligned(gold_ud, system_ud, &alignment, None, |g, s| {
        g.feats == s.feats
    });
    let all_tags = score_aligned(gold_ud, system_ud, &alignment, None, |g, s| {
        g.upos == s.upos && g.xpos == s.xpos && g.feats == s.feats
    });
    let lemmas = score_aligned(gold_ud, system_ud, &alignment, None, |g, s| {
        g.lemma == "_" || g.lemma == s.lemma
    });
    let uas = score_aligned(gold_ud, system_ud, &alignment, None, |g, s| {
        Alignment::gold_parent_ref(g.parent) == alignment.system_parent_ref(s.parent)
    });
    let las = score_aligned(gold_ud, system_ud, &alignment, None, |g, s| {
        Alignment::gold_parent_ref(g.parent) == alignment.system_parent_ref(s.parent)
            && g.deprel == s.deprel
    });
    let clas = score_aligned(
        gold_ud,
        system_ud,
        &alignment,
        Some(|w: &UdWord| w.is_content_deprel),
        |g, s| {
            Alignment::gold_parent_ref(g.parent) == alignment.system_parent_ref(s.parent)
                && g.deprel == s.deprel
        },
    );
    let mlas = score_aligned(
        gold_ud,
        system_ud,
        &alignment,
        Some(|w: &UdWord| w.is_content_deprel),
        |g, s| {
            if Alignment::gold_parent_ref(g.parent) != alignment.system_parent_ref(s.parent)
                || g.deprel != s.deprel
                || g.upos != s.upos
                || g.feats != s.feats
                || g.functional_children.len() != s.functional_children.len()
            {
                return false;
            }
            g.functional_children
                .iter()
                .zip(s.functional_children.iter())
                .all(|(&gc_idx, &sc_idx)| {
                    let gc = &gold_ud.words[gc_idx];
                    let sc = &system_ud.words[sc_idx];
                    AlignedRef::GoldWord(gc_idx) == alignment.system_word_ref(sc_idx)
                        && gc.deprel == sc.deprel
                        && gc.upos == sc.upos
                        && gc.feats == sc.feats
                })
        },
    );
    let blex = score_aligned(
        gold_ud,
        system_ud,
        &alignment,
        Some(|w: &UdWord| w.is_content_deprel),
        |g, s| {
            Alignment::gold_parent_ref(g.parent) == alignment.system_parent_ref(s.parent)
                && g.deprel == s.deprel
                && (g.lemma == "_" || g.lemma == s.lemma)
        },
    );

    Ok(EvaluationReport {
        tokens,
        sentences,
        words,
        upos,
        xpos,
        ufeats,
        all_tags,
        lemmas,
        uas,
        las,
        clas,
        mlas,
        blex,
    })
}

fn spans_score(gold_spans: &[UdSpan], system_spans: &[UdSpan]) -> MetricScore {
    let mut correct = 0usize;
    let mut gi = 0usize;
    let mut si = 0usize;
    while gi < gold_spans.len() && si < system_spans.len() {
        if system_spans[si].start < gold_spans[gi].start {
            si += 1;
        } else if gold_spans[gi].start < system_spans[si].start {
            gi += 1;
        } else {
            if gold_spans[gi].end == system_spans[si].end {
                correct += 1;
            }
            si += 1;
            gi += 1;
        }
    }
    MetricScore::from_counts(gold_spans.len(), system_spans.len(), correct, None)
}

fn score_aligned<M>(
    gold_ud: &UdRepresentation,
    system_ud: &UdRepresentation,
    alignment: &Alignment,
    filter: Option<fn(&UdWord) -> bool>,
    matches: M,
) -> MetricScore
where
    M: Fn(&UdWord, &UdWord) -> bool,
{
    let (gold_total, system_total, aligned_total) = match filter {
        Some(filter_fn) => (
            gold_ud.words.iter().filter(|w| filter_fn(w)).count(),
            system_ud.words.iter().filter(|w| filter_fn(w)).count(),
            alignment
                .matched_words
                .iter()
                .filter(|&&(gi, _)| filter_fn(&gold_ud.words[gi]))
                .count(),
        ),
        None => (
            gold_ud.words.len(),
            system_ud.words.len(),
            alignment.matched_words.len(),
        ),
    };

    let mut correct = 0usize;
    for &(gi, si) in &alignment.matched_words {
        let g = &gold_ud.words[gi];
        let s = &system_ud.words[si];
        if filter.is_none_or(|filter_fn| filter_fn(g)) && matches(g, s) {
            correct += 1;
        }
    }

    MetricScore::from_counts(gold_total, system_total, correct, Some(aligned_total))
}

fn beyond_end(words: &[UdWord], idx: usize, multiword_span_end: usize) -> bool {
    if idx >= words.len() {
        return true;
    }
    if words[idx].is_multiword {
        words[idx].span.start >= multiword_span_end
    } else {
        words[idx].span.end > multiword_span_end
    }
}

fn extend_end(word: &UdWord, multiword_span_end: usize) -> usize {
    if word.is_multiword && word.span.end > multiword_span_end {
        word.span.end
    } else {
        multiword_span_end
    }
}

fn find_multiword_span(
    gold_words: &[UdWord],
    system_words: &[UdWord],
    mut gi: usize,
    mut si: usize,
) -> (usize, usize, usize, usize) {
    let mut multiword_span_end = if gold_words[gi].is_multiword {
        if !system_words[si].is_multiword && system_words[si].span.start < gold_words[gi].span.start
        {
            si += 1;
        }
        gold_words[gi].span.end
    } else {
        if !gold_words[gi].is_multiword && gold_words[gi].span.start < system_words[si].span.start {
            gi += 1;
        }
        system_words[si].span.end
    };
    let (gs, ss) = (gi, si);

    while !beyond_end(gold_words, gi, multiword_span_end)
        || !beyond_end(system_words, si, multiword_span_end)
    {
        if gi < gold_words.len()
            && (si >= system_words.len()
                || gold_words[gi].span.start <= system_words[si].span.start)
        {
            multiword_span_end = extend_end(&gold_words[gi], multiword_span_end);
            gi += 1;
        } else {
            multiword_span_end = extend_end(&system_words[si], multiword_span_end);
            si += 1;
        }
    }

    (gs, ss, gi, si)
}

fn compute_lcs(gold_forms: &[String], system_forms: &[String]) -> Vec<Vec<usize>> {
    let gn = gold_forms.len();
    let sn = system_forms.len();
    let mut lcs = vec![vec![0usize; sn]; gn];
    for g in (0..gn).rev() {
        for s in (0..sn).rev() {
            let mut val = 0usize;
            if gold_forms[g] == system_forms[s] {
                let diag = if g + 1 < gn && s + 1 < sn {
                    lcs[g + 1][s + 1]
                } else {
                    0
                };
                val = 1 + diag;
            }
            if g + 1 < gn && lcs[g + 1][s] > val {
                val = lcs[g + 1][s];
            }
            if s + 1 < sn && lcs[g][s + 1] > val {
                val = lcs[g][s + 1];
            }
            lcs[g][s] = val;
        }
    }
    lcs
}

fn align_words(gold_words: &[UdWord], system_words: &[UdWord]) -> Alignment {
    let mut alignment = Alignment::new();
    let mut gi = 0usize;
    let mut si = 0usize;

    while gi < gold_words.len() && si < system_words.len() {
        if gold_words[gi].is_multiword || system_words[si].is_multiword {
            let (gs, ss, next_gi, next_si) = find_multiword_span(gold_words, system_words, gi, si);
            gi = next_gi;
            si = next_si;

            if si > ss && gi > gs {
                let gold_forms: Vec<String> = gold_words[gs..gi]
                    .iter()
                    .map(|w| w.form.to_lowercase())
                    .collect();
                let system_forms: Vec<String> = system_words[ss..si]
                    .iter()
                    .map(|w| w.form.to_lowercase())
                    .collect();
                let lcs = compute_lcs(&gold_forms, &system_forms);

                let gn = gi - gs;
                let sn = si - ss;
                let mut g = 0usize;
                let mut s = 0usize;
                while g < gn && s < sn {
                    if gold_forms[g] == system_forms[s] {
                        alignment.push(gs + g, ss + s);
                        g += 1;
                        s += 1;
                    } else if lcs[g][s] == if g + 1 < gn { lcs[g + 1][s] } else { 0 } {
                        g += 1;
                    } else {
                        s += 1;
                    }
                }
            }
        } else if gold_words[gi].span == system_words[si].span {
            alignment.push(gi, si);
            gi += 1;
            si += 1;
        } else if gold_words[gi].span.start <= system_words[si].span.start {
            gi += 1;
        } else {
            si += 1;
        }
    }

    // DD:DQ-41 — Guard debug-only table monotonicity checks so release builds compile cleanly.
    // DD:DQ-45 — Keep is_strictly_sorted under #[cfg(debug_assertions)] and wrap its debug_assert! calls.
    #[cfg(debug_assertions)]
    {
        debug_assert!(is_strictly_sorted(&CONTENT_DEPRELS));
        debug_assert!(is_strictly_sorted(&FUNCTIONAL_DEPRELS));
        debug_assert!(is_strictly_sorted(&UNIVERSAL_FEATURES));
    }

    alignment
}

#[cfg(debug_assertions)]
fn is_strictly_sorted(items: &[&str]) -> bool {
    items.windows(2).all(|w| w[0] < w[1])
}

fn eval_format_error(line: Option<usize>, message: impl Into<String>) -> UdpipeError {
    UdpipeError::Format {
        format: "conllu".to_string(),
        line,
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input_format::new_conllu_input_format;

    fn build_alignment_conllu(words: &[&str]) -> String {
        let mut lines = Vec::new();
        let mut num_words = 0usize;
        for w in words {
            let parts: Vec<&str> = w.split(' ').collect();
            if parts.len() == 1 {
                num_words += 1;
                let head = usize::from(num_words > 1);
                lines.push(format!(
                    "{num_words}\t{}\t_\t_\t_\t_\t{head}\t_\t_\t_",
                    parts[0]
                ));
            } else {
                lines.push(format!(
                    "{}-{}\t{}\t_\t_\t_\t_\t_\t_\t_\t_",
                    num_words + 1,
                    num_words + parts.len() - 1,
                    parts[0]
                ));
                for part in &parts[1..] {
                    num_words += 1;
                    let head = usize::from(num_words > 1);
                    lines.push(format!("{num_words}\t{part}\t_\t_\t_\t_\t{head}\t_\t_\t_"));
                }
            }
        }
        lines.push(String::new());
        lines.join("\n") + "\n"
    }

    #[test]
    fn matches_original_udpipe2_eval_test_alignment_suite() {
        // Mirrors TestAlignment in udpipe2_eval.py lines 577-597.
        assert!(matches!(
            Evaluator::evaluate_conllu(&build_alignment_conllu(&["a"]), &build_alignment_conllu(&["b"])),
            Err(UdpipeError::Format { ref format, .. }) if format == "conllu"
        ));

        let cases: [(&[&str], &[&str], usize); 13] = [
            (&["a"], &["a"], 1),
            (&["a", "b", "c"], &["a", "b", "c"], 3),
            (&["abc a b c"], &["a", "b", "c"], 3),
            (&["a", "bc b c", "d"], &["a", "b", "c", "d"], 4),
            (&["abcd a b c d"], &["ab a b", "cd c d"], 4),
            (&["abc a b c", "de d e"], &["a", "bcd b c d", "e"], 5),
            (&["abcd"], &["a", "b", "c", "d"], 0),
            (&["abc", "d"], &["a", "b", "c", "d"], 1),
            (&["a", "bc", "d"], &["a", "b", "c", "d"], 2),
            (&["a", "bc b c", "d"], &["a", "b", "cd"], 2),
            (
                &["abc a BX c", "def d EX f"],
                &["ab a b", "cd c d", "ef e f"],
                4,
            ),
            (&["ab a b", "cd bc d"], &["a", "bc", "d"], 2),
            (&["a", "bc b c", "d"], &["ab AX BX", "cd CX a"], 1),
        ];

        for (gold, system, expected_correct) in cases {
            let report = Evaluator::evaluate_conllu(
                &build_alignment_conllu(gold),
                &build_alignment_conllu(system),
            )
            .unwrap();
            assert_eq!(report.words.correct, expected_correct);
        }
    }

    #[test]
    fn evaluates_conllu_and_sentences_identically_and_rejects_errors() {
        let gold = "\
# sent_id = 1
1-2\tdel\t_\t_\t_\t_\t_\t_\t_\t_
1\tde\tde\tADP\tSPS00\t_\t3\tcase\t_\t_
2\tel\tel\tDET\tDA0MS0\tDefinite=Def|Gender=Masc|Number=Sing|PronType=Art\t3\tdet\t_\t_
3\tmundo\tmundo\tNOUN\tNCMS000\tGender=Masc|Number=Sing|CustomFeat=X\t0\troot\t_\t_
3.1\tghost\tghost\tVERB\t_\t_\t_\t_\t3:conj\t_
4\t.\t.\tPUNCT\tFp\t_\t3\tpunct\t_\t_

";
        let report_conllu = Evaluator::evaluate_conllu(gold, gold).unwrap();
        let mut reader = new_conllu_input_format("").unwrap();
        let parsed = reader.read_sentences(gold).unwrap();
        let report_sents = Evaluator::evaluate_sentences(&parsed, &parsed).unwrap();
        assert_eq!(report_conllu, report_sents);
        for (_, score) in report_conllu.metrics() {
            assert!((score.f1 - 1.0).abs() < 1e-12);
        }

        // EOF without trailing blank line is accepted.
        let trimmed = gold.trim_end_matches('\n');
        let report_eof = Evaluator::evaluate_conllu(trimmed, trimmed).unwrap();
        assert_eq!(report_eof, report_conllu);

        // Cycle rejection.
        let cycle = "1\ta\ta\tNOUN\t_\t_\t2\tdep\t_\t_\n2\tb\tb\tNOUN\t_\t_\t1\tdep\t_\t_\n\n";
        assert!(matches!(
            Evaluator::evaluate_conllu(cycle, cycle),
            Err(UdpipeError::Format { .. })
        ));

        // Multiple roots rejected by default, allowed when single_root = false.
        let multi_root =
            "1\ta\ta\tNOUN\t_\t_\t0\troot\t_\t_\n2\tb\tb\tNOUN\t_\t_\t0\troot\t_\t_\n\n";
        assert!(matches!(
            Evaluator::evaluate_conllu(multi_root, multi_root),
            Err(UdpipeError::Format { .. })
        ));
        let ok_multi = Evaluator::evaluate_conllu_with_options(
            multi_root,
            multi_root,
            &EvaluationOptions::new().with_single_root(false),
        )
        .unwrap();
        assert!((ok_multi.las.f1 - 1.0).abs() < 1e-12);
    }

    type GoldenMetricTuple = (
        &'static str,
        usize,
        usize,
        usize,
        Option<usize>,
        f64,
        f64,
        f64,
        Option<f64>,
    );

    fn assert_matches_golden(report: &EvaluationReport, expected: &[GoldenMetricTuple; 13]) {
        let eps = 1e-9;
        for &(name, c, g, s, a, p, r, f1, aa) in expected {
            let actual = report.metric(name).unwrap();
            assert_eq!(actual.correct, c, "{name} correct");
            assert_eq!(actual.gold_total, g, "{name} gold_total");
            assert_eq!(actual.system_total, s, "{name} system_total");
            assert_eq!(actual.aligned_total, a, "{name} aligned_total");
            assert!((actual.precision - p).abs() < eps, "{name} precision");
            assert!((actual.recall - r).abs() < eps, "{name} recall");
            assert!((actual.f1 - f1).abs() < eps, "{name} f1");
            match (actual.aligned_accuracy, aa) {
                (Some(lhs), Some(rhs)) => {
                    assert!((lhs - rhs).abs() < eps, "{name} aligned_accuracy")
                }
                (None, None) => {}
                (lhs, rhs) => panic!("{name} aligned_accuracy mismatch: {lhs:?} vs {rhs:?}"),
            }
        }
    }

    #[test]
    fn matches_original_udpipe2_eval_golden_metrics_and_tables() {
        // Case 1: Perfect Czech MWT + empty node + language-specific FEATS ignored.
        let gold_1 = "\
# sent_id = 1
1-2\tabychom\t_\t_\t_\t_\t_\t_\t_\t_
1\taby\taby\tSCONJ\tJ,-------------\t_\t3\tmark\t_\t_
2\tbychom\tbýt\tAUX\tVc-P---1-------\tMood=Cnd|Number=Plur|Person=1|VerbForm=Fin\t3\taux\t_\t_
3\tpřišli\tpřijít\tVERB\tVpMP---XR-AA---\tAnimacy=Anim|Gender=Masc|Number=Plur|Polarity=Pos|Tense=Past|VerbForm=Part|Voice=Act|Style=Coll\t0\troot\t_\t_
3.1\tpřišli\tpřijít\tVERB\t_\t_\t_\t_\t3:conj\t_
4\t.\t.\tPUNCT\tZ:-------------\t_\t3\tpunct\t_\t_

";
        let sys_1 = "\
# sent_id = 1
1-2\tabychom\t_\t_\t_\t_\t_\t_\t_\t_
1\taby\taby\tSCONJ\tJ,-------------\t_\t3\tmark\t_\t_
2\tbychom\tbýt\tAUX\tVc-P---1-------\tMood=Cnd|Number=Plur|Person=1|VerbForm=Fin\t3\taux\t_\t_
3\tpřišli\tpřijít\tVERB\tVpMP---XR-AA---\tAnimacy=Anim|Gender=Masc|Number=Plur|Polarity=Pos|Tense=Past|VerbForm=Part|Voice=Act|Style=Arch\t0\troot\t_\t_
4\t.\t.\tPUNCT\tZ:-------------\t_\t3\tpunct\t_\t_

";
        let rep_1 = Evaluator::evaluate_conllu(gold_1, sys_1).unwrap();
        assert_matches_golden(
            &rep_1,
            &[
                ("Tokens", 3, 3, 3, None, 1.0, 1.0, 1.0, None),
                ("Sentences", 1, 1, 1, None, 1.0, 1.0, 1.0, None),
                ("Words", 4, 4, 4, None, 1.0, 1.0, 1.0, None),
                ("UPOS", 4, 4, 4, Some(4), 1.0, 1.0, 1.0, Some(1.0)),
                ("XPOS", 4, 4, 4, Some(4), 1.0, 1.0, 1.0, Some(1.0)),
                ("UFeats", 4, 4, 4, Some(4), 1.0, 1.0, 1.0, Some(1.0)),
                ("AllTags", 4, 4, 4, Some(4), 1.0, 1.0, 1.0, Some(1.0)),
                ("Lemmas", 4, 4, 4, Some(4), 1.0, 1.0, 1.0, Some(1.0)),
                ("UAS", 4, 4, 4, Some(4), 1.0, 1.0, 1.0, Some(1.0)),
                ("LAS", 4, 4, 4, Some(4), 1.0, 1.0, 1.0, Some(1.0)),
                ("CLAS", 1, 1, 1, Some(1), 1.0, 1.0, 1.0, Some(1.0)),
                ("MLAS", 1, 1, 1, Some(1), 1.0, 1.0, 1.0, Some(1.0)),
                ("BLEX", 1, 1, 1, Some(1), 1.0, 1.0, 1.0, Some(1.0)),
            ],
        );

        // Case 2: Tokenization/sentence mismatch + Unicode Zs (U+00A0) space removal.
        let gold_2 = "\
1\t10\u{00a0}000\t10000\tNUM\tCD\tNumType=Card\t2\tnummod\t_\t_
2\tcats\tcat\tNOUN\tNNS\tNumber=Plur\t0\troot\t_\t_

1\tran\trun\tVERB\tVBD\tTense=Past\t0\troot\t_\t_
2\t.\t.\tPUNCT\t.\t_\t1\tpunct\t_\t_

";
        let sys_2 = "\
1\t10\t10\tNUM\tCD\tNumType=Card\t3\tnummod\t_\t_
2\t000\t000\tNUM\tCD\tNumType=Card\t1\tflat\t_\t_
3\tcats\tcat\tNOUN\tNNS\tNumber=Plur\t4\tnsubj\t_\t_
4\tran\trun\tVERB\tVBD\tTense=Past\t0\troot\t_\t_
5\t.\t.\tPUNCT\t.\t_\t4\tpunct\t_\t_

";
        let rep_2 = Evaluator::evaluate_conllu(gold_2, sys_2).unwrap();
        assert_matches_golden(
            &rep_2,
            &[
                ("Tokens", 3, 4, 5, None, 0.6, 0.75, 2.0 / 3.0, None),
                ("Sentences", 0, 2, 1, None, 0.0, 0.0, 0.0, None),
                ("Words", 3, 4, 5, None, 0.6, 0.75, 2.0 / 3.0, None),
                ("UPOS", 3, 4, 5, Some(3), 0.6, 0.75, 2.0 / 3.0, Some(1.0)),
                ("XPOS", 3, 4, 5, Some(3), 0.6, 0.75, 2.0 / 3.0, Some(1.0)),
                ("UFeats", 3, 4, 5, Some(3), 0.6, 0.75, 2.0 / 3.0, Some(1.0)),
                ("AllTags", 3, 4, 5, Some(3), 0.6, 0.75, 2.0 / 3.0, Some(1.0)),
                ("Lemmas", 3, 4, 5, Some(3), 0.6, 0.75, 2.0 / 3.0, Some(1.0)),
                (
                    "UAS",
                    2,
                    4,
                    5,
                    Some(3),
                    0.4,
                    0.5,
                    4.0 / 9.0,
                    Some(2.0 / 3.0),
                ),
                (
                    "LAS",
                    2,
                    4,
                    5,
                    Some(3),
                    0.4,
                    0.5,
                    4.0 / 9.0,
                    Some(2.0 / 3.0),
                ),
                (
                    "CLAS",
                    1,
                    3,
                    4,
                    Some(2),
                    0.25,
                    1.0 / 3.0,
                    2.0 / 7.0,
                    Some(0.5),
                ),
                (
                    "MLAS",
                    1,
                    3,
                    4,
                    Some(2),
                    0.25,
                    1.0 / 3.0,
                    2.0 / 7.0,
                    Some(0.5),
                ),
                (
                    "BLEX",
                    1,
                    3,
                    4,
                    Some(2),
                    0.25,
                    1.0 / 3.0,
                    2.0 / 7.0,
                    Some(0.5),
                ),
            ],
        );

        // Case 3: Multiword token split error + case-insensitive LCS alignment + DEPREL subtype.
        let gold_3 = "\
1-2\tdel\t_\t_\t_\t_\t_\t_\t_\t_
1\tde\tde\tADP\tSPS\t_\t3\tcase\t_\t_
2\tel\tel\tDET\tDA0\tDefinite=Def|Number=Sing\t3\tdet\t_\t_
3\tmundo\tmundo\tNOUN\tNCMS\tGender=Masc|Number=Sing\t0\troot\t_\t_
4-5\tal\t_\t_\t_\t_\t_\t_\t_\t_
4\ta\ta\tADP\tSPS\t_\t6\tcase\t_\t_
5\tel\tel\tDET\tDA0\tDefinite=Def|Number=Sing\t6\tdet\t_\t_
6\tsol\tsol\tNOUN\tNCMS\tGender=Masc|Number=Sing\t3\tnmod\t_\t_

";
        let sys_3 = "\
1\tdel\tdel\tADP\tSPS\t_\t2\tcase\t_\t_
2\tmundo\tmundo\tNOUN\tNCMS\tGender=Masc|Number=Sing\t0\troot\t_\t_
3-4\tal\t_\t_\t_\t_\t_\t_\t_\t_
3\ta\ta\tADP\tSPS\t_\t5\tcase\t_\t_
4\tEL\tel\tDET\tDA0\tDefinite=Def|Number=Sing\t5\tdet\t_\t_
5\tsol\tsol\tNOUN\tNCMS\tGender=Masc|Number=Sing\t2\tnmod:poss\t_\t_

";
        let rep_3 = Evaluator::evaluate_conllu(gold_3, sys_3).unwrap();
        assert_matches_golden(
            &rep_3,
            &[
                ("Tokens", 4, 4, 4, None, 1.0, 1.0, 1.0, None),
                ("Sentences", 1, 1, 1, None, 1.0, 1.0, 1.0, None),
                ("Words", 4, 6, 5, None, 0.8, 2.0 / 3.0, 8.0 / 11.0, None),
                (
                    "UPOS",
                    4,
                    6,
                    5,
                    Some(4),
                    0.8,
                    2.0 / 3.0,
                    8.0 / 11.0,
                    Some(1.0),
                ),
                (
                    "XPOS",
                    4,
                    6,
                    5,
                    Some(4),
                    0.8,
                    2.0 / 3.0,
                    8.0 / 11.0,
                    Some(1.0),
                ),
                (
                    "UFeats",
                    4,
                    6,
                    5,
                    Some(4),
                    0.8,
                    2.0 / 3.0,
                    8.0 / 11.0,
                    Some(1.0),
                ),
                (
                    "AllTags",
                    4,
                    6,
                    5,
                    Some(4),
                    0.8,
                    2.0 / 3.0,
                    8.0 / 11.0,
                    Some(1.0),
                ),
                (
                    "Lemmas",
                    4,
                    6,
                    5,
                    Some(4),
                    0.8,
                    2.0 / 3.0,
                    8.0 / 11.0,
                    Some(1.0),
                ),
                (
                    "UAS",
                    4,
                    6,
                    5,
                    Some(4),
                    0.8,
                    2.0 / 3.0,
                    8.0 / 11.0,
                    Some(1.0),
                ),
                (
                    "LAS",
                    4,
                    6,
                    5,
                    Some(4),
                    0.8,
                    2.0 / 3.0,
                    8.0 / 11.0,
                    Some(1.0),
                ),
                ("CLAS", 2, 2, 2, Some(2), 1.0, 1.0, 1.0, Some(1.0)),
                ("MLAS", 1, 2, 2, Some(2), 0.5, 0.5, 0.5, Some(0.5)),
                ("BLEX", 2, 2, 2, Some(2), 1.0, 1.0, 1.0, Some(1.0)),
            ],
        );

        // Case 4: Partial errors in XPOS/UFeats/Lemmas (gold "_" wildcard)/UAS/MLAS/BLEX + exact tables.
        let gold_4 = "\
1\tThe\tthe\tDET\tDT\tDefinite=Def|PronType=Art\t2\tdet\t_\t_
2\tdogs\tdog\tNOUN\tNNS\tNumber=Plur\t4\tnsubj:pass\t_\t_
3\twere\tbe\tAUX\tVBD\tMood=Ind|Tense=Past|VerbForm=Fin\t4\taux:pass\t_\t_
4\tseen\tsee\tVERB\tVBN\tTense=Past|VerbForm=Part\t0\troot\t_\t_
5\tby\t_\tADP\tIN\t_\t6\tcase\t_\t_
6\tAlice\tAlice\tPROPN\tNNP\tNumber=Sing\t4\tobl:agent\t_\t_
7\t.\t.\tPUNCT\t.\t_\t4\tpunct\t_\t_

";
        let sys_4 = "\
1\tThe\tthe\tDET\tDT\tDefinite=Def|PronType=Art\t2\tdet\t_\t_
2\tdogs\tdog\tNOUN\tNN\tNumber=Sing\t4\tnsubj\t_\t_
3\twere\tbe\tAUX\tVBD\tMood=Ind|Tense=Past|VerbForm=Fin\t4\taux\t_\t_
4\tseen\twatch\tVERB\tVBN\tTense=Past|VerbForm=Part\t0\troot\t_\t_
5\tby\tby_anything\tADP\tIN\t_\t6\tcase\t_\t_
6\tAlice\tAlice\tPROPN\tNNP\tNumber=Sing\t4\tobl\t_\t_
7\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_

";
        let rep_4 = Evaluator::evaluate_conllu(gold_4, sys_4).unwrap();
        assert_matches_golden(
            &rep_4,
            &[
                ("Tokens", 7, 7, 7, None, 1.0, 1.0, 1.0, None),
                ("Sentences", 1, 1, 1, None, 1.0, 1.0, 1.0, None),
                ("Words", 7, 7, 7, None, 1.0, 1.0, 1.0, None),
                ("UPOS", 7, 7, 7, Some(7), 1.0, 1.0, 1.0, Some(1.0)),
                (
                    "XPOS",
                    6,
                    7,
                    7,
                    Some(7),
                    6.0 / 7.0,
                    6.0 / 7.0,
                    6.0 / 7.0,
                    Some(6.0 / 7.0),
                ),
                (
                    "UFeats",
                    6,
                    7,
                    7,
                    Some(7),
                    6.0 / 7.0,
                    6.0 / 7.0,
                    6.0 / 7.0,
                    Some(6.0 / 7.0),
                ),
                (
                    "AllTags",
                    6,
                    7,
                    7,
                    Some(7),
                    6.0 / 7.0,
                    6.0 / 7.0,
                    6.0 / 7.0,
                    Some(6.0 / 7.0),
                ),
                (
                    "Lemmas",
                    6,
                    7,
                    7,
                    Some(7),
                    6.0 / 7.0,
                    6.0 / 7.0,
                    6.0 / 7.0,
                    Some(6.0 / 7.0),
                ),
                (
                    "UAS",
                    6,
                    7,
                    7,
                    Some(7),
                    6.0 / 7.0,
                    6.0 / 7.0,
                    6.0 / 7.0,
                    Some(6.0 / 7.0),
                ),
                (
                    "LAS",
                    6,
                    7,
                    7,
                    Some(7),
                    6.0 / 7.0,
                    6.0 / 7.0,
                    6.0 / 7.0,
                    Some(6.0 / 7.0),
                ),
                ("CLAS", 3, 3, 3, Some(3), 1.0, 1.0, 1.0, Some(1.0)),
                (
                    "MLAS",
                    2,
                    3,
                    3,
                    Some(3),
                    2.0 / 3.0,
                    2.0 / 3.0,
                    2.0 / 3.0,
                    Some(2.0 / 3.0),
                ),
                (
                    "BLEX",
                    2,
                    3,
                    3,
                    Some(3),
                    2.0 / 3.0,
                    2.0 / 3.0,
                    2.0 / 3.0,
                    Some(2.0 / 3.0),
                ),
            ],
        );

        let expected_v = "\
Metric     | Precision |    Recall |  F1 Score | AligndAcc
-----------+-----------+-----------+-----------+-----------
Tokens     |    100.00 |    100.00 |    100.00 |
Sentences  |    100.00 |    100.00 |    100.00 |
Words      |    100.00 |    100.00 |    100.00 |
UPOS       |    100.00 |    100.00 |    100.00 |    100.00
XPOS       |     85.71 |     85.71 |     85.71 |     85.71
UFeats     |     85.71 |     85.71 |     85.71 |     85.71
AllTags    |     85.71 |     85.71 |     85.71 |     85.71
Lemmas     |     85.71 |     85.71 |     85.71 |     85.71
UAS        |     85.71 |     85.71 |     85.71 |     85.71
LAS        |     85.71 |     85.71 |     85.71 |     85.71
CLAS       |    100.00 |    100.00 |    100.00 |    100.00
MLAS       |     66.67 |     66.67 |     66.67 |     66.67
BLEX       |     66.67 |     66.67 |     66.67 |     66.67
";
        assert_eq!(rep_4.format_table(), expected_v);

        let expected_c = "\
Metric     | Correct   |      Gold | Predicted | Aligned
-----------+-----------+-----------+-----------+-----------
Tokens     |         7 |         7 |         7 |          
Sentences  |         1 |         1 |         1 |          
Words      |         7 |         7 |         7 |         7
UPOS       |         7 |         7 |         7 |         7
XPOS       |         6 |         7 |         7 |         7
UFeats     |         6 |         7 |         7 |         7
AllTags    |         6 |         7 |         7 |         7
Lemmas     |         6 |         7 |         7 |         7
UAS        |         6 |         7 |         7 |         7
LAS        |         6 |         7 |         7 |         7
CLAS       |         3 |         3 |         3 |         3
MLAS       |         2 |         3 |         3 |         3
BLEX       |         2 |         3 |         3 |         3
";
        assert_eq!(rep_4.format_counts_table(), expected_c);

        // Case 5: Missing HEAD ("_") and multiple roots (single_root = false).
        let gold_5 = "\
1\tOne\tone\tNUM\tCD\tNumType=Card\t0\troot\t_\t_
2\tTwo\ttwo\tNUM\tCD\tNumType=Card\t0\troot\t_\t_
3\tThree\tthree\tNUM\tCD\tNumType=Card\t_\tdep\t_\t_

";
        let sys_5 = "\
1\tOne\tone\tNUM\tCD\tNumType=Card\t0\troot\t_\t_
2\tTwo\ttwo\tNUM\tCD\tNumType=Card\t1\tconj\t_\t_
3\tThree\tthree\tNUM\tCD\tNumType=Card\t_\tdep\t_\t_

";
        let rep_5 = Evaluator::evaluate_conllu_with_options(
            gold_5,
            sys_5,
            &EvaluationOptions::new().with_single_root(false),
        )
        .unwrap();
        assert_matches_golden(
            &rep_5,
            &[
                ("Tokens", 3, 3, 3, None, 1.0, 1.0, 1.0, None),
                ("Sentences", 1, 1, 1, None, 1.0, 1.0, 1.0, None),
                ("Words", 3, 3, 3, None, 1.0, 1.0, 1.0, None),
                ("UPOS", 3, 3, 3, Some(3), 1.0, 1.0, 1.0, Some(1.0)),
                ("XPOS", 3, 3, 3, Some(3), 1.0, 1.0, 1.0, Some(1.0)),
                ("UFeats", 3, 3, 3, Some(3), 1.0, 1.0, 1.0, Some(1.0)),
                ("AllTags", 3, 3, 3, Some(3), 1.0, 1.0, 1.0, Some(1.0)),
                ("Lemmas", 3, 3, 3, Some(3), 1.0, 1.0, 1.0, Some(1.0)),
                (
                    "UAS",
                    1,
                    3,
                    3,
                    Some(3),
                    1.0 / 3.0,
                    1.0 / 3.0,
                    1.0 / 3.0,
                    Some(1.0 / 3.0),
                ),
                (
                    "LAS",
                    1,
                    3,
                    3,
                    Some(3),
                    1.0 / 3.0,
                    1.0 / 3.0,
                    1.0 / 3.0,
                    Some(1.0 / 3.0),
                ),
                (
                    "CLAS",
                    1,
                    3,
                    3,
                    Some(3),
                    1.0 / 3.0,
                    1.0 / 3.0,
                    1.0 / 3.0,
                    Some(1.0 / 3.0),
                ),
                (
                    "MLAS",
                    1,
                    3,
                    3,
                    Some(3),
                    1.0 / 3.0,
                    1.0 / 3.0,
                    1.0 / 3.0,
                    Some(1.0 / 3.0),
                ),
                (
                    "BLEX",
                    1,
                    3,
                    3,
                    Some(3),
                    1.0 / 3.0,
                    1.0 / 3.0,
                    1.0 / 3.0,
                    Some(1.0 / 3.0),
                ),
            ],
        );
    }
}
