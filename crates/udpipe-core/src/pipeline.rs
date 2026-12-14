//! Unidirectional batch-aligned pipeline orchestration and model backend contracts.
//!
//! Aligns the external `ufal.udpipe.Pipeline` surface with an internal single-pass
//! batch execution model (`InputFormat -> Tokenizer -> Annotator(AnnotationTasks) -> OutputFormat`)
//! so shared neural encoders run once per batch even when tagging and parsing are both active.

// DD:DQ-5 — Execute requested annotation tasks in a single unidirectional batch pass.
// DD:DQ-6 — Preserve ufal.udpipe Pipeline constructor, DEFAULT/NONE constants, and ergonomics.
// DD:DQ-14 — Mark public configuration structs #[non_exhaustive] for forward compatibility.
// DD:DQ-22 — Define AnnotationTasks, AnnotatorOptions, Tokenizer, Annotator, ModelBackend, and Pipeline.
// DD:term:model-backend — Abstract tokenizer and batch annotation behind a Send + Sync backend trait.

use std::io::Write;

use udpipe_resf_infra::{NamedValues, UdpipeError, UdpipeResult};

use crate::input_format::{InputFormat, new_input_format};
use crate::output_format::new_output_format;
use crate::sentence::Sentence;

/// Bitmask-style task selector passed to [`Annotator::annotate_batch`] and
/// [`ModelBackend::annotate_batch`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AnnotationTasks {
    /// Whether POS/morphological tagging (`UPOS`, `XPOS`, `FEATS`) is requested.
    pub tag: bool,
    /// Whether lemmatization (`LEMMA`) is requested.
    pub lemma: bool,
    /// Whether dependency parsing (`HEAD`, `DEPREL`) is requested.
    pub parse: bool,
}

impl AnnotationTasks {
    /// No annotation tasks active.
    pub const NONE: Self = Self {
        tag: false,
        lemma: false,
        parse: false,
    };

    /// Tagging and lemmatization active without dependency parsing.
    pub const TAG_AND_LEMMA: Self = Self {
        tag: true,
        lemma: true,
        parse: false,
    };

    /// Dependency parsing active without tagging or lemmatization.
    pub const PARSE: Self = Self {
        tag: false,
        lemma: false,
        parse: true,
    };

    /// All annotation tasks (`tag`, `lemma`, and `parse`) active together.
    pub const ALL: Self = Self {
        tag: true,
        lemma: true,
        parse: true,
    };

    /// Creates an [`AnnotationTasks`] with explicit flags.
    #[must_use]
    pub const fn new(tag: bool, lemma: bool, parse: bool) -> Self {
        Self { tag, lemma, parse }
    }

    /// Returns `true` when no annotation task is enabled.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        !self.tag && !self.lemma && !self.parse
    }

    /// Returns the union of two task sets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self {
            tag: self.tag || other.tag,
            lemma: self.lemma || other.lemma,
            parse: self.parse || other.parse,
        }
    }

    /// Parses UDPipe `tagger` and `parser` pipeline option strings into an
    /// [`AnnotationTasks`] mask and parsed [`AnnotatorOptions`].
    pub fn from_pipeline_options(
        tagger: &str,
        parser: &str,
    ) -> UdpipeResult<(Self, AnnotatorOptions)> {
        let (tag_active, tagger_opts) = if tagger == Pipeline::NONE {
            (false, NamedValues::new())
        } else {
            (true, NamedValues::parse(tagger)?)
        };

        let (parse_active, parser_opts) = if parser == Pipeline::NONE {
            (false, NamedValues::new())
        } else {
            (true, NamedValues::parse(parser)?)
        };

        let tasks = Self {
            tag: tag_active,
            lemma: tag_active,
            parse: parse_active,
        };
        Ok((tasks, AnnotatorOptions::new(tagger_opts, parser_opts)))
    }
}

/// Parsed `NamedValues` options forwarded to [`Annotator`] / [`ModelBackend`].
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AnnotatorOptions {
    tagger: NamedValues,
    parser: NamedValues,
}

impl AnnotatorOptions {
    /// Creates [`AnnotatorOptions`] from parsed tagger and parser option maps.
    #[must_use]
    pub const fn new(tagger: NamedValues, parser: NamedValues) -> Self {
        Self { tagger, parser }
    }

    /// Returns parsed tagger options.
    #[must_use]
    pub const fn tagger(&self) -> &NamedValues {
        &self.tagger
    }

    /// Returns parsed parser options.
    #[must_use]
    pub const fn parser(&self) -> &NamedValues {
        &self.parser
    }

    /// Returns a mutable reference to tagger options.
    pub const fn tagger_mut(&mut self) -> &mut NamedValues {
        &mut self.tagger
    }

    /// Returns a mutable reference to parser options.
    pub const fn parser_mut(&mut self) -> &mut NamedValues {
        &mut self.parser
    }
}

/// Thread-safe tokenizer factory boundary implemented by downstream tokenizer models.
pub trait Tokenizer: Send + Sync {
    /// Instantiates a streaming [`InputFormat`] tokenizer configured with `options`.
    fn new_tokenizer(&self, options: &str) -> UdpipeResult<Box<dyn InputFormat>>;
}

/// Thread-safe batch annotator boundary implemented by downstream neural models.
pub trait Annotator: Send + Sync {
    /// Annotates a batch of sentences in place for all active flags in `tasks`.
    fn annotate_batch(
        &self,
        sentences: &mut [Sentence],
        tasks: AnnotationTasks,
        options: &AnnotatorOptions,
    ) -> UdpipeResult<()>;
}

/// Unified thread-safe model backend connecting [`Pipeline`] to downstream
/// tokenizer and neural annotator crates.
pub trait ModelBackend: Send + Sync {
    /// Instantiates a streaming [`InputFormat`] tokenizer configured with `options`.
    fn new_tokenizer(&self, options: &str) -> UdpipeResult<Box<dyn InputFormat>>;

    /// Annotates a batch of sentences in place for all active flags in `tasks`.
    fn annotate_batch(
        &self,
        sentences: &mut [Sentence],
        tasks: AnnotationTasks,
        options: &AnnotatorOptions,
    ) -> UdpipeResult<()>;

    /// Returns `true` if this backend provides a tokenizer.
    fn supports_tokenizer(&self) -> bool {
        false
    }

    /// Returns `true` if this backend supports every enabled flag in `tasks`.
    fn supports_tasks(&self, tasks: AnnotationTasks) -> bool {
        tasks.is_empty()
    }
}

/// Format-conversion-only [`ModelBackend`] that provides neither tokenization nor annotation.
///
/// Requesting a tokenizer or any active [`AnnotationTasks`] returns [`UdpipeError::Model`].
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopModelBackend;

impl ModelBackend for NoopModelBackend {
    fn new_tokenizer(&self, _options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
        Err(UdpipeError::Model(
            "NoopModelBackend does not provide a tokenizer".to_string(),
        ))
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
                "NoopModelBackend does not support annotation tasks".to_string(),
            ))
        }
    }

    fn supports_tokenizer(&self) -> bool {
        false
    }

    fn supports_tasks(&self, tasks: AnnotationTasks) -> bool {
        tasks.is_empty()
    }
}

#[derive(Debug, Clone)]
enum InputSpec {
    Tokenizer(String),
    Format(String),
}

// DD:DQ-90 — Document Pipeline thread safety, determinism, upstream differences, and runnable example.
/// Orchestrates tokenization, batch neural annotation, and formatted output over a [`ModelBackend`].
///
/// Corresponds to `ufal.udpipe.Pipeline`. Formats, options, and backend capabilities are
/// validated eagerly in [`Pipeline::new`]. Each call to [`Pipeline::process`] or
/// [`Pipeline::process_to_writer`] allocates fresh streaming reader/writer instances.
///
/// # Thread Safety
///
/// `Pipeline` is `Send + Sync` whenever its borrowed [`ModelBackend`] is `Send + Sync`,
/// allowing one configured pipeline to process independent inputs concurrently across threads.
///
/// # Determinism
///
/// Given a deterministic backend, identical inputs produce byte-identical outputs regardless
/// of concurrent callers.
///
/// # Differences from Upstream
///
/// Unlike C++/Python `ufal.udpipe.Pipeline`, errors return [`UdpipeResult`] instead of
/// populating a mutable `ProcessingError` parameter, and tagging plus dependency parsing
/// execute in a single [`ModelBackend::annotate_batch`] pass per batch.
///
/// # Examples
///
/// ```rust
/// use udpipe_resf_core::{NoopModelBackend, Pipeline};
///
/// # fn main() -> udpipe_resf_infra::UdpipeResult<()> {
/// let backend = NoopModelBackend;
/// let pipeline = Pipeline::new(&backend, "horizontal", Pipeline::NONE, Pipeline::NONE, "vertical")?;
/// let vertical = pipeline.process("Hello world\n")?;
/// assert_eq!(vertical, "Hello\nworld\n\n");
/// # Ok(())
/// # }
/// ```
pub struct Pipeline<'a> {
    model: &'a dyn ModelBackend,
    input: InputSpec,
    tasks: AnnotationTasks,
    annotator_options: AnnotatorOptions,
    output: String,
    immediate: bool,
    document_id: String,
}

impl<'a> Pipeline<'a> {
    /// Default component option string (`""`), matching `ufal.udpipe.Pipeline.DEFAULT`.
    pub const DEFAULT: &'static str = "";
    /// Disabled component sentinel (`"none"`), matching `ufal.udpipe.Pipeline.NONE`.
    pub const NONE: &'static str = "none";

    // DD:DQ-24 — Eagerly validate backend capabilities in Pipeline::new and keep Pipeline Send + Sync with immediate block splitting.
    // DD:DQ-90 — Document Pipeline::new arguments and exact error variants.
    /// Constructs and eagerly validates a UDPipe [`Pipeline`].
    ///
    /// # Arguments
    ///
    /// * `model` — Backend providing optional tokenization and annotation.
    /// * `input` — `""` defaults to `"conllu"`; `"tokenize"`, `"tokenizer"`, and
    ///   `"tokenizer=<opts>"` delegate to [`ModelBackend::new_tokenizer`]; any other value
    ///   is validated through [`new_input_format`].
    /// * `tagger` / `parser` — [`Self::NONE`] disables the stage; [`Self::DEFAULT`] or a
    ///   [`NamedValues`] option string activates the corresponding [`AnnotationTasks`] flags.
    /// * `output` — `""` defaults to `"conllu"`; any other value is validated via
    ///   [`new_output_format`].
    ///
    /// # Errors
    ///
    /// * Returns [`UdpipeError::InvalidOption`] if `input`, `tagger`, `parser`, or `output`
    ///   contains an unrecognized format or malformed option syntax.
    /// * Returns [`UdpipeError::Model`] if tokenization or annotation tasks are requested
    ///   but not supported by `model`.
    pub fn new(
        model: &'a dyn ModelBackend,
        input: &str,
        tagger: &str,
        parser: &str,
        output: &str,
    ) -> UdpipeResult<Self> {
        let input_spec = if input.is_empty() {
            InputSpec::Format("conllu".to_string())
        } else if input == "tokenize" || input == "tokenizer" {
            InputSpec::Tokenizer(String::new())
        } else if let Some(opts) = input.strip_prefix("tokenizer=") {
            InputSpec::Tokenizer(opts.to_string())
        } else {
            InputSpec::Format(input.to_string())
        };

        match &input_spec {
            InputSpec::Tokenizer(opts) => {
                let _ = NamedValues::parse(opts)?;
                if !model.supports_tokenizer() {
                    return Err(UdpipeError::Model(
                        "requested tokenizer input, but the model backend does not provide a tokenizer"
                            .to_string(),
                    ));
                }
            }
            InputSpec::Format(spec) => {
                let _ = new_input_format(spec)?;
            }
        }

        let (tasks, annotator_options) = AnnotationTasks::from_pipeline_options(tagger, parser)?;
        if !tasks.is_empty() && !model.supports_tasks(tasks) {
            return Err(UdpipeError::Model(
                "model backend does not support the requested annotation tasks".to_string(),
            ));
        }

        let output_spec = if output.is_empty() {
            "conllu".to_string()
        } else {
            output.to_string()
        };
        let _ = new_output_format(&output_spec)?;

        Ok(Self {
            model,
            input: input_spec,
            tasks,
            annotator_options,
            output: output_spec,
            immediate: false,
            document_id: String::new(),
        })
    }

    /// Enables or disables immediate (per-block/paragraph) streaming mode.
    pub fn set_immediate(&mut self, immediate: bool) {
        self.immediate = immediate;
    }

    /// Sets the document identifier passed to [`InputFormat::reset_document`].
    pub fn set_document_id(&mut self, document_id: impl Into<String>) {
        self.document_id = document_id.into();
    }

    /// Returns whether immediate streaming mode is enabled.
    #[must_use]
    pub const fn is_immediate(&self) -> bool {
        self.immediate
    }

    /// Returns the configured document identifier.
    #[must_use]
    pub fn document_id(&self) -> &str {
        &self.document_id
    }

    /// Returns the active [`AnnotationTasks`] mask.
    #[must_use]
    pub const fn tasks(&self) -> AnnotationTasks {
        self.tasks
    }

    /// Returns the parsed [`AnnotatorOptions`].
    #[must_use]
    pub const fn annotator_options(&self) -> &AnnotatorOptions {
        &self.annotator_options
    }

    /// Processes `text` through the configured pipeline and returns serialized UTF-8 output.
    ///
    /// # Errors
    ///
    /// Propagates [`UdpipeError::Format`], [`UdpipeError::Model`], [`UdpipeError::Tensor`],
    /// [`UdpipeError::InvalidOption`], [`UdpipeError::Io`], or [`UdpipeError::Unicode`] if
    /// reading, annotation, or serialization fails.
    pub fn process(&self, text: &str) -> UdpipeResult<String> {
        let mut buf = Vec::new();
        self.process_to_writer(text, &mut buf)?;
        String::from_utf8(buf).map_err(|err| UdpipeError::Unicode(err.to_string()))
    }

    /// Processes `text` through the configured pipeline and streams serialized output to `writer`.
    ///
    /// # Errors
    ///
    /// Propagates [`UdpipeError::Format`], [`UdpipeError::Model`], [`UdpipeError::Tensor`],
    /// [`UdpipeError::InvalidOption`], or [`UdpipeError::Io`] if input parsing, model
    /// annotation, or writing to `writer` fails.
    pub fn process_to_writer(&self, text: &str, writer: &mut dyn Write) -> UdpipeResult<()> {
        let mut reader = match &self.input {
            InputSpec::Tokenizer(opts) => self.model.new_tokenizer(opts)?,
            InputSpec::Format(spec) => new_input_format(spec)?,
        };
        let doc_id = if self.document_id.is_empty() {
            None
        } else {
            Some(self.document_id.as_str())
        };
        reader.reset_document(doc_id);

        let mut out = new_output_format(&self.output)?;

        if self.immediate {
            for block in reader.split_immediate_blocks(text) {
                let mut sentences = reader.read_sentences(block)?;
                if !sentences.is_empty() && !self.tasks.is_empty() {
                    self.model.annotate_batch(
                        &mut sentences,
                        self.tasks,
                        &self.annotator_options,
                    )?;
                }
                for sentence in &sentences {
                    out.write_sentence(sentence, writer)?;
                }
            }
        } else {
            let mut sentences = reader.read_sentences(text)?;
            if !sentences.is_empty() && !self.tasks.is_empty() {
                self.model
                    .annotate_batch(&mut sentences, self.tasks, &self.annotator_options)?;
            }
            for sentence in &sentences {
                out.write_sentence(sentence, writer)?;
            }
        }

        out.finish_document(writer)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    struct MockBackend {
        tokenizer_supported: bool,
        supported_tasks: AnnotationTasks,
        batch_calls: AtomicUsize,
        batch_sizes: Mutex<Vec<usize>>,
        last_tasks: Mutex<Option<AnnotationTasks>>,
        last_tokenizer_opts: Mutex<Option<String>>,
    }

    impl MockBackend {
        fn full() -> Self {
            Self {
                tokenizer_supported: true,
                supported_tasks: AnnotationTasks::ALL,
                batch_calls: AtomicUsize::new(0),
                batch_sizes: Mutex::new(Vec::new()),
                last_tasks: Mutex::new(None),
                last_tokenizer_opts: Mutex::new(None),
            }
        }
    }

    impl ModelBackend for MockBackend {
        fn new_tokenizer(&self, options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
            if !self.tokenizer_supported {
                return Err(UdpipeError::Model("tokenizer disabled".to_string()));
            }
            *self.last_tokenizer_opts.lock().unwrap() = Some(options.to_string());
            new_input_format("horizontal")
        }

        fn annotate_batch(
            &self,
            sentences: &mut [Sentence],
            tasks: AnnotationTasks,
            _options: &AnnotatorOptions,
        ) -> UdpipeResult<()> {
            self.batch_calls.fetch_add(1, Ordering::SeqCst);
            self.batch_sizes.lock().unwrap().push(sentences.len());
            *self.last_tasks.lock().unwrap() = Some(tasks);

            for s in sentences {
                if tasks.tag {
                    for word in s.real_words_mut() {
                        word.upostag = "NOUN".to_string();
                    }
                }
                if tasks.lemma {
                    for word in s.real_words_mut() {
                        word.lemma = word.form.to_lowercase();
                    }
                }
                if tasks.parse {
                    let count = s.words.len();
                    for id in 1..count {
                        let head = if id == 1 { 0 } else { 1 };
                        let rel = if id == 1 { "root" } else { "dep" };
                        s.set_head(id, Some(head), rel)?;
                    }
                }
            }
            Ok(())
        }

        fn supports_tokenizer(&self) -> bool {
            self.tokenizer_supported
        }

        fn supports_tasks(&self, tasks: AnnotationTasks) -> bool {
            (!tasks.tag || self.supported_tasks.tag)
                && (!tasks.lemma || self.supported_tasks.lemma)
                && (!tasks.parse || self.supported_tasks.parse)
        }
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn pipeline_and_backend_types_are_send_and_sync() {
        assert_send_sync::<AnnotationTasks>();
        assert_send_sync::<AnnotatorOptions>();
        assert_send_sync::<NoopModelBackend>();
        assert_send_sync::<Pipeline<'static>>();
    }

    #[test]
    fn pipeline_runs_single_joint_batch_for_tagger_and_parser() {
        let backend = MockBackend::full();
        let pipeline = Pipeline::new(
            &backend,
            "horizontal",
            Pipeline::DEFAULT,
            Pipeline::DEFAULT,
            "conllu",
        )
        .unwrap();

        let out = pipeline.process("One two\nThree four\nFive\n").unwrap();
        assert_eq!(backend.batch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(*backend.batch_sizes.lock().unwrap(), vec![3]);
        assert_eq!(
            *backend.last_tasks.lock().unwrap(),
            Some(AnnotationTasks::ALL)
        );
        assert!(out.contains("1\tOne\tone\tNOUN\t_\t_\t0\troot\t_\t_"));
        assert!(out.contains("2\ttwo\ttwo\tNOUN\t_\t_\t1\tdep\t_\t_"));
    }

    #[test]
    fn pipeline_respects_none_and_partial_task_masks() {
        let backend = MockBackend::full();

        // Parse only
        let parse_only = Pipeline::new(
            &backend,
            "horizontal",
            Pipeline::NONE,
            Pipeline::DEFAULT,
            "conllu",
        )
        .unwrap();
        let out_parse = parse_only.process("Alpha beta\n").unwrap();
        assert_eq!(backend.batch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            *backend.last_tasks.lock().unwrap(),
            Some(AnnotationTasks::PARSE)
        );
        assert!(out_parse.contains("1\tAlpha\t_\t_\t_\t_\t0\troot\t_\t_"));

        // Tag + lemma only
        let tag_only = Pipeline::new(
            &backend,
            "horizontal",
            Pipeline::DEFAULT,
            Pipeline::NONE,
            "conllu",
        )
        .unwrap();
        let out_tag = tag_only.process("Alpha beta\n").unwrap();
        assert_eq!(backend.batch_calls.load(Ordering::SeqCst), 2);
        assert_eq!(
            *backend.last_tasks.lock().unwrap(),
            Some(AnnotationTasks::TAG_AND_LEMMA)
        );
        assert!(out_tag.contains("1\tAlpha\talpha\tNOUN\t_\t_\t_\t_\t_\t_"));

        // Neither active -> 0 annotate_batch calls
        let passthrough = Pipeline::new(
            &backend,
            "horizontal",
            Pipeline::NONE,
            Pipeline::NONE,
            "vertical",
        )
        .unwrap();
        let out_vert = passthrough.process("Alpha beta\n").unwrap();
        assert_eq!(backend.batch_calls.load(Ordering::SeqCst), 2);
        assert_eq!(out_vert, "Alpha\nbeta\n\n");
    }

    #[test]
    fn noop_backend_and_tokenizer_routing_enforce_model_errors() {
        let noop = NoopModelBackend;

        // Format conversion without model tasks succeeds
        let conv = Pipeline::new(
            &noop,
            "horizontal",
            Pipeline::NONE,
            Pipeline::NONE,
            "vertical",
        )
        .unwrap();
        assert_eq!(conv.process("A B\n").unwrap(), "A\nB\n\n");

        // Requesting tokenizer or annotation tasks fails eagerly with UdpipeError::Model
        assert!(matches!(
            Pipeline::new(&noop, "tokenizer", Pipeline::NONE, Pipeline::NONE, "conllu"),
            Err(UdpipeError::Model(_))
        ));
        assert!(matches!(
            Pipeline::new(&noop, "tokenize", Pipeline::NONE, Pipeline::NONE, "conllu"),
            Err(UdpipeError::Model(_))
        ));
        assert!(matches!(
            Pipeline::new(&noop, "conllu", Pipeline::DEFAULT, Pipeline::NONE, "conllu"),
            Err(UdpipeError::Model(_))
        ));
        assert!(matches!(
            Pipeline::new(&noop, "conllu", Pipeline::NONE, Pipeline::DEFAULT, "conllu"),
            Err(UdpipeError::Model(_))
        ));

        // Tokenizer options forwarding
        let backend = MockBackend::full();
        let tok_pipe = Pipeline::new(
            &backend,
            "tokenizer=ranges;normalized_spaces",
            Pipeline::NONE,
            Pipeline::NONE,
            "horizontal",
        )
        .unwrap();
        assert_eq!(tok_pipe.process("Hello world\n").unwrap(), "Hello world\n");
        assert_eq!(
            backend.last_tokenizer_opts.lock().unwrap().as_deref(),
            Some("ranges;normalized_spaces")
        );
    }

    #[test]
    fn immediate_mode_splits_blocks_and_propagates_document_id() {
        let backend = MockBackend::full();
        let mut pipe = Pipeline::new(
            &backend,
            "vertical",
            Pipeline::DEFAULT,
            Pipeline::NONE,
            "conllu",
        )
        .unwrap();
        pipe.set_immediate(true);
        pipe.set_document_id("doc-42");

        let out = pipe.process("Hello\nworld\n\nSecond\n").unwrap();
        assert_eq!(backend.batch_calls.load(Ordering::SeqCst), 2);
        assert_eq!(*backend.batch_sizes.lock().unwrap(), vec![1, 1]);
        assert!(out.contains("# newdoc id = doc-42\n"));
        assert!(out.contains("# sent_id = 1\n"));
        assert!(out.contains("# sent_id = 2\n"));
    }
}
