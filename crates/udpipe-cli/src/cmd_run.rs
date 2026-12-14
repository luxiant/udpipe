//! Implementation of the `udpipe-resf run` inference subcommand.

// DD:DQ-5 — Execute shared neural encoder once per batch via Model::annotate_batch.
// DD:DQ-80 — Implement udpipe run with Pipeline, generic_tokenizer, immediate blocks, and UDPipe 2 inference overrides.
// DD:DQ-84 — Enforce passthrough default, tokenizer precedence, wembedding mutual exclusion, TokenizerOnly rejection, document_id, and generic_tokenizer routing.
// DD:F-1 — Reject invalid options, conflicting wembedding flags, and UDPipe 2 options on tokenizer-only models.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use udpipe_resf::{
    AnnotationTasks, HttpWEmbeddingConfig, HttpWEmbeddingProvider, InMemoryMorphoDictionary, Model,
    ModelBackend, Pipeline, PrecomputedProvider, PredictOptions, RootConstraint, UdpipeError,
    new_input_format, new_output_format,
};

use crate::args::{
    ArgCursor, ArgItem, CliError, CliResult, ParsedAction, parse_non_empty, parse_u64,
};
use crate::io_util::{process_with_outfile, read_utf8_file};

/// Help text printed by `udpipe-resf run --help`.
pub const RUN_HELP: &str = "\
udpipe-resf run - Tokenize, tag, lemmatize, and parse text with a UDPipe model

USAGE:
    udpipe-resf run [OPTIONS] <model> [inputs...]

ARGS:
    <model>                 Path to a .udpipe tokenizer or UDPipe Native Bundle v1 model
    [inputs...]             Optional input files (reads stdin if omitted or '-')

OPTIONS:
    --tokenize              Enable the model's built-in tokenizer with default options
    --tokenizer <opts>      Enable model tokenizer with options (or 'none' to disable)
    --tag                   Enable tagging and lemmatization with default options
    --tagger <opts>         Enable tagger with options (or 'none' to disable)
    --parse                 Enable dependency parsing with default options
    --parser <opts>         Enable parser with options (or 'none' to disable)
    --input <fmt>           Input format: conllu, generic_tokenizer[=<opts>], horizontal, vertical
                            (default: conllu; overridden when --tokenize/--tokenizer is active)
    --output <fmt>          Output format: conllu, epe, matxin, horizontal, plaintext, vertical
                            (default: conllu)
    --immediate             Process input block-by-block using immediate splitting
    --outfile <template>    Output path or template with '{}' for input file stem
    --wembedding-server <u> HTTP http:// URL of a contextual wembedding service (UDPipe 2 only)
    --wembedding-npz <path> Precomputed .npz contextual embeddings file (repeatable; UDPipe 2 only)
    --morpho-dict <path>    Versioned JSON MorphoDictionary file (UDPipe 2 only)
    --variant <name>        Override treebank variant name (UDPipe 2 only)
    --no-single-root        Allow multiple syntactic roots during MST decoding (UDPipe 2 only)
    --timeout-ms <n>        HTTP timeout in milliseconds for --wembedding-server (default: 30000)
    -h, --help              Print help information and exit
";

/// Validated options for `udpipe-resf run`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunOptions {
    /// Path to the `.udpipe` or `UDPipe Native Bundle` v1 model.
    pub model_path: PathBuf,
    /// Optional input files (empty means stdin).
    pub inputs: Vec<String>,
    /// Whether `--tokenize` shorthand was provided.
    pub tokenize: bool,
    /// Explicit `--tokenizer <opts>` value (`Some("none")` disables).
    pub tokenizer: Option<String>,
    /// Whether `--tag` shorthand was provided.
    pub tag: bool,
    /// Explicit `--tagger <opts>` value (`Some("none")` disables).
    pub tagger: Option<String>,
    /// Whether `--parse` shorthand was provided.
    pub parse: bool,
    /// Explicit `--parser <opts>` value (`Some("none")` disables).
    pub parser: Option<String>,
    /// Input format when model tokenizer is not active (default `"conllu"`).
    pub input: String,
    /// Output format (default `"conllu"`).
    pub output: String,
    /// Whether `--immediate` block streaming mode is enabled.
    pub immediate: bool,
    /// Optional `--outfile` path or `{}` template.
    pub outfile: Option<String>,
    /// Optional `http://` contextual wembedding service URL.
    pub wembedding_server: Option<String>,
    /// Optional precomputed `.npz` contextual embedding file paths.
    pub wembedding_npz: Vec<PathBuf>,
    /// Optional versioned JSON `MorphoDictionary` file path.
    pub morpho_dict: Option<PathBuf>,
    /// Optional multi-treebank variant override.
    pub variant: Option<String>,
    /// Whether `--no-single-root` was specified.
    pub no_single_root: bool,
    /// Optional timeout in milliseconds for `--wembedding-server`.
    pub timeout_ms: Option<u64>,
}

/// Parses CLI arguments for `udpipe-resf run`.
pub fn parse_run_args(args: &[String]) -> CliResult<ParsedAction<RunOptions>> {
    let mut tokenize = false;
    let mut tokenizer: Option<String> = None;
    let mut tag = false;
    let mut tagger: Option<String> = None;
    let mut parse = false;
    let mut parser: Option<String> = None;
    let mut input = "conllu".to_string();
    let mut output = "conllu".to_string();
    let mut immediate = false;
    let mut outfile: Option<String> = None;
    let mut wembedding_server: Option<String> = None;
    let mut wembedding_npz: Vec<PathBuf> = Vec::new();
    let mut morpho_dict: Option<PathBuf> = None;
    let mut variant: Option<String> = None;
    let mut no_single_root = false;
    let mut timeout_ms: Option<u64> = None;
    let mut positionals: Vec<String> = Vec::new();

    let mut cursor = ArgCursor::new(args);
    while let Some(item) = cursor.next_item() {
        match item {
            ArgItem::Positional(pos) => positionals.push(pos.to_string()),
            ArgItem::Flag { name, inline_value } => match name {
                "-h" | "--help" => return Ok(ParsedAction::Help),
                "--tokenize" => {
                    ArgCursor::forbid_inline_value("--tokenize", inline_value)?;
                    tokenize = true;
                }
                "--tokenizer" => {
                    let val = cursor.require_value("--tokenizer", inline_value)?;
                    tokenizer = Some(val.to_string());
                }
                "--tag" => {
                    ArgCursor::forbid_inline_value("--tag", inline_value)?;
                    tag = true;
                }
                "--tagger" => {
                    let val = cursor.require_value("--tagger", inline_value)?;
                    tagger = Some(val.to_string());
                }
                "--parse" => {
                    ArgCursor::forbid_inline_value("--parse", inline_value)?;
                    parse = true;
                }
                "--parser" => {
                    let val = cursor.require_value("--parser", inline_value)?;
                    parser = Some(val.to_string());
                }
                "--input" => {
                    let val = cursor.require_value("--input", inline_value)?;
                    input = if val.is_empty() {
                        "conllu".to_string()
                    } else {
                        val.to_string()
                    };
                }
                "--output" => {
                    let val = cursor.require_value("--output", inline_value)?;
                    output = if val.is_empty() {
                        "conllu".to_string()
                    } else {
                        val.to_string()
                    };
                }
                "--immediate" => {
                    ArgCursor::forbid_inline_value("--immediate", inline_value)?;
                    immediate = true;
                }
                "--outfile" => {
                    let val = cursor.require_value("--outfile", inline_value)?;
                    outfile = Some(parse_non_empty("--outfile", val)?.to_string());
                }
                "--wembedding-server" => {
                    let val = cursor.require_value("--wembedding-server", inline_value)?;
                    if !val.starts_with("http://") {
                        return Err(CliError::usage(format!(
                            "invalid --wembedding-server '{val}': only 'http://' URLs are supported"
                        )));
                    }
                    wembedding_server = Some(val.to_string());
                }
                "--wembedding-npz" => {
                    let val = cursor.require_value("--wembedding-npz", inline_value)?;
                    wembedding_npz.push(PathBuf::from(parse_non_empty("--wembedding-npz", val)?));
                }
                "--morpho-dict" => {
                    let val = cursor.require_value("--morpho-dict", inline_value)?;
                    morpho_dict = Some(PathBuf::from(parse_non_empty("--morpho-dict", val)?));
                }
                "--variant" => {
                    let val = cursor.require_value("--variant", inline_value)?;
                    variant = Some(parse_non_empty("--variant", val)?.to_string());
                }
                "--no-single-root" => {
                    ArgCursor::forbid_inline_value("--no-single-root", inline_value)?;
                    no_single_root = true;
                }
                "--timeout-ms" => {
                    let val = cursor.require_value("--timeout-ms", inline_value)?;
                    timeout_ms = Some(parse_u64("--timeout-ms", val)?);
                }
                other => {
                    return Err(CliError::usage(format!(
                        "unknown flag '{other}' for 'udpipe-resf run'"
                    )));
                }
            },
        }
    }

    if wembedding_server.is_some() && !wembedding_npz.is_empty() {
        return Err(CliError::usage(
            "--wembedding-server and --wembedding-npz cannot be specified together",
        ));
    }

    let Some((model_arg, rest_inputs)) = positionals.split_first() else {
        return Err(CliError::usage(
            "missing required <model> argument for 'udpipe-resf run'",
        ));
    };

    let inputs: Vec<String> = rest_inputs.to_vec();
    // Validate stdin + {} early so argument errors always exit with code 2 before loading the model.
    let _ = crate::io_util::resolve_inputs(&inputs, outfile.as_deref())?;

    Ok(ParsedAction::Run(RunOptions {
        model_path: PathBuf::from(model_arg),
        inputs,
        tokenize,
        tokenizer,
        tag,
        tagger,
        parse,
        parser,
        input,
        output,
        immediate,
        outfile,
        wembedding_server,
        wembedding_npz,
        morpho_dict,
        variant,
        no_single_root,
        timeout_ms,
    }))
}

/// Executes `udpipe-resf run`.
pub fn execute_run(args: &[String]) -> CliResult<()> {
    let opts = match parse_run_args(args)? {
        ParsedAction::Help => {
            print!("{RUN_HELP}");
            return Ok(());
        }
        ParsedAction::Run(opts) => opts,
    };

    let model = load_and_configure_model(&opts)?;

    // Resolve tokenizer vs input precedence.
    let active_tokenizer: Option<String> = match &opts.tokenizer {
        Some(val) if val == Pipeline::NONE => None,
        Some(val) => Some(val.clone()),
        None if opts.tokenize => Some(String::new()),
        None => None,
    };

    let tagger_str: String = match &opts.tagger {
        Some(val) => val.clone(),
        None if opts.tag => Pipeline::DEFAULT.to_string(),
        None => Pipeline::NONE.to_string(),
    };

    let parser_str: String = match &opts.parser {
        Some(val) => val.clone(),
        None if opts.parse => Pipeline::DEFAULT.to_string(),
        None => Pipeline::NONE.to_string(),
    };

    let is_generic_tokenizer = active_tokenizer.is_none()
        && (opts.input == "generic_tokenizer" || opts.input.starts_with("generic_tokenizer="));

    if is_generic_tokenizer {
        run_with_generic_tokenizer(&model, &opts, &tagger_str, &parser_str)
    } else {
        let pipeline_input = match &active_tokenizer {
            Some(tok_opts) if tok_opts.is_empty() => "tokenizer".to_string(),
            Some(tok_opts) => format!("tokenizer={tok_opts}"),
            None => opts.input.clone(),
        };

        let mut pipeline = Pipeline::new(
            &model,
            &pipeline_input,
            &tagger_str,
            &parser_str,
            &opts.output,
        )?;
        // Eagerly validate tagger/parser option maps even on empty inputs.
        model.annotate_batch(&mut [], AnnotationTasks::NONE, pipeline.annotator_options())?;
        pipeline.set_immediate(opts.immediate);

        process_with_outfile(
            &opts.inputs,
            opts.outfile.as_deref(),
            |source, text, out| {
                pipeline.set_document_id(source.document_id());
                pipeline.process_to_writer(text, out)?;
                Ok(())
            },
        )
    }
}

fn load_and_configure_model(opts: &RunOptions) -> CliResult<Model> {
    let mut model = Model::load(&opts.model_path)?;

    let has_udpipe2_opts = opts.wembedding_server.is_some()
        || !opts.wembedding_npz.is_empty()
        || opts.morpho_dict.is_some()
        || opts.variant.is_some()
        || opts.no_single_root;

    if !has_udpipe2_opts {
        return Ok(model);
    }

    let Some(u2_ref) = model.as_udpipe2() else {
        return Err(CliError::from(UdpipeError::Config(
            "UDPipe 2 inference options (--wembedding-server, --wembedding-npz, --morpho-dict, --variant, --no-single-root) cannot be applied to a tokenizer-only .udpipe model"
                .to_string(),
        )));
    };

    let mut u2 = u2_ref.clone();

    if let Some(url) = &opts.wembedding_server {
        let wemb_model = u2.manifest().wembedding_model.clone();
        if wemb_model.is_empty() {
            return Err(CliError::from(UdpipeError::Config(
                "model manifest does not declare a wembedding_model for --wembedding-server"
                    .to_string(),
            )));
        }
        let mut cfg = HttpWEmbeddingConfig::new(url.clone(), wemb_model);
        if let Some(ms) = opts.timeout_ms {
            cfg = cfg.with_timeout(Duration::from_millis(ms));
        }
        let provider = HttpWEmbeddingProvider::new(cfg)?;
        u2 = u2.with_wembedding_provider(Arc::new(provider));
    } else if !opts.wembedding_npz.is_empty() {
        let provider = PrecomputedProvider::from_npz_files(&opts.wembedding_npz)?;
        u2 = u2.with_wembedding_provider(Arc::new(provider));
    }

    if let Some(dict_path) = &opts.morpho_dict {
        let raw_json = read_utf8_file(dict_path)?;
        let dict = InMemoryMorphoDictionary::from_json_str(&raw_json)?;
        u2 = u2.with_morpho_dictionary(Arc::new(dict))?;
    }

    if opts.variant.is_some() || opts.no_single_root {
        let mut pred_opts = PredictOptions::new();
        if let Some(var) = &opts.variant {
            pred_opts = pred_opts.with_override_variant(Some(var.clone()));
        }
        if opts.no_single_root {
            pred_opts = pred_opts.with_root_constraint(Some(RootConstraint::MultiRoot));
        }
        u2 = u2.with_predict_options(pred_opts);
    }

    model = Model::from_udpipe2(u2);
    Ok(model)
}

fn run_with_generic_tokenizer(
    model: &Model,
    opts: &RunOptions,
    tagger_str: &str,
    parser_str: &str,
) -> CliResult<()> {
    let (tasks, annotator_opts) = AnnotationTasks::from_pipeline_options(tagger_str, parser_str)?;
    if !tasks.is_empty() && !model.supports_tasks(tasks) {
        return Err(CliError::from(UdpipeError::Model(
            "model does not support the requested annotation tasks".to_string(),
        )));
    }
    // Validate input/output specs and annotator options eagerly before reading files.
    let _ = new_input_format(&opts.input)?;
    let _ = new_output_format(&opts.output)?;
    model.annotate_batch(&mut [], AnnotationTasks::NONE, &annotator_opts)?;

    process_with_outfile(
        &opts.inputs,
        opts.outfile.as_deref(),
        |source, text, out| {
            let mut reader = new_input_format(&opts.input)?;
            let doc_id = source.document_id();
            reader.reset_document(if doc_id.is_empty() {
                None
            } else {
                Some(doc_id.as_str())
            });
            let mut writer = new_output_format(&opts.output)?;

            if opts.immediate {
                for block in reader.split_immediate_blocks(text) {
                    process_sentence_block(
                        model,
                        reader.as_mut(),
                        block,
                        tasks,
                        &annotator_opts,
                        writer.as_mut(),
                        out,
                    )?;
                }
            } else {
                process_sentence_block(
                    model,
                    reader.as_mut(),
                    text,
                    tasks,
                    &annotator_opts,
                    writer.as_mut(),
                    out,
                )?;
            }

            writer.finish_document(out)?;
            Ok(())
        },
    )
}

fn process_sentence_block(
    model: &Model,
    reader: &mut dyn udpipe_resf::InputFormat,
    block: &str,
    tasks: AnnotationTasks,
    annotator_opts: &udpipe_resf::AnnotatorOptions,
    formatter: &mut dyn udpipe_resf::OutputFormat,
    out: &mut dyn Write,
) -> CliResult<()> {
    let mut sentences = reader.read_sentences(block)?;
    if !sentences.is_empty() && !tasks.is_empty() {
        model.annotate_batch(&mut sentences, tasks, annotator_opts)?;
    }
    for sentence in &sentences {
        formatter.write_sentence(sentence, out)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn parses_run_flags_and_defaults() {
        let action = parse_run_args(&s(&[
            "--tokenize",
            "--tag",
            "--parse",
            "--immediate",
            "--output=horizontal",
            "--outfile",
            "out/{}.txt",
            "model.udpipe2",
            "a.txt",
            "b.txt",
        ]))
        .unwrap();
        let ParsedAction::Run(opts) = action else {
            panic!("expected Run");
        };
        assert_eq!(opts.model_path, PathBuf::from("model.udpipe2"));
        assert_eq!(opts.inputs, vec!["a.txt", "b.txt"]);
        assert!(opts.tokenize && opts.tag && opts.parse && opts.immediate);
        assert_eq!(opts.output, "horizontal");
        assert_eq!(opts.outfile.as_deref(), Some("out/{}.txt"));
    }

    #[test]
    fn rejects_conflicting_wembedding_flags_and_missing_model() {
        assert!(matches!(parse_run_args(&s(&[])), Err(CliError::Usage(_))));
        assert!(matches!(
            parse_run_args(&s(&[
                "--wembedding-server",
                "http://127.0.0.1:8001",
                "--wembedding-npz",
                "emb.npz",
                "m.udpipe2"
            ])),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            parse_run_args(&s(&["--outfile", "{}.conllu", "m.udpipe2"])),
            Err(CliError::Usage(_))
        ));
    }
}
