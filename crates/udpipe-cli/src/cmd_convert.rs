//! Implementation of the optional `udpipe-resf convert` subcommand (`feature = "train"`).

// DD:DQ-68 — Connect offline UDPipe 2 conversion CLI to convert_udpipe2_dir_to_file and convert_udpipe2_npz_to_bundle.
// DD:DQ-81 — Expose directory and --npz conversion modes with explicit ConvertReport summaries.
// DD:DQ-84 — Require explicit --mappings-json for JSON mappings in --npz mode without silent fallback from mappings.pickle.
// DD:F-1 — Reject missing required paths, conflicting flags, and ambiguous tokenizers without silent fallback.

use std::fs;
use std::path::{Path, PathBuf};

use udpipe_resf::infra::json::{Udpipe2Manifest, from_json_str};
use udpipe_resf::train::{
    ConvertOptions, ConvertReport, convert_udpipe2_dir_to_file, convert_udpipe2_npz_to_bundle,
    load_consistent_feats_gzip_npy, parse_mappings_pickle_bytes,
};
use udpipe_resf::{ConsistentFeatsTable, DatasetMappings, UdpipeError};

use crate::args::{ArgCursor, ArgItem, CliError, CliResult, ParsedAction, parse_non_empty};
use crate::io_util::{read_bytes_file, read_utf8_file};

/// Help text printed by `udpipe-resf convert --help`.
pub const CONVERT_HELP: &str = "\
udpipe-resf convert - Convert legacy UDPipe 2 model directories or .npz archives into UDPipe Native Bundle v1

USAGE:
    udpipe-resf convert --input-dir <dir> --output <bundle> [OPTIONS]

OPTIONS:
    --input-dir <dir>           Legacy UDPipe 2 model directory containing options.json & mappings.pickle (required)
    --output <path>             Output UDPipe Native Bundle v1 file path (required)
    --npz <path>                Convert weights from a TF-variable-keyed .npz archive instead of TF BundleV2 checkpoint
    --mappings-json <path>      Explicit DatasetMappings JSON path (only valid with --npz; default reads <dir>/mappings.pickle)
    --checkpoint-prefix <name>  Explicit TF BundleV2 checkpoint prefix inside <dir> (directory mode only)
    --tokenizer <path>          Explicit .udpipe / .tokenizer file path to embed
    --no-auto-tokenizer         Disable auto-detection of a unique .tokenizer / .udpipe file inside <dir>
    --consistent-feats <path>   Explicit gzip .npy consistent_feats.table path
    --strict-vars               Fail if the checkpoint or .npz contains unmapped extra variables
    -h, --help                  Print help information and exit
";

/// Validated options for `udpipe-resf convert`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvertCliOptions {
    /// Legacy UDPipe 2 model directory.
    pub input_dir: PathBuf,
    /// Output `UDPipe Native Bundle` v1 file path.
    pub output_path: PathBuf,
    /// Optional `.npz` archive path (selects `convert_udpipe2_npz_to_bundle`).
    pub npz_path: Option<PathBuf>,
    /// Optional explicit `DatasetMappings` JSON path (only valid with `--npz`).
    pub mappings_json_path: Option<PathBuf>,
    /// Optional explicit TensorFlow BundleV2 checkpoint prefix.
    pub checkpoint_prefix: Option<String>,
    /// Optional explicit `.udpipe`/`.tokenizer` file path.
    pub tokenizer_path: Option<PathBuf>,
    /// Disable automatic unique tokenizer detection inside `input_dir`.
    pub no_auto_tokenizer: bool,
    /// Optional explicit `consistent_feats.table` path.
    pub consistent_feats_path: Option<PathBuf>,
    /// Reject any extra non-inference checkpoint/NPZ variables (`ignore_extra_checkpoint_vars = false`).
    pub strict_vars: bool,
}

/// Parses CLI arguments for `udpipe-resf convert`.
pub fn parse_convert_args(args: &[String]) -> CliResult<ParsedAction<ConvertCliOptions>> {
    let mut input_dir: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut npz_path: Option<PathBuf> = None;
    let mut mappings_json_path: Option<PathBuf> = None;
    let mut checkpoint_prefix: Option<String> = None;
    let mut tokenizer_path: Option<PathBuf> = None;
    let mut no_auto_tokenizer = false;
    let mut consistent_feats_path: Option<PathBuf> = None;
    let mut strict_vars = false;

    let mut cursor = ArgCursor::new(args);
    while let Some(item) = cursor.next_item() {
        match item {
            ArgItem::Positional(pos) => {
                return Err(CliError::usage(format!(
                    "unexpected positional argument '{pos}' for 'udpipe-resf convert'"
                )));
            }
            ArgItem::Flag { name, inline_value } => match name {
                "-h" | "--help" => return Ok(ParsedAction::Help),
                "--input-dir" => {
                    let val = cursor.require_value("--input-dir", inline_value)?;
                    input_dir = Some(PathBuf::from(parse_non_empty("--input-dir", val)?));
                }
                "--output" => {
                    let val = cursor.require_value("--output", inline_value)?;
                    output_path = Some(PathBuf::from(parse_non_empty("--output", val)?));
                }
                "--npz" => {
                    let val = cursor.require_value("--npz", inline_value)?;
                    npz_path = Some(PathBuf::from(parse_non_empty("--npz", val)?));
                }
                "--mappings-json" => {
                    let val = cursor.require_value("--mappings-json", inline_value)?;
                    mappings_json_path =
                        Some(PathBuf::from(parse_non_empty("--mappings-json", val)?));
                }
                "--checkpoint-prefix" => {
                    let val = cursor.require_value("--checkpoint-prefix", inline_value)?;
                    checkpoint_prefix =
                        Some(parse_non_empty("--checkpoint-prefix", val)?.to_string());
                }
                "--tokenizer" => {
                    let val = cursor.require_value("--tokenizer", inline_value)?;
                    tokenizer_path = Some(PathBuf::from(parse_non_empty("--tokenizer", val)?));
                }
                "--no-auto-tokenizer" => {
                    ArgCursor::forbid_inline_value("--no-auto-tokenizer", inline_value)?;
                    no_auto_tokenizer = true;
                }
                "--consistent-feats" => {
                    let val = cursor.require_value("--consistent-feats", inline_value)?;
                    consistent_feats_path =
                        Some(PathBuf::from(parse_non_empty("--consistent-feats", val)?));
                }
                "--strict-vars" => {
                    ArgCursor::forbid_inline_value("--strict-vars", inline_value)?;
                    strict_vars = true;
                }
                other => {
                    return Err(CliError::usage(format!(
                        "unknown flag '{other}' for 'udpipe-resf convert'"
                    )));
                }
            },
        }
    }

    let Some(input_dir) = input_dir else {
        return Err(CliError::usage(
            "missing required --input-dir <dir> for 'udpipe-resf convert'",
        ));
    };
    let Some(output_path) = output_path else {
        return Err(CliError::usage(
            "missing required --output <bundle> for 'udpipe-resf convert'",
        ));
    };

    if npz_path.is_some() && checkpoint_prefix.is_some() {
        return Err(CliError::usage(
            "--npz and --checkpoint-prefix cannot be combined",
        ));
    }
    if npz_path.is_none() && mappings_json_path.is_some() {
        return Err(CliError::usage(
            "--mappings-json is only supported together with --npz",
        ));
    }

    Ok(ParsedAction::Run(ConvertCliOptions {
        input_dir,
        output_path,
        npz_path,
        mappings_json_path,
        checkpoint_prefix,
        tokenizer_path,
        no_auto_tokenizer,
        consistent_feats_path,
        strict_vars,
    }))
}

/// Executes `udpipe-resf convert`.
pub fn execute_convert(args: &[String]) -> CliResult<()> {
    let opts = match parse_convert_args(args)? {
        ParsedAction::Help => {
            print!("{CONVERT_HELP}");
            return Ok(());
        }
        ParsedAction::Run(opts) => opts,
    };

    let conv_opts = ConvertOptions::new()
        .with_checkpoint_prefix(opts.checkpoint_prefix.clone())
        .with_tokenizer_path(opts.tokenizer_path.clone())
        .with_auto_detect_tokenizer(!opts.no_auto_tokenizer)
        .with_consistent_feats_path(opts.consistent_feats_path.clone())
        .with_ignore_extra_checkpoint_vars(!opts.strict_vars);

    let report: ConvertReport = match &opts.npz_path {
        None => convert_udpipe2_dir_to_file(&opts.input_dir, &opts.output_path, &conv_opts)?,
        Some(npz_path) => convert_npz_to_file(&opts, npz_path, &conv_opts)?,
    };

    eprintln!(
        "converted UDPipe 2 model -> {} (bytes={}, checksum=0x{:016x}, tensors={}, skipped_vars={}, consistent_feats={}, embedded_tokenizer={})",
        opts.output_path.display(),
        report.bundle_bytes_len,
        report.bundle_checksum,
        report.mapped_tensor_count,
        report.skipped_checkpoint_var_count,
        report.has_consistent_feats,
        report.has_embedded_tokenizer,
    );
    Ok(())
}

fn convert_npz_to_file(
    opts: &ConvertCliOptions,
    npz_path: &Path,
    conv_opts: &ConvertOptions,
) -> CliResult<ConvertReport> {
    if !opts.input_dir.is_dir() {
        return Err(CliError::from(UdpipeError::Config(format!(
            "UDPipe 2 model directory does not exist or is not a directory: {}",
            opts.input_dir.display()
        ))));
    }

    let opt_str = read_utf8_file(&opts.input_dir.join("options.json"))?;
    let manifest: Udpipe2Manifest = from_json_str(&opt_str)?;

    let mappings = match &opts.mappings_json_path {
        Some(json_path) => {
            let json_str = read_utf8_file(json_path)?;
            DatasetMappings::from_json_str(&json_str)?
        }
        None => {
            let pickle_bytes = read_bytes_file(&opts.input_dir.join("mappings.pickle"))?;
            parse_mappings_pickle_bytes(&pickle_bytes, &conv_opts.limits)?
        }
    };

    let cf_path = match &opts.consistent_feats_path {
        Some(p) => Some(p.clone()),
        None => {
            let default_cf = opts.input_dir.join("consistent_feats.table");
            if default_cf.is_file() {
                Some(default_cf)
            } else {
                None
            }
        }
    };
    let consistent_feats = match cf_path {
        Some(p) => {
            let cf_bytes = read_bytes_file(&p)?;
            let (rows, cols, allowed) =
                load_consistent_feats_gzip_npy(&cf_bytes, &conv_opts.limits)?;
            Some(ConsistentFeatsTable::new(rows, cols, allowed)?)
        }
        None => None,
    };

    let tok_path = resolve_npz_tokenizer_path(&opts.input_dir, opts)?;
    let tokenizer_bytes = match tok_path {
        Some(p) => Some(read_bytes_file(&p)?),
        None => None,
    };

    let npz_bytes = read_bytes_file(npz_path)?;
    let (bundle, report) = convert_udpipe2_npz_to_bundle(
        manifest,
        mappings,
        &npz_bytes,
        consistent_feats,
        tokenizer_bytes,
        conv_opts,
    )?;

    let bytes = bundle.to_bytes()?;
    fs::write(&opts.output_path, &bytes).map_err(|err| {
        CliError::from(UdpipeError::io_with_path(
            opts.output_path.display().to_string(),
            &err,
        ))
    })?;
    Ok(report)
}

fn resolve_npz_tokenizer_path(dir: &Path, opts: &ConvertCliOptions) -> CliResult<Option<PathBuf>> {
    if let Some(path) = &opts.tokenizer_path {
        return Ok(Some(path.clone()));
    }
    if opts.no_auto_tokenizer {
        return Ok(None);
    }

    let mut candidates = Vec::new();
    let entries = fs::read_dir(dir).map_err(|err| {
        CliError::from(UdpipeError::io_with_path(dir.display().to_string(), &err))
    })?;
    for entry in entries {
        let entry = entry.map_err(|err| {
            CliError::from(UdpipeError::io_with_path(dir.display().to_string(), &err))
        })?;
        let path = entry.path();
        if path.is_file()
            && let Some(ext) = path.extension().and_then(|e| e.to_str())
            && (ext == "tokenizer" || ext == "udpipe")
        {
            candidates.push(path);
        }
    }
    candidates.sort();
    match candidates.len() {
        0 => Ok(None),
        1 => Ok(Some(candidates.remove(0))),
        n => Err(CliError::from(UdpipeError::Config(format!(
            "found {n} tokenizer candidates in {}; specify --tokenizer or --no-auto-tokenizer",
            dir.display()
        )))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn parses_convert_flags_and_enforces_mode_guards() {
        let ParsedAction::Run(opts) = parse_convert_args(&s(&[
            "--input-dir",
            "/tmp/model",
            "--output",
            "/tmp/out.udpipe2",
            "--npz",
            "/tmp/weights.npz",
            "--mappings-json",
            "/tmp/mappings.json",
            "--strict-vars",
            "--no-auto-tokenizer",
        ]))
        .unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(opts.input_dir, PathBuf::from("/tmp/model"));
        assert_eq!(opts.npz_path, Some(PathBuf::from("/tmp/weights.npz")));
        assert_eq!(
            opts.mappings_json_path,
            Some(PathBuf::from("/tmp/mappings.json"))
        );
        assert!(opts.strict_vars && opts.no_auto_tokenizer);

        assert!(matches!(
            parse_convert_args(&s(&[
                "--input-dir",
                "/tmp/m",
                "--output",
                "/tmp/o",
                "--mappings-json",
                "/tmp/map.json"
            ])),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            parse_convert_args(&s(&[
                "--input-dir",
                "/tmp/m",
                "--output",
                "/tmp/o",
                "--npz",
                "w.npz",
                "--checkpoint-prefix",
                "weights"
            ])),
            Err(CliError::Usage(_))
        ));
    }
}
