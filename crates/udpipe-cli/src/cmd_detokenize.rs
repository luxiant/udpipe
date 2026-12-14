//! Implementation of the `udpipe-resf detokenize` subcommand.

// DD:DQ-80 — Implement udpipe detokenize using Detokenizer and shared --outfile template handling.
// DD:F-1 — Reject missing raw text file, unknown flags, and stdin + {} explicitly.

use std::path::PathBuf;

use udpipe_resf::{Detokenizer, new_input_format, new_output_format};

use crate::args::{ArgCursor, ArgItem, CliError, CliResult, ParsedAction, parse_non_empty};
use crate::io_util::{process_with_outfile, read_utf8_file, resolve_inputs};

/// Help text printed by `udpipe-resf detokenize --help`.
pub const DETOKENIZE_HELP: &str = "\
udpipe-resf detokenize - Restore SpaceAfter=No annotations in CoNLL-U files from plain text

USAGE:
    udpipe-resf detokenize [OPTIONS] <raw_text_file> [inputs...]

ARGS:
    <raw_text_file>         Reference plain text file used to build the statistical detokenizer
    [inputs...]             Optional CoNLL-U input files (reads stdin if omitted or '-')

OPTIONS:
    --outfile <template>    Output path or template with '{}' for input file stem
    -h, --help              Print help information and exit
";

/// Validated options for `udpipe-resf detokenize`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetokenizeOptions {
    /// Reference plain text file path.
    pub raw_text_path: PathBuf,
    /// Optional CoNLL-U input files (empty means stdin).
    pub inputs: Vec<String>,
    /// Optional `--outfile` path or `{}` template.
    pub outfile: Option<String>,
}

/// Parses CLI arguments for `udpipe-resf detokenize`.
pub fn parse_detokenize_args(args: &[String]) -> CliResult<ParsedAction<DetokenizeOptions>> {
    let mut outfile: Option<String> = None;
    let mut positionals: Vec<String> = Vec::new();

    let mut cursor = ArgCursor::new(args);
    while let Some(item) = cursor.next_item() {
        match item {
            ArgItem::Positional(pos) => positionals.push(pos.to_string()),
            ArgItem::Flag { name, inline_value } => match name {
                "-h" | "--help" => return Ok(ParsedAction::Help),
                "--outfile" => {
                    let val = cursor.require_value("--outfile", inline_value)?;
                    outfile = Some(parse_non_empty("--outfile", val)?.to_string());
                }
                other => {
                    return Err(CliError::usage(format!(
                        "unknown flag '{other}' for 'udpipe-resf detokenize'"
                    )));
                }
            },
        }
    }

    let Some((raw_arg, rest_inputs)) = positionals.split_first() else {
        return Err(CliError::usage(
            "missing required <raw_text_file> argument for 'udpipe-resf detokenize'",
        ));
    };

    let inputs: Vec<String> = rest_inputs.to_vec();
    let _ = resolve_inputs(&inputs, outfile.as_deref())?;

    Ok(ParsedAction::Run(DetokenizeOptions {
        raw_text_path: PathBuf::from(raw_arg),
        inputs,
        outfile,
    }))
}

/// Executes `udpipe-resf detokenize`.
pub fn execute_detokenize(args: &[String]) -> CliResult<()> {
    let opts = match parse_detokenize_args(args)? {
        ParsedAction::Help => {
            print!("{DETOKENIZE_HELP}");
            return Ok(());
        }
        ParsedAction::Run(opts) => opts,
    };

    let raw_text = read_utf8_file(&opts.raw_text_path)?;
    let detokenizer = Detokenizer::new(&raw_text);

    process_with_outfile(
        &opts.inputs,
        opts.outfile.as_deref(),
        |_source, text, out| {
            let mut reader = new_input_format("conllu")?;
            let mut writer = new_output_format("conllu")?;
            let mut sentences = reader.read_sentences(text)?;
            for sentence in &mut sentences {
                detokenizer.detokenize(sentence)?;
                writer.write_sentence(sentence, out)?;
            }
            writer.finish_document(out)?;
            Ok(())
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn parses_detokenize_args_and_rejects_invalid_usage() {
        let ParsedAction::Run(opts) =
            parse_detokenize_args(&s(&["--outfile=out/{}.conllu", "raw.txt", "a.conllu"])).unwrap()
        else {
            panic!("expected Run");
        };
        assert_eq!(opts.raw_text_path, PathBuf::from("raw.txt"));
        assert_eq!(opts.inputs, vec!["a.conllu"]);
        assert_eq!(opts.outfile.as_deref(), Some("out/{}.conllu"));

        assert!(matches!(
            parse_detokenize_args(&s(&[])),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            parse_detokenize_args(&s(&["--outfile", "{}.conllu", "raw.txt"])),
            Err(CliError::Usage(_))
        ));
    }
}
