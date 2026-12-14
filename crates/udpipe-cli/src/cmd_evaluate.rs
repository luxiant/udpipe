//! Implementation of the `udpipe-resf evaluate` subcommand.

// DD:DQ-80 — Implement udpipe evaluate with official 13-metric UD Evaluator, -c/--counts, --no-single-root, and '-' stdin.
// DD:F-1 — Reject missing positional files, extra arguments, and unknown flags explicitly.

use std::io::{self, Read};
use std::path::PathBuf;

use udpipe_resf::{EvaluationOptions, Evaluator};

use crate::args::{ArgCursor, ArgItem, CliError, CliResult, ParsedAction};
use crate::io_util::read_utf8_file;

/// Help text printed by `udpipe-resf evaluate --help`.
pub const EVALUATE_HELP: &str = "\
udpipe-resf evaluate - Compute official Universal Dependencies 13-metric evaluation scores

USAGE:
    udpipe-resf evaluate [OPTIONS] <gold_conllu> <system_conllu>

ARGS:
    <gold_conllu>           Path to the gold reference CoNLL-U file
    <system_conllu>         Path to the system predicted CoNLL-U file, or '-' to read stdin

OPTIONS:
    -c, --counts            Print raw Correct / Gold / Predicted / Aligned count table
    --no-single-root        Allow sentences with multiple roots (HEAD == 0)
    -h, --help              Print help information and exit
";

/// Validated options for `udpipe-resf evaluate`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvaluateOptions {
    /// Path to the gold CoNLL-U file.
    pub gold_path: PathBuf,
    /// Path to the system CoNLL-U file (`None` when `"-"` reads stdin).
    pub system_path: Option<PathBuf>,
    /// Print raw count table (`format_counts_table`) instead of percentage table.
    pub counts: bool,
    /// Allow multiple roots per sentence (`single_root = false`).
    pub no_single_root: bool,
}

/// Parses CLI arguments for `udpipe-resf evaluate`.
pub fn parse_evaluate_args(args: &[String]) -> CliResult<ParsedAction<EvaluateOptions>> {
    let mut counts = false;
    let mut no_single_root = false;
    let mut positionals: Vec<String> = Vec::new();

    let mut cursor = ArgCursor::new(args);
    while let Some(item) = cursor.next_item() {
        match item {
            ArgItem::Positional(pos) => positionals.push(pos.to_string()),
            ArgItem::Flag { name, inline_value } => match name {
                "-h" | "--help" => return Ok(ParsedAction::Help),
                "-c" | "--counts" => {
                    ArgCursor::forbid_inline_value(name, inline_value)?;
                    counts = true;
                }
                "--no-single-root" => {
                    ArgCursor::forbid_inline_value("--no-single-root", inline_value)?;
                    no_single_root = true;
                }
                other => {
                    return Err(CliError::usage(format!(
                        "unknown flag '{other}' for 'udpipe-resf evaluate'"
                    )));
                }
            },
        }
    }

    if positionals.len() != 2 {
        return Err(CliError::usage(format!(
            "'udpipe-resf evaluate' requires exactly 2 arguments (<gold_conllu> <system_conllu>), got {}",
            positionals.len()
        )));
    }

    if positionals[0] == "-" {
        return Err(CliError::usage(
            "<gold_conllu> must be a file path; only <system_conllu> may be '-' for stdin",
        ));
    }

    let system_path = if positionals[1] == "-" {
        None
    } else {
        Some(PathBuf::from(&positionals[1]))
    };

    Ok(ParsedAction::Run(EvaluateOptions {
        gold_path: PathBuf::from(&positionals[0]),
        system_path,
        counts,
        no_single_root,
    }))
}

/// Executes `udpipe-resf evaluate`.
pub fn execute_evaluate(args: &[String]) -> CliResult<()> {
    let opts = match parse_evaluate_args(args)? {
        ParsedAction::Help => {
            print!("{EVALUATE_HELP}");
            return Ok(());
        }
        ParsedAction::Run(opts) => opts,
    };

    let gold_text = read_utf8_file(&opts.gold_path)?;
    let system_text = match &opts.system_path {
        Some(path) => read_utf8_file(path)?,
        None => {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .map_err(|err| CliError::runtime(format!("failed to read stdin: {err}")))?;
            buf
        }
    };

    let eval_opts = EvaluationOptions::new().with_single_root(!opts.no_single_root);
    let report = Evaluator::evaluate_conllu_with_options(&gold_text, &system_text, &eval_opts)?;

    if opts.counts {
        print!("{}", report.format_counts_table());
    } else {
        print!("{}", report.format_table());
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
    fn parses_evaluate_args_including_stdin_and_counts() {
        let ParsedAction::Run(opts) =
            parse_evaluate_args(&s(&["-c", "--no-single-root", "gold.conllu", "-"])).unwrap()
        else {
            panic!("expected Run");
        };
        assert_eq!(opts.gold_path, PathBuf::from("gold.conllu"));
        assert_eq!(opts.system_path, None);
        assert!(opts.counts);
        assert!(opts.no_single_root);

        assert!(matches!(
            parse_evaluate_args(&s(&["gold.conllu"])),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            parse_evaluate_args(&s(&["-", "sys.conllu"])),
            Err(CliError::Usage(_))
        ));
    }
}
