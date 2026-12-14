//! Shared file/stdin reading and `--outfile` `{}` template output utilities.

// DD:DQ-80 — Implement shared --outfile {} template expansion and reject stdin + {} explicitly.
// DD:DQ-84 — Preserve leading-dot stems via Path::file_stem and reject omitted or '-' stdin with '{}' using exit code 2.
// DD:F-1 — Propagate file paths on I/O failures and prevent empty filenames on dotfiles.

use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use udpipe_resf::UdpipeError;

use crate::args::{CliError, CliResult};

/// Resolved input source for CLI processing commands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputSource {
    /// Standard input (`inputs` omitted or explicit `"-"`).
    Stdin,
    /// File path on disk.
    File(PathBuf),
}

impl InputSource {
    /// Returns the UDPipe document identifier (`""` for stdin, original path string for files).
    #[must_use]
    pub fn document_id(&self) -> String {
        match self {
            Self::Stdin => String::new(),
            Self::File(path) => path.display().to_string(),
        }
    }

    /// Reads the entire UTF-8 contents of this input source.
    pub fn read_to_string(&self) -> CliResult<String> {
        match self {
            Self::Stdin => {
                let mut buf = String::new();
                io::stdin()
                    .read_to_string(&mut buf)
                    .map_err(|err| CliError::runtime(format!("failed to read stdin: {err}")))?;
                Ok(buf)
            }
            Self::File(path) => read_utf8_file(path),
        }
    }
}

/// Reads an entire UTF-8 file from disk with path-preserving error messages.
pub fn read_utf8_file(path: &Path) -> CliResult<String> {
    fs::read_to_string(path)
        .map_err(|err| CliError::from(UdpipeError::io_with_path(path.display().to_string(), &err)))
}

/// Reads raw bytes from a file on disk with path-preserving error messages.
pub fn read_bytes_file(path: &Path) -> CliResult<Vec<u8>> {
    fs::read(path)
        .map_err(|err| CliError::from(UdpipeError::io_with_path(path.display().to_string(), &err)))
}

/// Extracts the base file stem used for `--outfile` `{}` template substitution.
///
/// Strips any directory prefix separated by `'/'` or `'\\'` and removes the last
/// extension, while following [`Path::file_stem`] semantics so leading-dot filenames
/// such as `".hidden"` retain `".hidden"` rather than producing an empty stem.
#[must_use]
pub fn extract_file_stem(input_path: &str) -> String {
    let file_name = match input_path.rfind(['/', '\\']) {
        Some(idx) => &input_path[idx + 1..],
        None => input_path,
    };

    Path::new(file_name)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .map(str::to_string)
        .unwrap_or_else(|| file_name.to_string())
}

/// Expands all occurrences of `{}` in `template` using [`extract_file_stem`].
#[must_use]
pub fn expand_outfile_template(template: &str, input_path: &str) -> PathBuf {
    let stem = extract_file_stem(input_path);
    PathBuf::from(template.replace("{}", &stem))
}

/// Validates input paths and `--outfile` template compatibility prior to execution.
///
/// Rejects both omitted inputs (stdin) and explicit `"-"` inputs when `outfile`
/// contains `"{}"` with exit code `2` ([`CliError::Usage`]).
pub fn resolve_inputs(inputs: &[String], outfile: Option<&str>) -> CliResult<Vec<InputSource>> {
    let has_placeholder = outfile.is_some_and(|tpl| tpl.contains("{}"));

    if inputs.is_empty() {
        if has_placeholder {
            return Err(CliError::usage(
                "cannot use --outfile template containing '{}' when reading from standard input",
            ));
        }
        return Ok(vec![InputSource::Stdin]);
    }

    let mut resolved = Vec::with_capacity(inputs.len());
    for raw in inputs {
        if raw == "-" {
            if has_placeholder {
                return Err(CliError::usage(
                    "cannot use --outfile template containing '{}' with standard input '-'",
                ));
            }
            resolved.push(InputSource::Stdin);
        } else {
            resolved.push(InputSource::File(PathBuf::from(raw)));
        }
    }
    Ok(resolved)
}

/// Runs `processor` across all resolved inputs, routing output to `stdout`, a single
/// sequential output file, or per-input expanded `--outfile` files.
pub fn process_with_outfile<F>(
    inputs: &[String],
    outfile: Option<&str>,
    mut processor: F,
) -> CliResult<()>
where
    F: FnMut(&InputSource, &str, &mut dyn Write) -> CliResult<()>,
{
    let sources = resolve_inputs(inputs, outfile)?;
    let template = outfile.filter(|tpl| !tpl.is_empty());

    match template {
        None => {
            let stdout = io::stdout();
            let mut handle = BufWriter::new(stdout.lock());
            for source in &sources {
                let text = source.read_to_string()?;
                processor(source, &text, &mut handle)?;
            }
            handle
                .flush()
                .map_err(|err| CliError::runtime(format!("failed to flush stdout: {err}")))?;
            Ok(())
        }
        Some(tpl) if !tpl.contains("{}") => {
            let out_path = Path::new(tpl);
            let file = File::create(out_path).map_err(|err| {
                CliError::from(UdpipeError::io_with_path(
                    out_path.display().to_string(),
                    &err,
                ))
            })?;
            let mut writer = BufWriter::new(file);
            for source in &sources {
                let text = source.read_to_string()?;
                processor(source, &text, &mut writer)?;
            }
            writer.flush().map_err(|err| {
                CliError::from(UdpipeError::io_with_path(
                    out_path.display().to_string(),
                    &err,
                ))
            })?;
            Ok(())
        }
        Some(tpl) => {
            for source in &sources {
                let InputSource::File(in_path) = source else {
                    return Err(CliError::usage(
                        "cannot use --outfile template containing '{}' with standard input",
                    ));
                };
                let text = source.read_to_string()?;
                let out_path = expand_outfile_template(tpl, &in_path.to_string_lossy());
                let file = File::create(&out_path).map_err(|err| {
                    CliError::from(UdpipeError::io_with_path(
                        out_path.display().to_string(),
                        &err,
                    ))
                })?;
                let mut writer = BufWriter::new(file);
                processor(source, &text, &mut writer)?;
                writer.flush().map_err(|err| {
                    CliError::from(UdpipeError::io_with_path(
                        out_path.display().to_string(),
                        &err,
                    ))
                })?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_file_stems_stripping_unix_and_windows_dirs_and_preserving_dotfiles() {
        assert_eq!(extract_file_stem("data/dir/sample.conllu"), "sample");
        assert_eq!(extract_file_stem(r"C:\corpus\doc.txt"), "doc");
        assert_eq!(extract_file_stem("archive.tar.gz"), "archive.tar");
        assert_eq!(extract_file_stem("plain"), "plain");
        assert_eq!(extract_file_stem("/tmp/.hidden"), ".hidden");
        assert_eq!(extract_file_stem(".hidden.conllu"), ".hidden");
    }

    #[test]
    fn expands_all_placeholders_in_template() {
        let out = expand_outfile_template("out/{}/{}.conllu", "/var/data/sent.txt");
        assert_eq!(out, PathBuf::from("out/sent/sent.conllu"));
    }

    #[test]
    fn rejects_stdin_and_dash_with_placeholder_template() {
        let err_empty = resolve_inputs(&[], Some("out/{}.conllu")).unwrap_err();
        assert!(matches!(err_empty, CliError::Usage(_)));

        let err_dash = resolve_inputs(&["-".to_string()], Some("out/{}.conllu")).unwrap_err();
        assert!(matches!(err_dash, CliError::Usage(_)));

        let ok_single = resolve_inputs(&[], Some("out/all.conllu")).unwrap();
        assert_eq!(ok_single, vec![InputSource::Stdin]);
    }
}
