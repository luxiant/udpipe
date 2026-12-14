// DD:DQ-1 — Enforce deny(unsafe_code) across workspace crates including xtask.
// DD:DQ-2 — Implement pure-Rust decision ledger verifier and multi-stage cargo xtask ci.
// DD:DQ-60 — Extend cargo xtask ci to verify both default inference and udpipe/train builds plus default tree isolation.
// DD:DQ-61 — Enforce 8-stage dual-feature CI and cargo tree -p udpipe --edges normal isolation check.
// DD:DQ-77 — Extend default udpipe dependency tree isolation check to forbid udpipe-server.
// DD:DQ-79 — Isolate default udpipe-cli dependency tree from udpipe-train and candle-core.
// DD:DQ-83 — Extend 8-stage CI to udpipe/train,udpipe-cli/train and dual default tree isolation checks.
// DD:DQ-85 — Update xtask CI feature flags and dependency tree checks to the udpipe-resf namespace.
// DD:DQ-87 — Expand cargo xtask ci to 10 stages with explicit default/train doctest runs, RUSTDOCFLAGS=-D warnings, and dual udpipe-resf/udpipe-resf-cli tree isolation.
// DD:DQ-89 — Finalize release-1 10-stage CI contract with explicit default/train cargo test --doc stages and dual tree isolation.
// DD:DQ-94 — Align xtask collapsible_if style with rust-version 1.95 and finalize release-2 10-stage CI baseline.
#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use serde_json::Value;

const REGISTER_SPECS: &[RegisterSpec] = &[
    RegisterSpec {
        name: "invariants",
        file: "invariants.json",
        id_kind: IdKind::Sequential("F-"),
        required_fields: &[
            "id",
            "title",
            "phase",
            "statement",
            "rationale",
            "enforcement",
        ],
    },
    RegisterSpec {
        name: "decisions",
        file: "decisions.json",
        id_kind: IdKind::Sequential("DQ-"),
        required_fields: &[
            "id",
            "title",
            "phase",
            "status",
            "summary",
            "rationale",
            "affected_crates",
        ],
    },
    RegisterSpec {
        name: "deferred",
        file: "deferred.json",
        id_kind: IdKind::Sequential("O-"),
        required_fields: &[
            "id",
            "title",
            "phase",
            "status",
            "close_reason",
            "trigger",
            "summary",
            "rationale",
        ],
    },
    RegisterSpec {
        name: "rejected",
        file: "rejected.json",
        id_kind: IdKind::Slug("rej:"),
        required_fields: &[
            "id",
            "title",
            "phase",
            "summary",
            "rationale",
            "alternative",
        ],
    },
    RegisterSpec {
        name: "glossary",
        file: "glossary.json",
        id_kind: IdKind::Slug("term:"),
        required_fields: &["id", "term", "phase", "definition"],
    },
];

const DECISION_STATUSES: &[&str] = &["확정", "대체됨"];
const DEFERRED_STATUSES: &[&str] = &["살아 있음", "발화", "닫힘"];
const DEFERRED_CLOSE_REASONS: &[&str] = &["소비", "해소", "철회", "기각"];

#[derive(Clone, Copy)]
enum IdKind {
    Sequential(&'static str),
    Slug(&'static str),
}

struct RegisterSpec {
    name: &'static str,
    file: &'static str,
    id_kind: IdKind,
    required_fields: &'static [&'static str],
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Violation {
    path: String,
    line: Option<usize>,
    message: String,
}

impl Violation {
    fn file(path: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            line: None,
            message: message.into(),
        }
    }

    fn line(path: impl Into<String>, line: usize, message: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            line: Some(line),
            message: message.into(),
        }
    }

    fn format(&self) -> String {
        match self.line {
            Some(line) => format!("{}:{}: {}", self.path, line, self.message),
            None => format!("{}: {}", self.path, self.message),
        }
    }
}

#[derive(Debug, Default)]
struct LedgerReport {
    register_counts: BTreeMap<String, usize>,
    total_entries: usize,
    dd_markers_verified: usize,
    production_unsafe_count: usize,
    production_forbidden_count: usize,
    violations: Vec<Violation>,
}

impl LedgerReport {
    fn print_summary(&self) {
        println!("Ledger verification passed:");
        for spec in REGISTER_SPECS {
            let count = self.register_counts.get(spec.name).copied().unwrap_or(0);
            println!("  {:<11} {}", format!("{}:", spec.name), count);
        }
        println!("  {:<11} {}", "total:", self.total_entries);
        println!("DD markers verified: {}", self.dd_markers_verified);
        println!("Production unsafe count: {}", self.production_unsafe_count);
        println!(
            "Production forbidden pattern count: {}",
            self.production_forbidden_count
        );
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return ExitCode::from(1);
    };

    let root = match workspace_root() {
        Ok(path) => path,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(1);
        }
    };

    match cmd {
        "check-ledger" => run_check_ledger(&root),
        "ci" => run_ci(&root),
        _ => {
            eprintln!("error: unknown xtask subcommand '{cmd}'");
            print_usage();
            ExitCode::from(1)
        }
    }
}

fn print_usage() {
    eprintln!("Usage: cargo xtask <check-ledger|ci>");
}

fn workspace_root() -> Result<PathBuf, String> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| "cannot resolve workspace root from CARGO_MANIFEST_DIR".to_string())
}

fn run_check_ledger(root: &Path) -> ExitCode {
    let report = check_ledger(root);
    if report.violations.is_empty() {
        report.print_summary();
        ExitCode::SUCCESS
    } else {
        eprintln!(
            "Ledger verification failed with {} violation(s):",
            report.violations.len()
        );
        for v in &report.violations {
            eprintln!("  {}", v.format());
        }
        ExitCode::from(1)
    }
}

struct CiStep {
    label: &'static str,
    args: &'static [&'static str],
    envs: &'static [(&'static str, &'static str)],
}

fn run_ci(root: &Path) -> ExitCode {
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());

    let steps: &[CiStep] = &[
        CiStep {
            label: "1/10 cargo fmt",
            args: &["fmt", "--all", "--", "--check"],
            envs: &[],
        },
        CiStep {
            label: "2/10 cargo clippy (default)",
            args: &[
                "clippy",
                "--workspace",
                "--all-targets",
                "--",
                "-D",
                "warnings",
            ],
            envs: &[],
        },
        CiStep {
            label: "3/10 cargo clippy (udpipe-resf/train,udpipe-resf-cli/train)",
            args: &[
                "clippy",
                "--workspace",
                "--all-targets",
                "--features",
                "udpipe-resf/train,udpipe-resf-cli/train",
                "--",
                "-D",
                "warnings",
            ],
            envs: &[],
        },
        CiStep {
            label: "4/10 cargo test (default)",
            args: &["test", "--workspace"],
            envs: &[],
        },
        CiStep {
            label: "5/10 cargo test (udpipe-resf/train,udpipe-resf-cli/train)",
            args: &[
                "test",
                "--workspace",
                "--features",
                "udpipe-resf/train,udpipe-resf-cli/train",
            ],
            envs: &[],
        },
        CiStep {
            label: "6/10 cargo test --doc (default)",
            args: &["test", "--doc", "--workspace"],
            envs: &[],
        },
        CiStep {
            label: "7/10 cargo test --doc (udpipe-resf/train,udpipe-resf-cli/train)",
            args: &[
                "test",
                "--doc",
                "--workspace",
                "--features",
                "udpipe-resf/train,udpipe-resf-cli/train",
            ],
            envs: &[],
        },
        CiStep {
            label: "8/10 cargo doc (default)",
            args: &["doc", "--workspace", "--no-deps"],
            envs: &[("RUSTDOCFLAGS", "-D warnings")],
        },
        CiStep {
            label: "9/10 cargo doc (udpipe-resf/train,udpipe-resf-cli/train)",
            args: &[
                "doc",
                "--workspace",
                "--no-deps",
                "--features",
                "udpipe-resf/train,udpipe-resf-cli/train",
            ],
            envs: &[("RUSTDOCFLAGS", "-D warnings")],
        },
    ];

    for step in steps {
        println!("==> [{}] {cargo} {}", step.label, step.args.join(" "));
        let mut command = Command::new(&cargo);
        command.current_dir(root).args(step.args);
        for (k, v) in step.envs {
            command.env(k, v);
        }

        match command.status() {
            Ok(status) if status.success() => {}
            Ok(status) => {
                eprintln!("CI step [{}] failed with status: {status}", step.label);
                return ExitCode::from(1);
            }
            Err(err) => {
                eprintln!("CI step [{}] failed to spawn: {err}", step.label);
                return ExitCode::from(1);
            }
        }
    }

    println!(
        "==> [10/10 check-ledger & default tree isolation] verifying docs/decisions, Rust sources, and default udpipe-resf/udpipe-resf-cli dependencies"
    );
    let ledger_code = run_check_ledger(root);
    if ledger_code != ExitCode::SUCCESS {
        return ledger_code;
    }

    let tree_code = check_default_inference_tree(&cargo, root);
    if tree_code == ExitCode::SUCCESS {
        println!("==> All 10 CI stages passed.");
    }
    tree_code
}

fn check_default_inference_tree(cargo: &str, root: &Path) -> ExitCode {
    let udpipe_code = check_tree_forbids(
        cargo,
        root,
        "udpipe-resf",
        &[
            "udpipe-resf-train",
            "candle-core",
            "udpipe-resf-server",
            "udpipe-resf-cli",
        ],
    );
    if udpipe_code != ExitCode::SUCCESS {
        return udpipe_code;
    }

    check_tree_forbids(
        cargo,
        root,
        "udpipe-resf-cli",
        &["udpipe-resf-train", "candle-core"],
    )
}

fn check_tree_forbids(
    cargo: &str,
    root: &Path,
    package: &str,
    forbidden_crates: &[&str],
) -> ExitCode {
    let args = ["tree", "-p", package, "--edges", "normal"];
    println!("==> [10/10 cargo tree] {cargo} {}", args.join(" "));
    let output = match Command::new(cargo).current_dir(root).args(args).output() {
        Ok(out) => out,
        Err(err) => {
            eprintln!("CI step [10/10 cargo tree -p {package}] failed to spawn: {err}");
            return ExitCode::from(1);
        }
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        eprintln!(
            "CI step [10/10 cargo tree -p {package}] failed with status {}:\n{stderr}",
            output.status
        );
        return ExitCode::from(1);
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut forbidden = Vec::new();
    for line in stdout.lines() {
        for &crate_name in forbidden_crates {
            if contains_tree_crate_token(line, crate_name) {
                forbidden.push((crate_name, line.trim().to_string()));
            }
        }
    }

    if !forbidden.is_empty() {
        eprintln!(
            "Default {package} dependency tree must not contain forbidden crates, found {} violation(s):",
            forbidden.len()
        );
        for (crate_name, line) in forbidden {
            eprintln!("  forbidden '{crate_name}' in: {line}");
        }
        return ExitCode::from(1);
    }

    let summary = forbidden_crates
        .iter()
        .map(|name| format!("0 {name}"))
        .collect::<Vec<_>>()
        .join(", ");
    println!("Default {package} dependency tree verified: {summary}.");
    ExitCode::SUCCESS
}

fn contains_tree_crate_token(line: &str, crate_name: &str) -> bool {
    line.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
        .any(|token| token == crate_name)
}

fn check_ledger(root: &Path) -> LedgerReport {
    let mut report = LedgerReport::default();
    let ledger_dir = root.join("docs").join("decisions");
    let mut known_ids = BTreeSet::new();

    // Rules 1 & 2: Validate all 5 JSON registers, schemas, ID syntax, uniqueness,
    // sequential numbering, and deferred status/close_reason consistency.
    for spec in REGISTER_SPECS {
        let rel_path = format!("docs/decisions/{}", spec.file);
        let full_path = ledger_dir.join(spec.file);
        let raw = match fs::read_to_string(&full_path) {
            Ok(text) => text,
            Err(err) => {
                report.violations.push(Violation::file(
                    &rel_path,
                    format!("failed to read file: {err}"),
                ));
                continue;
            }
        };

        let parsed: Value = match serde_json::from_str(&raw) {
            Ok(val) => val,
            Err(err) => {
                report.violations.push(Violation::file(
                    &rel_path,
                    format!("invalid JSON syntax: {err}"),
                ));
                continue;
            }
        };

        let Some(entries) = parsed.as_array() else {
            report.violations.push(Violation::file(
                &rel_path,
                "top-level JSON value must be an array",
            ));
            continue;
        };

        report
            .register_counts
            .insert(spec.name.to_string(), entries.len());
        report.total_entries += entries.len();

        let mut seq_numbers: Vec<usize> = Vec::new();

        for (idx, entry) in entries.iter().enumerate() {
            let Some(obj) = entry.as_object() else {
                report.violations.push(Violation::file(
                    &rel_path,
                    format!("entry[{idx}] must be a JSON object"),
                ));
                continue;
            };

            // Required fields check
            for &field in spec.required_fields {
                match obj.get(field) {
                    None => {
                        report.violations.push(Violation::file(
                            &rel_path,
                            format!("entry[{idx}] missing required field '{field}'"),
                        ));
                    }
                    Some(val) => {
                        validate_field_type(&rel_path, idx, spec.name, field, val, &mut report);
                    }
                }
            }

            // ID syntax and global uniqueness
            if let Some(id_val) = obj.get("id").and_then(Value::as_str) {
                match parse_id(spec.id_kind, id_val) {
                    Ok(Some(num)) => seq_numbers.push(num),
                    Ok(None) => {}
                    Err(reason) => {
                        report.violations.push(Violation::file(
                            &rel_path,
                            format!("entry[{idx}] invalid id '{id_val}': {reason}"),
                        ));
                    }
                }

                if !known_ids.insert(id_val.to_string()) {
                    report.violations.push(Violation::file(
                        &rel_path,
                        format!("duplicate id '{id_val}' across ledger registers"),
                    ));
                }
            }

            // Phase syntax
            if let Some(phase_val) = obj.get("phase").and_then(Value::as_str)
                && !is_valid_phase(phase_val)
            {
                report.violations.push(Violation::file(
                    &rel_path,
                    format!(
                        "entry[{idx}] invalid phase '{phase_val}' (expected '<arc>-<positive-int>')"
                    ),
                ));
            }

            // Register-specific semantic checks
            if spec.name == "decisions"
                && let Some(status) = obj.get("status").and_then(Value::as_str)
                && !DECISION_STATUSES.contains(&status)
            {
                report.violations.push(Violation::file(
                    &rel_path,
                    format!("entry[{idx}] invalid decision status '{status}'"),
                ));
            }

            if spec.name == "deferred" {
                validate_deferred_entry(&rel_path, idx, obj, &mut report);
            }
        }

        // Sequential numbering continuity check (1..=N without gaps)
        if let IdKind::Sequential(prefix) = spec.id_kind
            && !seq_numbers.is_empty()
        {
            let mut sorted = seq_numbers.clone();
            sorted.sort_unstable();
            for (pos, num) in sorted.iter().enumerate() {
                let expected = pos + 1;
                if *num != expected {
                    report.violations.push(Violation::file(
                        &rel_path,
                        format!(
                            "non-sequential {prefix} numbering: expected {prefix}{expected}, found {prefix}{num}"
                        ),
                    ));
                    break;
                }
            }
        }
    }

    // Collect all Rust source files in the repository (excluding target/ and .git/)
    let mut rs_files = Vec::new();
    collect_rs_files(root, root, &mut rs_files, &mut report);
    rs_files.sort();

    // Rules 3, 4, 5: Scan Rust files for DD markers, forbidden production patterns,
    // and DD markers leaked into #[error("...")] attributes.
    for rel in &rs_files {
        let full = root.join(rel);
        let rel_str = path_to_slash(rel);
        let source = match fs::read_to_string(&full) {
            Ok(text) => text,
            Err(err) => {
                report.violations.push(Violation::file(
                    &rel_str,
                    format!("failed to read Rust file: {err}"),
                ));
                continue;
            }
        };

        let is_production_file = is_production_source_path(&rel_str);
        scan_rust_source(
            &rel_str,
            &source,
            is_production_file,
            &known_ids,
            &mut report,
        );
    }

    report
}

fn validate_field_type(
    rel_path: &str,
    idx: usize,
    register_name: &str,
    field: &str,
    val: &Value,
    report: &mut LedgerReport,
) {
    if register_name == "deferred" && field == "close_reason" {
        if !(val.is_null() || val.as_str().is_some_and(|s| !s.trim().is_empty())) {
            report.violations.push(Violation::file(
                rel_path,
                format!("entry[{idx}] field 'close_reason' must be null or a non-empty string"),
            ));
        }
        return;
    }

    if register_name == "decisions" && field == "affected_crates" {
        match val.as_array() {
            Some(items) if !items.is_empty() => {
                for (item_idx, item) in items.iter().enumerate() {
                    if item.as_str().is_none_or(|s| s.trim().is_empty()) {
                        report.violations.push(Violation::file(
                            rel_path,
                            format!(
                                "entry[{idx}] field 'affected_crates[{item_idx}]' must be a non-empty string"
                            ),
                        ));
                    }
                }
            }
            _ => {
                report.violations.push(Violation::file(
                    rel_path,
                    format!(
                        "entry[{idx}] field 'affected_crates' must be a non-empty string array"
                    ),
                ));
            }
        }
        return;
    }

    if val.as_str().is_none_or(|s| s.trim().is_empty()) {
        report.violations.push(Violation::file(
            rel_path,
            format!("entry[{idx}] field '{field}' must be a non-empty string"),
        ));
    }
}

fn validate_deferred_entry(
    rel_path: &str,
    idx: usize,
    obj: &serde_json::Map<String, Value>,
    report: &mut LedgerReport,
) {
    let Some(status) = obj.get("status").and_then(Value::as_str) else {
        return;
    };

    if !DEFERRED_STATUSES.contains(&status) {
        report.violations.push(Violation::file(
            rel_path,
            format!("entry[{idx}] invalid deferred status '{status}'"),
        ));
        return;
    }

    let Some(close_reason) = obj.get("close_reason") else {
        return;
    };

    if status == "닫힘" {
        match close_reason.as_str() {
            Some(reason) if DEFERRED_CLOSE_REASONS.contains(&reason) => {}
            Some(reason) => {
                report.violations.push(Violation::file(
                    rel_path,
                    format!(
                        "entry[{idx}] closed deferred item has invalid close_reason '{reason}'"
                    ),
                ));
            }
            None => {
                report.violations.push(Violation::file(
                    rel_path,
                    format!("entry[{idx}] closed deferred item must specify a valid close_reason"),
                ));
            }
        }
    } else if !close_reason.is_null() {
        report.violations.push(Violation::file(
            rel_path,
            format!(
                "entry[{idx}] deferred item with status '{status}' must have close_reason = null"
            ),
        ));
    }
}

fn parse_id(kind: IdKind, id: &str) -> Result<Option<usize>, String> {
    match kind {
        IdKind::Sequential(prefix) => {
            let rest = id
                .strip_prefix(prefix)
                .ok_or_else(|| format!("must start with '{prefix}'"))?;
            if rest.is_empty() || rest.starts_with('0') || !rest.bytes().all(|b| b.is_ascii_digit())
            {
                return Err(format!("suffix '{rest}' must match [1-9][0-9]*"));
            }
            let num = rest
                .parse::<usize>()
                .map_err(|_| format!("integer overflow in id '{id}'"))?;
            Ok(Some(num))
        }
        IdKind::Slug(prefix) => {
            let rest = id
                .strip_prefix(prefix)
                .ok_or_else(|| format!("must start with '{prefix}'"))?;
            if rest.is_empty()
                || !rest
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
            {
                return Err(format!("slug '{rest}' must match [a-z0-9-]+"));
            }
            Ok(None)
        }
    }
}

fn is_valid_phase(phase: &str) -> bool {
    let Some((arc, num)) = phase.rsplit_once('-') else {
        return false;
    };
    if arc.is_empty()
        || !arc
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    {
        return false;
    }
    !num.is_empty() && !num.starts_with('0') && num.bytes().all(|b| b.is_ascii_digit())
}

fn collect_rs_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>, report: &mut LedgerReport) {
    let entries = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            report.violations.push(Violation::file(
                path_to_slash(dir.strip_prefix(root).unwrap_or(dir)),
                format!("failed to read directory: {err}"),
            ));
            return;
        }
    };

    for entry in entries {
        let entry = match entry {
            Ok(e) => e,
            Err(err) => {
                report.violations.push(Violation::file(
                    path_to_slash(dir.strip_prefix(root).unwrap_or(dir)),
                    format!("failed to read directory entry: {err}"),
                ));
                continue;
            }
        };

        let path = entry.path();
        let file_name = entry.file_name();
        let name = file_name.to_string_lossy();
        if name == "target" || name == ".git" {
            continue;
        }

        if path.is_dir() {
            collect_rs_files(root, &path, out, report);
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs")
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(rel.to_path_buf());
        }
    }
}

fn path_to_slash(path: &Path) -> String {
    path.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

fn is_production_source_path(rel_path: &str) -> bool {
    if rel_path.starts_with("src/") {
        return true;
    }
    if let Some(rest) = rel_path.strip_prefix("crates/")
        && let Some((_, after_crate)) = rest.split_once('/')
    {
        return after_crate.starts_with("src/");
    }
    false
}

struct LexedLine {
    code_only: String,
    code_and_strings: String,
    line_comment: Option<String>,
}

fn lex_rust_lines(source: &str) -> Vec<LexedLine> {
    let mut result = Vec::new();
    let mut block_comment_depth: usize = 0;
    let mut in_normal_string = false;
    let mut raw_string_hashes: Option<usize> = None;

    for raw_line in source.lines() {
        let bytes = raw_line.as_bytes();
        let mut i = 0;
        let mut code_only = String::new();
        let mut code_and_strings = String::new();
        let mut line_comment = None;

        while i < bytes.len() {
            if block_comment_depth > 0 {
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    block_comment_depth += 1;
                    i += 2;
                } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    block_comment_depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }

            if in_normal_string {
                let ch = raw_line[i..].chars().next().unwrap_or('\0');
                code_and_strings.push(ch);
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    let next_ch = raw_line[i + 1..].chars().next().unwrap_or('\0');
                    code_and_strings.push(next_ch);
                    i += 1 + next_ch.len_utf8();
                } else if bytes[i] == b'"' {
                    in_normal_string = false;
                    i += 1;
                } else {
                    i += ch.len_utf8();
                }
                continue;
            }

            if let Some(hashes) = raw_string_hashes {
                let ch = raw_line[i..].chars().next().unwrap_or('\0');
                code_and_strings.push(ch);
                if bytes[i] == b'"' {
                    let mut matched = 0;
                    while matched < hashes
                        && i + 1 + matched < bytes.len()
                        && bytes[i + 1 + matched] == b'#'
                    {
                        matched += 1;
                    }
                    if matched == hashes {
                        for _ in 0..hashes {
                            code_and_strings.push('#');
                        }
                        raw_string_hashes = None;
                        i += 1 + hashes;
                        continue;
                    }
                }
                i += ch.len_utf8();
                continue;
            }

            // Line comment starts
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                line_comment = Some(raw_line[i..].to_string());
                break;
            }

            // Block comment starts
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_comment_depth = 1;
                i += 2;
                continue;
            }

            // Raw string literals: r"...", r#"..."#, br"...", br#"..."#, cr"..."
            if let Some((prefix_len, hashes)) = detect_raw_string_start(bytes, i) {
                code_and_strings.push_str(&raw_line[i..i + prefix_len]);
                raw_string_hashes = Some(hashes);
                i += prefix_len;
                continue;
            }

            // Normal string literal
            if bytes[i] == b'"' {
                in_normal_string = true;
                code_and_strings.push('"');
                i += 1;
                continue;
            }

            // Character or byte literal (avoid confusing lifetimes like `'a`)
            if bytes[i] == b'\''
                && let Some(char_lit_len) = detect_char_literal(bytes, i)
            {
                code_and_strings.push_str(&raw_line[i..i + char_lit_len]);
                i += char_lit_len;
                continue;
            }

            let ch = raw_line[i..].chars().next().unwrap_or('\0');
            code_only.push(ch);
            code_and_strings.push(ch);
            i += ch.len_utf8();
        }

        result.push(LexedLine {
            code_only,
            code_and_strings,
            line_comment,
        });
    }

    result
}

fn detect_raw_string_start(bytes: &[u8], i: usize) -> Option<(usize, usize)> {
    // Ensure not preceded by identifier character
    if i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') {
        return None;
    }

    let r_pos = if bytes[i] == b'r' {
        i
    } else if (bytes[i] == b'b' || bytes[i] == b'c') && i + 1 < bytes.len() && bytes[i + 1] == b'r'
    {
        i + 1
    } else {
        return None;
    };

    let mut pos = r_pos + 1;
    let mut hashes = 0;
    while pos < bytes.len() && bytes[pos] == b'#' {
        hashes += 1;
        pos += 1;
    }
    if pos < bytes.len() && bytes[pos] == b'"' {
        Some((pos + 1 - i, hashes))
    } else {
        None
    }
}

fn detect_char_literal(bytes: &[u8], i: usize) -> Option<usize> {
    if i + 2 >= bytes.len() {
        return None;
    }
    if bytes[i + 1] == b'\\' {
        // Escaped char literal: '\n', '\'', '\x7f', '\u{...}'
        let mut pos = i + 2;
        if pos < bytes.len() {
            pos += 1;
        }
        while pos < bytes.len() && bytes[pos] != b'\'' {
            pos += 1;
        }
        if pos < bytes.len() && bytes[pos] == b'\'' {
            return Some(pos + 1 - i);
        }
        None
    } else {
        // Single UTF-8 scalar literal: 'a', '{', '한'
        let tail = std::str::from_utf8(&bytes[i + 1..]).ok()?;
        let ch = tail.chars().next()?;
        let end = i + 1 + ch.len_utf8();
        if end < bytes.len() && bytes[end] == b'\'' {
            Some(end + 1 - i)
        } else {
            None
        }
    }
}

fn scan_rust_source(
    rel_path: &str,
    source: &str,
    is_production_file: bool,
    known_ids: &BTreeSet<String>,
    report: &mut LedgerReport,
) {
    let lexed = lex_rust_lines(source);

    // Rule 3: Verify all // DD:<ID> markers across every .rs file in the repository.
    for (idx, line) in lexed.iter().enumerate() {
        let line_no = idx + 1;
        if let Some(comment) = &line.line_comment
            && let Some(id) = extract_dd_marker(comment)
        {
            if known_ids.contains(&id) {
                report.dd_markers_verified += 1;
            } else {
                report.violations.push(Violation::line(
                    rel_path,
                    line_no,
                    format!("unknown ledger ID '{id}' in DD marker"),
                ));
            }
        }
    }

    if !is_production_file {
        return;
    }

    // Rules 4 & 5: Scan production lines (excluding #[cfg(test)] items).
    let mut brace_depth: usize = 0;
    let mut pending_cfg_test = false;
    let mut cfg_test_exit_depth: Option<usize> = None;
    let mut in_error_attr = false;
    let mut error_attr_paren_depth: usize = 0;

    for (idx, line) in lexed.iter().enumerate() {
        let line_no = idx + 1;
        let code = &line.code_only;

        if contains_cfg_test(code) && cfg_test_exit_depth.is_none() {
            pending_cfg_test = true;
        }

        let in_test_section = pending_cfg_test || cfg_test_exit_depth.is_some();

        if !in_test_section {
            // Rule 4a: unsafe keyword
            if contains_word(code, "unsafe") {
                report.production_unsafe_count += 1;
                report.violations.push(Violation::line(
                    rel_path,
                    line_no,
                    "forbidden 'unsafe' usage in production source",
                ));
            }

            // Rule 4b: panic!, todo!, unimplemented!, .unwrap(), .unwrap_or_default()
            for (pattern, label) in [
                ("panic!", "panic!"),
                ("todo!", "todo!"),
                ("unimplemented!", "unimplemented!"),
                (".unwrap()", ".unwrap()"),
                (".unwrap_or_default()", ".unwrap_or_default()"),
            ] {
                if contains_pattern(code, pattern) {
                    report.production_forbidden_count += 1;
                    report.violations.push(Violation::line(
                        rel_path,
                        line_no,
                        format!("forbidden '{label}' in production source"),
                    ));
                }
            }

            // Rule 4c: .expect( without preceding // INVARIANT: comment
            if code.contains(".expect(") && !has_preceding_invariant_comment(&lexed, idx) {
                report.production_forbidden_count += 1;
                report.violations.push(Violation::line(
                    rel_path,
                    line_no,
                    "'.expect(' in production source requires a preceding '// INVARIANT:' comment",
                ));
            }

            // Rule 5: #[error("...")] must not contain DD: marker
            check_error_attr_for_dd(
                rel_path,
                line_no,
                &line.code_and_strings,
                &mut in_error_attr,
                &mut error_attr_paren_depth,
                report,
            );
        }

        // Update brace depth and #[cfg(test)] block tracking
        for ch in code.chars() {
            match ch {
                '{' => {
                    if pending_cfg_test && cfg_test_exit_depth.is_none() {
                        cfg_test_exit_depth = Some(brace_depth);
                        pending_cfg_test = false;
                    }
                    brace_depth += 1;
                }
                '}' => {
                    brace_depth = brace_depth.saturating_sub(1);
                    if let Some(exit_depth) = cfg_test_exit_depth
                        && brace_depth == exit_depth
                    {
                        cfg_test_exit_depth = None;
                    }
                }
                ';' if pending_cfg_test && cfg_test_exit_depth.is_none() => {
                    pending_cfg_test = false;
                }
                _ => {}
            }
        }
    }
}

fn extract_dd_marker(comment: &str) -> Option<String> {
    let trimmed = comment.trim_start_matches('/').trim_start();
    let rest = trimmed.strip_prefix("DD:")?;
    let id: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == ':' || *c == '_')
        .collect();
    Some(id)
}

fn contains_cfg_test(code: &str) -> bool {
    let compact: String = code.chars().filter(|c| !c.is_whitespace()).collect();
    compact.contains("#[cfg(test)]")
}

fn contains_word(code: &str, word: &str) -> bool {
    let bytes = code.as_bytes();
    let wlen = word.len();
    let mut start = 0;
    while let Some(pos) = code[start..].find(word) {
        let abs = start + pos;
        let before_ok = abs == 0 || !is_ident_byte(bytes[abs - 1]);
        let after_ok = abs + wlen >= bytes.len() || !is_ident_byte(bytes[abs + wlen]);
        if before_ok && after_ok {
            return true;
        }
        start = abs + wlen;
    }
    false
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_pattern(code: &str, pattern: &str) -> bool {
    if pattern.ends_with('!') {
        let bytes = code.as_bytes();
        let mut start = 0;
        while let Some(pos) = code[start..].find(pattern) {
            let abs = start + pos;
            let before_ok = abs == 0 || !is_ident_byte(bytes[abs - 1]);
            let after = code[abs + pattern.len()..].trim_start();
            if before_ok
                && (after.starts_with('(') || after.starts_with('[') || after.starts_with('{'))
            {
                return true;
            }
            start = abs + pattern.len();
        }
        false
    } else {
        code.contains(pattern)
    }
}

fn has_preceding_invariant_comment(lexed: &[LexedLine], line_idx: usize) -> bool {
    let mut cur = line_idx;
    let mut saw_comment = false;
    while cur > 0 {
        cur -= 1;
        let line = &lexed[cur];
        let code_trimmed = line.code_only.trim();
        let comment = line.line_comment.as_deref().map(str::trim);

        if code_trimmed.is_empty() && comment.is_none() {
            if saw_comment {
                break;
            }
            continue;
        }

        if code_trimmed.is_empty()
            && let Some(c) = comment
        {
            saw_comment = true;
            if c.contains("INVARIANT:") {
                return true;
            }
            continue;
        }

        break;
    }
    false
}

fn check_error_attr_for_dd(
    rel_path: &str,
    line_no: usize,
    code_and_strings: &str,
    in_error_attr: &mut bool,
    paren_depth: &mut usize,
    report: &mut LedgerReport,
) {
    let mut slice_start = 0;
    if !*in_error_attr {
        let Some(pos) = code_and_strings.find("#[error(") else {
            return;
        };
        *in_error_attr = true;
        *paren_depth = 0;
        slice_start = pos + "#[error".len();
    }

    let segment = &code_and_strings[slice_start..];
    if segment.contains("DD:") {
        report.violations.push(Violation::line(
            rel_path,
            line_no,
            "user-facing #[error(...)] attribute must not contain a 'DD:' marker",
        ));
    }

    for ch in segment.chars() {
        match ch {
            '(' => *paren_depth += 1,
            ')' => {
                *paren_depth = paren_depth.saturating_sub(1);
                if *paren_depth == 0 {
                    *in_error_attr = false;
                    break;
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_workspace(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!(
            "udpipe_xtask_test_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(dir.join("docs/decisions")).unwrap();
        fs::create_dir_all(dir.join("src")).unwrap();
        dir
    }

    fn write_valid_ledger(root: &Path) {
        let dir = root.join("docs/decisions");
        fs::write(
            dir.join("invariants.json"),
            r#"[
  {
    "id": "F-1",
    "title": "Determinism",
    "phase": "infra-1",
    "statement": "Deterministic outputs.",
    "rationale": "Reproducibility.",
    "enforcement": "CI tests."
  }
]"#,
        )
        .unwrap();
        fs::write(
            dir.join("decisions.json"),
            r#"[
  {
    "id": "DQ-1",
    "title": "Workspace",
    "phase": "infra-1",
    "status": "확정",
    "summary": "Multi-crate workspace.",
    "rationale": "Clean boundaries.",
    "affected_crates": ["udpipe-resf"]
  }
]"#,
        )
        .unwrap();
        fs::write(
            dir.join("deferred.json"),
            r#"[
  {
    "id": "O-1",
    "title": "Binary codec",
    "phase": "infra-1",
    "status": "살아 있음",
    "close_reason": null,
    "trigger": "infra-2",
    "summary": "Deferred to infra-2.",
    "rationale": "Needs measurement."
  }
]"#,
        )
        .unwrap();
        fs::write(
            dir.join("rejected.json"),
            r#"[
  {
    "id": "rej:pickle",
    "title": "No pickle",
    "phase": "infra-1",
    "summary": "Reject pickle.",
    "rationale": "Unsafe.",
    "alternative": "Native bundle."
  }
]"#,
        )
        .unwrap();
        fs::write(
            dir.join("glossary.json"),
            r#"[
  {
    "id": "term:bundle",
    "term": "Bundle",
    "phase": "infra-1",
    "definition": "Model archive format."
  }
]"#,
        )
        .unwrap();
    }

    #[test]
    fn valid_ledger_and_production_source_passes() {
        let root = make_temp_workspace("valid");
        write_valid_ledger(&root);
        fs::write(
            root.join("src/lib.rs"),
            "// DD:DQ-1 — Workspace root.\n\
             #![deny(unsafe_code)]\n\
             pub fn ok(x: Option<usize>) -> usize {\n\
                 // INVARIANT: x is guaranteed to be Some in this branch.\n\
                 if x.is_some() { x.expect(\"checked above\") } else { 0 }\n\
             }\n\
             #[cfg(test)]\n\
             mod tests {\n\
                 #[test]\n\
                 fn allows_unwrap_in_tests() {\n\
                     assert_eq!(Some(1).unwrap(), 1);\n\
                 }\n\
             }\n",
        )
        .unwrap();

        let report = check_ledger(&root);
        fs::remove_dir_all(&root).unwrap();

        assert!(
            report.violations.is_empty(),
            "unexpected violations: {:?}",
            report.violations
        );
        assert_eq!(report.total_entries, 5);
        assert_eq!(report.dd_markers_verified, 1);
        assert_eq!(report.production_unsafe_count, 0);
        assert_eq!(report.production_forbidden_count, 0);
    }

    #[test]
    fn detects_unknown_dd_marker() {
        let root = make_temp_workspace("unknown_dd");
        write_valid_ledger(&root);
        fs::write(
            root.join("src/lib.rs"),
            "// DD:DQ-999 — Nonexistent decision.\npub fn demo() {}\n",
        )
        .unwrap();

        let report = check_ledger(&root);
        fs::remove_dir_all(&root).unwrap();

        assert_eq!(report.violations.len(), 1);
        assert!(report.violations[0].message.contains("DQ-999"));
        assert_eq!(report.violations[0].line, Some(1));
    }

    #[test]
    fn detects_expect_without_invariant_comment() {
        let root = make_temp_workspace("expect_no_inv");
        write_valid_ledger(&root);
        fs::write(
            root.join("src/lib.rs"),
            "pub fn bad(x: Option<u32>) -> u32 {\n    x.expect(\"missing invariant\")\n}\n",
        )
        .unwrap();

        let report = check_ledger(&root);
        fs::remove_dir_all(&root).unwrap();

        assert_eq!(report.violations.len(), 1);
        assert!(report.violations[0].message.contains("INVARIANT:"));
        assert_eq!(report.production_forbidden_count, 1);
    }

    #[test]
    fn allows_unwrap_inside_cfg_test_only() {
        let root = make_temp_workspace("cfg_test");
        write_valid_ledger(&root);
        fs::write(
            root.join("src/lib.rs"),
            "pub fn prod() -> u32 { 1 }\n\
             #[cfg(test)]\n\
             mod tests {\n\
                 fn helper() -> u32 { Some(1).unwrap() }\n\
             }\n\
             pub fn prod_after() -> u32 { Some(2).unwrap() }\n",
        )
        .unwrap();

        let report = check_ledger(&root);
        fs::remove_dir_all(&root).unwrap();

        assert_eq!(report.violations.len(), 1);
        assert_eq!(report.violations[0].line, Some(6));
        assert!(report.violations[0].message.contains(".unwrap()"));
    }

    #[test]
    fn detects_deferred_status_and_close_reason_mismatch() {
        let root = make_temp_workspace("deferred_mismatch");
        write_valid_ledger(&root);
        fs::write(
            root.join("docs/decisions/deferred.json"),
            r#"[
  {
    "id": "O-1",
    "title": "Closed without reason",
    "phase": "infra-1",
    "status": "닫힘",
    "close_reason": null,
    "trigger": "infra-2",
    "summary": "Invalid closed state.",
    "rationale": "Test mismatch."
  },
  {
    "id": "O-2",
    "title": "Alive with reason",
    "phase": "infra-1",
    "status": "살아 있음",
    "close_reason": "소비",
    "trigger": "infra-2",
    "summary": "Invalid alive state.",
    "rationale": "Test mismatch."
  }
]"#,
        )
        .unwrap();

        let report = check_ledger(&root);
        fs::remove_dir_all(&root).unwrap();

        assert_eq!(report.violations.len(), 2);
        assert!(report.violations[0].message.contains("close_reason"));
        assert!(report.violations[1].message.contains("close_reason = null"));
    }

    #[test]
    fn detects_dd_marker_inside_error_attribute() {
        let root = make_temp_workspace("error_attr_dd");
        write_valid_ledger(&root);
        fs::write(
            root.join("src/lib.rs"),
            "#[error(\"failed per DD:DQ-1\")]\npub struct Dummy;\n",
        )
        .unwrap();

        let report = check_ledger(&root);
        fs::remove_dir_all(&root).unwrap();

        assert_eq!(report.violations.len(), 1);
        assert!(report.violations[0].message.contains("#[error(...)]"));
    }
}
