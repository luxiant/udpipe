//! Edit-script-based lemma rule generation and application compatible with UDPipe 2.
//!
//! Encodes casing transformations together with prefix/suffix edit scripts or
//! absolute replacements as deterministic classification labels without external
//! morphological dictionaries.

// DD:DQ-25 — Implement UDPipe 2 edit-script lemma rule generation and application.
// DD:DQ-29 — Use Unicode Full Case Mapping, original edit/LCStr tie-breaking, and Python-slice casing offset clamping.
// DD:term:lemma-rule — Encode casing and prefix/suffix or absolute lemma rules compatibly with udpipe2_dataset.py.
// DD:F-1 — Reject malformed lemma rules explicitly with UdpipeError::Format and avoid silent fallbacks.

use udpipe_resf_infra::{UdpipeError, UdpipeResult};

const CASE_UPPER: char = '↑';
const CASE_LOWER: char = '↓';
const CASE_LOWER_ZERO: &str = "↓0";
const RULE_SECTION_SEP: char = ';';
const RULE_PART_SEP: char = '¦';
const OP_ABSOLUTE: char = 'a';
const OP_DIFF: char = 'd';
const OP_COPY: char = '→';
const OP_DELETE: char = '-';
const OP_INSERT: char = '+';

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EditOp {
    Copy,
    Delete,
    Insert(char),
}

/// Generates a deterministic UDPipe 2 lemma edit-script rule mapping `form` to `lemma`.
///
/// The encoded format matches `UDPipe2Dataset._gen_lemma_rule` in `udpipe2_dataset.py`:
/// `<casing_script>;a<lowercase_lemma>` when no common substring exists, or
/// `<casing_script>;d<prefix_edit>¦<suffix_edit>` when a longest common substring is found.
///
/// Uses Rust standard Unicode Full Case Mapping (`str::to_lowercase`) and scalar
/// (`char`) indexing to remain compatible with Python's `str.lower()`.
#[must_use]
pub fn generate_lemma_rule(form: &str, lemma: &str, allow_copy: bool) -> String {
    let form_lower: Vec<char> = form.to_lowercase().chars().collect();

    let lemma_orig_chars: Vec<char> = lemma.chars().collect();
    let lemma_len = lemma_orig_chars.len();
    let half_len = lemma_len / 2;
    let mut previous_case: Option<char> = None;
    let mut lemma_casing = String::new();

    for (i, &ch) in lemma_orig_chars.iter().enumerate() {
        let case = if is_uppercase_change(ch) {
            CASE_UPPER
        } else {
            CASE_LOWER
        };
        if previous_case != Some(case) {
            if !lemma_casing.is_empty() {
                lemma_casing.push(RULE_PART_SEP);
            }
            lemma_casing.push(case);
            if i <= half_len {
                lemma_casing.push_str(&i.to_string());
            } else {
                let neg_distance = lemma_len - i;
                lemma_casing.push('-');
                lemma_casing.push_str(&neg_distance.to_string());
            }
            previous_case = Some(case);
        }
    }

    let lemma_lower: Vec<char> = lemma.to_lowercase().chars().collect();

    // Preserve original outer `l` / inner `f` loop order and strict `cpl > best`
    // comparison so longest-common-substring ties break identically to udpipe2_dataset.py.
    let mut best = 0usize;
    let mut best_form = 0usize;
    let mut best_lemma = 0usize;
    for l in 0..lemma_lower.len() {
        for f in 0..form_lower.len() {
            let mut cpl = 0usize;
            while f + cpl < form_lower.len()
                && l + cpl < lemma_lower.len()
                && form_lower[f + cpl] == lemma_lower[l + cpl]
            {
                cpl += 1;
            }
            if cpl > best {
                best = cpl;
                best_form = f;
                best_lemma = l;
            }
        }
    }

    let mut rule = lemma_casing;
    rule.push(RULE_SECTION_SEP);
    if best == 0 {
        rule.push(OP_ABSOLUTE);
        for ch in lemma_lower {
            rule.push(ch);
        }
    } else {
        let prefix = min_edit_script(
            &form_lower[..best_form],
            &lemma_lower[..best_lemma],
            allow_copy,
        );
        let suffix = min_edit_script(
            &form_lower[best_form + best..],
            &lemma_lower[best_lemma + best..],
            allow_copy,
        );
        rule.push(OP_DIFF);
        rule.push_str(&prefix);
        rule.push(RULE_PART_SEP);
        rule.push_str(&suffix);
    }
    rule
}

/// Applies a UDPipe 2 lemma edit-script `rule` to `form`.
///
/// Rejects syntactically malformed rules, unknown edit or casing operators,
/// invalid casing offsets, and diff scripts whose consumed source length exceeds
/// `form`'s lowercased scalar count with [`UdpipeError::Format`].
///
/// Valid casing offsets that exceed the intermediate lemma length are clamped to
/// `[0, lemma_len]` following Python slice semantics so rules predicted for
/// shorter unseen forms remain usable.
pub fn apply_lemma_rule(form: &str, rule: &str) -> UdpipeResult<String> {
    let (casing, body) = rule.split_once(RULE_SECTION_SEP).ok_or_else(|| {
        lemma_format_error("lemma rule must contain ';' separating casing and edit sections")
    })?;

    let mut body_chars = body.chars();
    let mut lemma = match body_chars.next() {
        Some(OP_ABSOLUTE) => body_chars.as_str().to_string(),
        Some(OP_DIFF) => {
            let diff_body = body_chars.as_str();
            let (prefix_str, suffix_str) =
                diff_body.split_once(RULE_PART_SEP).ok_or_else(|| {
                    lemma_format_error(
                        "diff lemma rule must contain '¦' separating prefix and suffix",
                    )
                })?;
            if suffix_str.contains(RULE_PART_SEP) {
                return Err(lemma_format_error(
                    "diff lemma rule must contain exactly two '¦'-separated edit scripts",
                ));
            }

            let (prefix_ops, prefix_source_len) = parse_edit_script(prefix_str)?;
            let (suffix_ops, suffix_source_len) = parse_edit_script(suffix_str)?;

            let form_lower: Vec<char> = form.to_lowercase().chars().collect();
            let consumed = prefix_source_len
                .checked_add(suffix_source_len)
                .ok_or_else(|| lemma_format_error("diff lemma rule source length overflow"))?;
            if consumed > form_lower.len() {
                return Err(lemma_format_error(format!(
                    "diff lemma rule consumes {consumed} chars, but form has only {} chars",
                    form_lower.len()
                )));
            }

            let stem_end = form_lower.len() - suffix_source_len;
            let mut result = String::new();
            apply_edit_ops(&prefix_ops, &form_lower, 0, &mut result)?;
            for &ch in &form_lower[prefix_source_len..stem_end] {
                result.push(ch);
            }
            apply_edit_ops(&suffix_ops, &form_lower, stem_end, &mut result)?;
            result
        }
        Some(other) => {
            return Err(lemma_format_error(format!(
                "unknown lemma rule operation '{other}'; expected 'a' or 'd'"
            )));
        }
        None => {
            return Err(lemma_format_error("lemma rule edit section is empty"));
        }
    };

    if !casing.is_empty() {
        for segment in casing.split(RULE_PART_SEP) {
            if segment == CASE_LOWER_ZERO {
                continue;
            }
            if segment.is_empty() {
                return Err(lemma_format_error("empty casing segment in lemma rule"));
            }

            let mut seg_chars = segment.chars();
            let case = match seg_chars.next() {
                Some(CASE_UPPER) => CASE_UPPER,
                Some(CASE_LOWER) => CASE_LOWER,
                Some(other) => {
                    return Err(lemma_format_error(format!(
                        "unknown casing operator '{other}'; expected '↑' or '↓'"
                    )));
                }
                None => {
                    return Err(lemma_format_error("empty casing segment in lemma rule"));
                }
            };

            let offset_str = seg_chars.as_str();
            let offset: isize = offset_str.parse().map_err(|_| {
                lemma_format_error(format!(
                    "invalid casing offset '{offset_str}' in lemma rule"
                ))
            })?;

            let lemma_chars: Vec<char> = lemma.chars().collect();
            let split_idx = clamp_python_slice_index(offset, lemma_chars.len());
            let prefix: String = lemma_chars[..split_idx].iter().collect();
            let tail_raw: String = lemma_chars[split_idx..].iter().collect();
            let tail = if case == CASE_UPPER {
                tail_raw.to_uppercase()
            } else {
                tail_raw.to_lowercase()
            };

            lemma.clear();
            lemma.push_str(&prefix);
            lemma.push_str(&tail);
        }
    }

    Ok(lemma)
}

fn is_uppercase_change(ch: char) -> bool {
    let mut lower = ch.to_lowercase();
    !(lower.next() == Some(ch) && lower.next().is_none())
}

fn min_edit_script(source: &[char], target: &[char], allow_copy: bool) -> String {
    let slen = source.len();
    let tlen = target.len();
    let max_cost = slen + tlen + 1;
    let mut table = vec![vec![(max_cost, String::new()); tlen + 1]; slen + 1];
    table[0][0] = (0, String::new());

    for i in 0..=slen {
        for j in 0..=tlen {
            if i == 0 && j == 0 {
                continue;
            }

            if allow_copy
                && i > 0
                && j > 0
                && source[i - 1] == target[j - 1]
                && table[i - 1][j - 1].0 < table[i][j].0
            {
                let mut script = table[i - 1][j - 1].1.clone();
                script.push(OP_COPY);
                table[i][j] = (table[i - 1][j - 1].0, script);
            }

            // Preserve original udpipe2_dataset.py tie-breaking condition (`a[i-1][j][0] < a[i][j][0]`).
            if i > 0 && table[i - 1][j].0 < table[i][j].0 {
                let mut script = table[i - 1][j].1.clone();
                script.push(OP_DELETE);
                table[i][j] = (table[i - 1][j].0 + 1, script);
            }

            // Preserve original udpipe2_dataset.py tie-breaking condition (`a[i][j-1][0] < a[i][j][0]`).
            if j > 0 && table[i][j - 1].0 < table[i][j].0 {
                let mut script = table[i][j - 1].1.clone();
                script.push(OP_INSERT);
                script.push(target[j - 1]);
                table[i][j] = (table[i][j - 1].0 + 1, script);
            }
        }
    }

    table[slen][tlen].1.clone()
}

fn parse_edit_script(script: &str) -> UdpipeResult<(Vec<EditOp>, usize)> {
    let mut ops = Vec::new();
    let mut source_len = 0usize;
    let mut chars = script.chars();

    while let Some(ch) = chars.next() {
        match ch {
            OP_COPY => {
                ops.push(EditOp::Copy);
                source_len += 1;
            }
            OP_DELETE => {
                ops.push(EditOp::Delete);
                source_len += 1;
            }
            OP_INSERT => {
                let inserted = chars.next().ok_or_else(|| {
                    lemma_format_error("dangling '+' operator in lemma edit script")
                })?;
                ops.push(EditOp::Insert(inserted));
            }
            other => {
                return Err(lemma_format_error(format!(
                    "unknown operator '{other}' in lemma edit script"
                )));
            }
        }
    }

    Ok((ops, source_len))
}

fn apply_edit_ops(
    ops: &[EditOp],
    form_lower: &[char],
    start_offset: usize,
    output: &mut String,
) -> UdpipeResult<()> {
    let mut offset = start_offset;
    for &op in ops {
        match op {
            EditOp::Copy => {
                let ch = *form_lower.get(offset).ok_or_else(|| {
                    lemma_format_error("lemma edit script copy offset out of bounds")
                })?;
                output.push(ch);
                offset += 1;
            }
            EditOp::Delete => {
                if offset >= form_lower.len() {
                    return Err(lemma_format_error(
                        "lemma edit script delete offset out of bounds",
                    ));
                }
                offset += 1;
            }
            EditOp::Insert(ch) => {
                output.push(ch);
            }
        }
    }
    Ok(())
}

fn clamp_python_slice_index(offset: isize, len: usize) -> usize {
    if offset >= 0 {
        usize::try_from(offset).unwrap_or(usize::MAX).min(len)
    } else {
        len.saturating_sub(offset.unsigned_abs())
    }
}

fn lemma_format_error(message: impl Into<String>) -> UdpipeError {
    UdpipeError::Format {
        format: "lemma_rule".to_string(),
        line: None,
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_original_udpipe2_dataset_golden_vectors() {
        // Golden vectors cross-verified directly against udpipe2_dataset.py
        // (_gen_lemma_rule and _apply_lemma_rule) under Python 3.13.13.
        let vectors: [(&str, &str, bool, &str, &str); 44] = [
            ("cats", "cat", false, "↓0;d¦-", "cat"),
            ("cats", "cat", true, "↓0;d¦-", "cat"),
            ("running", "run", false, "↓0;d¦----", "run"),
            ("running", "run", true, "↓0;d¦----", "run"),
            ("went", "go", false, "↓0;ago", "go"),
            ("went", "go", true, "↓0;ago", "go"),
            ("Prague", "Prague", false, "↑0¦↓1;d¦", "Prague"),
            ("Prague", "Prague", true, "↑0¦↓1;d¦", "Prague"),
            ("iPhone", "iPhone", false, "↓0¦↑1¦↓2;d¦", "iPhone"),
            ("iPhone", "iPhone", true, "↓0¦↑1¦↓2;d¦", "iPhone"),
            ("McDonald", "McDonald", false, "↑0¦↓1¦↑2¦↓3;d¦", "McDonald"),
            ("McDonald", "McDonald", true, "↑0¦↓1¦↑2¦↓3;d¦", "McDonald"),
            ("NATO", "NATO", false, "↑0;d¦", "NATO"),
            ("NATO", "NATO", true, "↑0;d¦", "NATO"),
            ("nejkrásnější", "krásný", false, "↓0;d---¦----+ý", "krásný"),
            ("nejkrásnější", "krásný", true, "↓0;d---¦----+ý", "krásný"),
            ("děti", "dítě", false, "↓0;d¦---+í+t+ě", "dítě"),
            ("děti", "dítě", true, "↓0;d¦-+í→-+ě", "dítě"),
            ("škola", "škola", false, "↓0;d¦", "škola"),
            ("škola", "škola", true, "↓0;d¦", "škola"),
            ("Česká", "český", false, "↓0;d¦-+ý", "český"),
            ("Česká", "český", true, "↓0;d¦-+ý", "český"),
            ("Häuser", "Haus", false, "↑0¦↓1;d--+h+a¦--", "Haus"),
            ("Häuser", "Haus", true, "↑0¦↓1;d→-+a¦--", "Haus"),
            ("straße", "Straße", false, "↑0¦↓1;d¦", "Strasse"),
            ("straße", "Straße", true, "↑0¦↓1;d¦", "Strasse"),
            ("ΟΔΥΣΣΕΥΣ", "Οδυσσεύς", false, "↑0¦↓1;d¦--+ύ+ς", "Οδυσσεύς"),
            ("ΟΔΥΣΣΕΥΣ", "Οδυσσεύς", true, "↑0¦↓1;d¦-+ύ→", "Οδυσσεύς"),
            (
                "İstanbul",
                "İstanbul",
                false,
                "↑0¦↓1;d¦",
                "I\u{0307}stanbul",
            ),
            ("İstanbul", "İstanbul", true, "↑0¦↓1;d¦", "I\u{0307}stanbul"),
            ("İSTANBUL", "istanbul", false, "↓0;d--+i¦", "istanbul"),
            ("İSTANBUL", "istanbul", true, "↓0;d→-¦", "istanbul"),
            ("한국어를", "한국어", false, "↓0;d¦-", "한국어"),
            ("한국어를", "한국어", true, "↓0;d¦-", "한국어"),
            (
                "abracadabra",
                "brcdbr",
                false,
                "↓0;d-¦--------+c+d+b+r",
                "brcdbr",
            ),
            ("abracadabra", "brcdbr", true, "↓0;d-¦-→-→-→→-", "brcdbr"),
            ("...", "...", false, "↓0;d¦", "..."),
            ("...", "...", true, "↓0;d¦", "..."),
            ("", "", false, ";a", ""),
            ("", "", true, ";a", ""),
            ("abc", "", false, ";a", ""),
            ("abc", "", true, ";a", ""),
            ("", "xyz", false, "↓0;axyz", "xyz"),
            ("", "xyz", true, "↓0;axyz", "xyz"),
        ];

        for (form, lemma, allow_copy, expected_rule, expected_applied) in vectors {
            let rule = generate_lemma_rule(form, lemma, allow_copy);
            assert_eq!(
                rule, expected_rule,
                "rule mismatch for form={form:?}, lemma={lemma:?}, allow_copy={allow_copy}"
            );
            let applied = apply_lemma_rule(form, &rule).unwrap();
            assert_eq!(
                applied, expected_applied,
                "applied mismatch for form={form:?}, rule={rule:?}"
            );
        }
    }

    #[test]
    fn clamps_valid_casing_offsets_on_short_forms_and_rejects_malformed_rules() {
        // Valid casing offsets exceeding length clamp following Python slicing.
        assert_eq!(apply_lemma_rule("ab", "↑-5;d¦").unwrap(), "AB");
        assert_eq!(apply_lemma_rule("ab", "↓0¦↑10;d¦").unwrap(), "ab");
        assert_eq!(apply_lemma_rule("ab", "↑0¦↓-1;d¦").unwrap(), "Ab");

        let malformed = [
            "",
            "no-semicolon",
            "↓0;",
            "↓0;xfoo",
            "↓0;dno-broken-bar",
            "↓0;da¦b¦c",
            "↓0;d?¦",
            "↓0;d+¦",
            "↓0;d---¦", // consumes 3 chars from 2-char form
            "↓0;d-¦--", // consumes 3 chars from 2-char form
            "X0;d¦",
            "↑abc;d¦",
            "↑0¦;d¦",
        ];
        for bad_rule in malformed {
            let err = apply_lemma_rule("ab", bad_rule).unwrap_err();
            assert!(
                matches!(
                    err,
                    UdpipeError::Format {
                        ref format,
                        line: None,
                        ..
                    } if format == "lemma_rule"
                ),
                "expected UdpipeError::Format for rule={bad_rule:?}, got {err:?}"
            );
        }
    }
}
