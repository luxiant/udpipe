//! UDPipe `named_values` option string parser and canonical formatter.
//!
//! Matches UDPipe 1's `src/utils/named_values.h` syntax (`;` separator, `=`
//! key-value delimiter, `data:<len>:<bytes>` length-prefixed values, duplicate
//! flag preservation) while splitting pure in-memory parsing from filesystem
//! `file:<path>` loading.

// DD:DQ-11 — Implement deterministic named_values parser and canonical formatter.
// DD:F-1 — Reject malformed inputs and negative data lengths explicitly without silent fallback.

use std::collections::BTreeMap;
use std::fs;

use crate::error::{UdpipeError, UdpipeResult};

const FILE_PREFIX: &str = "file:";
const DATA_PREFIX: &str = "data:";

/// Deterministically ordered map of UDPipe named option values.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NamedValues {
    entries: BTreeMap<String, String>,
}

impl NamedValues {
    /// Creates an empty [`NamedValues`] collection.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    // DD:DQ-13 — Separate pure parse from parse_with_files and preserve duplicate flag and data: rules.
    /// Parses a UDPipe `named_values` option string strictly in memory.
    ///
    /// Rejects `key=file:<path>` entries with [`UdpipeError::InvalidOption`] to
    /// prevent unintended filesystem reads during pure option parsing. Use
    /// [`Self::parse_with_files`] when `file:` references are explicitly desired.
    pub fn parse(input: &str) -> UdpipeResult<Self> {
        Self::parse_internal(input, false)
    }

    /// Parses a UDPipe `named_values` option string, allowing `key=file:<path>`
    /// entries to read UTF-8 file contents from disk.
    pub fn parse_with_files(input: &str) -> UdpipeResult<Self> {
        Self::parse_internal(input, true)
    }

    fn parse_internal(input: &str, allow_files: bool) -> UdpipeResult<Self> {
        let mut entries = BTreeMap::new();
        let bytes = input.as_bytes();
        let mut start = 0;

        while start < bytes.len() {
            while start < bytes.len() && bytes[start] == b';' {
                start += 1;
            }
            if start >= bytes.len() {
                break;
            }

            let tail = &input[start..];
            let delim_rel = tail.find(['=', ';']);
            let name_end = match delim_rel {
                Some(rel) => start + rel,
                None => bytes.len(),
            };
            let name = input[start..name_end].to_string();

            if name_end == bytes.len() {
                // Flag-only key at end of input: preserve existing value if already set.
                entries.entry(name).or_default();
                start = bytes.len();
            } else if bytes[name_end] == b';' {
                // Flag-only key followed by ';': preserve existing value if already set.
                entries.entry(name).or_default();
                start = name_end + 1;
            } else {
                // Key with '=' delimiter
                let val_start = name_end + 1;
                let rest = &input[val_start..];

                if let Some(after_file) = rest.strip_prefix(FILE_PREFIX) {
                    let path_len = after_file.find(';').unwrap_or(after_file.len());
                    let file_path = &after_file[..path_len];
                    if !allow_files {
                        return Err(UdpipeError::InvalidOption(format!(
                            "file-backed option '{name}=file:{file_path}' is not permitted in pure parse mode"
                        )));
                    }
                    let contents = fs::read_to_string(file_path)
                        .map_err(|err| UdpipeError::io_with_path(file_path, &err))?;
                    entries.insert(name, contents);
                    start = val_start
                        + FILE_PREFIX.len()
                        + path_len
                        + usize::from(path_len < after_file.len());
                } else if let Some(after_data) = rest.strip_prefix(DATA_PREFIX) {
                    let Some(colon_rel) = after_data.find(':') else {
                        return Err(UdpipeError::InvalidOption(format!(
                            "cannot parse named values, data size of value '{name}' not terminated"
                        )));
                    };

                    let size_str = &after_data[..colon_rel];
                    let data_len = parse_non_negative_data_size(size_str, &name)?;

                    let data_start = val_start + DATA_PREFIX.len() + colon_rel + 1;
                    let data_end = data_start.checked_add(data_len).ok_or_else(|| {
                        UdpipeError::InvalidOption(format!(
                            "cannot parse named values, data size overflow for value '{name}'"
                        ))
                    })?;

                    if data_end > bytes.len() {
                        return Err(UdpipeError::InvalidOption(format!(
                            "cannot parse named values, value '{name}' shorter than specified length {data_len}"
                        )));
                    }
                    if !input.is_char_boundary(data_end) {
                        return Err(UdpipeError::InvalidOption(format!(
                            "cannot parse named values, byte length {data_len} of value '{name}' splits a UTF-8 character"
                        )));
                    }
                    if data_end < bytes.len() && bytes[data_end] != b';' {
                        return Err(UdpipeError::InvalidOption(format!(
                            "cannot parse named values, value '{name}' not terminated by semicolon"
                        )));
                    }

                    entries.insert(name, input[data_start..data_end].to_string());
                    start = data_end + usize::from(data_end < bytes.len());
                } else {
                    let val_len = rest.find(';').unwrap_or(rest.len());
                    entries.insert(name, rest[..val_len].to_string());
                    start = val_start + val_len + usize::from(val_len < rest.len());
                }
            }
        }

        Ok(Self { entries })
    }

    /// Inserts or overwrites a key-value pair and returns any previous value.
    pub fn insert(&mut self, key: impl Into<String>, value: impl Into<String>) -> Option<String> {
        self.entries.insert(key.into(), value.into())
    }

    /// Returns the value associated with `key`, if present.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries.get(key).map(String::as_str)
    }

    /// Returns `true` if `key` exists in the option map.
    #[must_use]
    pub fn contains_key(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }

    /// Returns `true` if there are no option entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the number of option entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Iterates over all `(key, value)` pairs in deterministic sorted key order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    /// Returns a reference to the underlying deterministic `BTreeMap`.
    #[must_use]
    pub const fn entries(&self) -> &BTreeMap<String, String> {
        &self.entries
    }

    /// Parses an optional boolean option value.
    ///
    /// Empty string values (flag-style keys such as `normalized_spaces`), `"1"`,
    /// `"true"`, and `"yes"` (ASCII case-insensitive) evaluate to `true`;
    /// `"0"`, `"false"`, and `"no"` evaluate to `false`.
    pub fn get_bool(&self, key: &str) -> UdpipeResult<Option<bool>> {
        let Some(raw) = self.get(key) else {
            return Ok(None);
        };
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("true")
            || trimmed.eq_ignore_ascii_case("yes")
            || trimmed == "1"
        {
            Ok(Some(true))
        } else if trimmed.eq_ignore_ascii_case("false")
            || trimmed.eq_ignore_ascii_case("no")
            || trimmed == "0"
        {
            Ok(Some(false))
        } else {
            Err(UdpipeError::InvalidOption(format!(
                "invalid boolean value '{raw}' for option '{key}'"
            )))
        }
    }

    /// Parses an optional unsigned integer option value.
    pub fn get_usize(&self, key: &str) -> UdpipeResult<Option<usize>> {
        let Some(raw) = self.get(key) else {
            return Ok(None);
        };
        raw.trim().parse::<usize>().map(Some).map_err(|_| {
            UdpipeError::InvalidOption(format!("invalid usize value '{raw}' for option '{key}'"))
        })
    }

    /// Parses an optional finite floating-point option value.
    pub fn get_f64(&self, key: &str) -> UdpipeResult<Option<f64>> {
        let Some(raw) = self.get(key) else {
            return Ok(None);
        };
        let parsed = raw.trim().parse::<f64>().map_err(|_| {
            UdpipeError::InvalidOption(format!("invalid f64 value '{raw}' for option '{key}'"))
        })?;
        if !parsed.is_finite() {
            return Err(UdpipeError::InvalidOption(format!(
                "non-finite f64 value '{raw}' for option '{key}'"
            )));
        }
        Ok(Some(parsed))
    }

    /// Formats the options in deterministic sorted key order such that
    /// [`NamedValues::parse`] round-trips losslessly.
    ///
    /// Values containing `;` or `=`, or starting with `file:` or `data:`, are
    /// encoded using `data:<byte_len>:<bytes>`.
    #[must_use]
    pub fn format_canonical(&self) -> String {
        let mut out = String::new();
        for (idx, (key, value)) in self.entries.iter().enumerate() {
            if idx > 0 {
                out.push(';');
            }
            out.push_str(key);
            if value.is_empty() {
                continue;
            }
            out.push('=');
            if needs_data_encoding(value) {
                out.push_str(DATA_PREFIX);
                out.push_str(&value.len().to_string());
                out.push(':');
                out.push_str(value);
            } else {
                out.push_str(value);
            }
        }
        out
    }
}

fn needs_data_encoding(value: &str) -> bool {
    value.contains(';')
        || value.contains('=')
        || value.starts_with(FILE_PREFIX)
        || value.starts_with(DATA_PREFIX)
}

fn parse_non_negative_data_size(raw: &str, key: &str) -> UdpipeResult<usize> {
    let trimmed =
        raw.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c'));
    if trimmed.is_empty() {
        return Err(UdpipeError::InvalidOption(format!(
            "empty data size for option '{key}'"
        )));
    }
    if trimmed.starts_with('-') {
        return Err(UdpipeError::InvalidOption(format!(
            "negative data size '{raw}' for option '{key}'"
        )));
    }
    let digits = trimmed.strip_prefix('+').unwrap_or(trimmed);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(UdpipeError::InvalidOption(format!(
            "invalid data size '{raw}' for option '{key}'"
        )));
    }
    digits.parse::<usize>().map_err(|_| {
        UdpipeError::InvalidOption(format!(
            "data size '{raw}' overflows usize for option '{key}'"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn parses_empty_flags_and_normal_pairs() {
        assert!(NamedValues::parse("").unwrap().is_empty());
        assert!(NamedValues::parse(";;;").unwrap().is_empty());

        let parsed = NamedValues::parse(";normalized_spaces;;ranges;beam_search=5;").unwrap();
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed.get("normalized_spaces"), Some(""));
        assert_eq!(parsed.get("ranges"), Some(""));
        assert_eq!(parsed.get("beam_search"), Some("5"));
        assert_eq!(parsed.get_bool("normalized_spaces").unwrap(), Some(true));
        assert_eq!(parsed.get_usize("beam_search").unwrap(), Some(5));
        assert_eq!(parsed.get_usize("missing").unwrap(), None);
    }

    #[test]
    fn preserves_duplicate_flag_rule_and_overwrites_on_equals() {
        // Original named_values.h: `k=1;k` keeps "1", whereas `k=1;k=` clears to "".
        let kept = NamedValues::parse("k=1;k").unwrap();
        assert_eq!(kept.get("k"), Some("1"));

        let cleared = NamedValues::parse("k=1;k=").unwrap();
        assert_eq!(cleared.get("k"), Some(""));

        let overwritten = NamedValues::parse("k=1;k=2").unwrap();
        assert_eq!(overwritten.get("k"), Some("2"));

        // Whitespace is preserved verbatim, matching original named_values.h.
        let ws = NamedValues::parse(" key = val ").unwrap();
        assert_eq!(ws.get(" key "), Some(" val "));
    }

    #[test]
    fn parses_and_validates_data_length_prefixed_values() {
        let parsed = NamedValues::parse("a=data:5:x;y=z;b=ok").unwrap();
        assert_eq!(parsed.get("a"), Some("x;y=z"));
        assert_eq!(parsed.get("b"), Some("ok"));

        // UTF-8 byte length support
        let czech = "ěšč";
        let input = format!("txt=data:{}:{czech}", czech.len());
        let parsed_utf8 = NamedValues::parse(&input).unwrap();
        assert_eq!(parsed_utf8.get("txt"), Some(czech));

        // Error cases
        assert!(matches!(
            NamedValues::parse("a=data:5"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            NamedValues::parse("a=data:-1:x"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            NamedValues::parse("a=data:10:short"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            NamedValues::parse("a=data:2:abx"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            NamedValues::parse("a=data:1:ě"),
            Err(UdpipeError::InvalidOption(_))
        ));
    }

    #[test]
    fn separates_file_option_between_parse_and_parse_with_files() {
        // Pure parse rejects file:
        assert!(matches!(
            NamedValues::parse("cfg=file:/tmp/nonexistent.txt"),
            Err(UdpipeError::InvalidOption(_))
        ));

        // parse_with_files returns Io error with path when missing
        let missing =
            NamedValues::parse_with_files("cfg=file:/tmp/definitely_missing_udpipe_file.txt")
                .unwrap_err();
        assert!(matches!(missing, UdpipeError::Io { path: Some(_), .. }));

        // parse_with_files reads existing UTF-8 file
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_path = env::temp_dir().join(format!(
            "udpipe_named_values_{}_{}.txt",
            std::process::id(),
            nanos
        ));
        fs::write(&tmp_path, "hello;world=1").unwrap();
        let input = format!("payload=file:{};flag", tmp_path.display());
        let parsed = NamedValues::parse_with_files(&input).unwrap();
        fs::remove_file(&tmp_path).unwrap();

        assert_eq!(parsed.get("payload"), Some("hello;world=1"));
        assert_eq!(parsed.get("flag"), Some(""));
    }

    #[test]
    fn canonical_formatting_round_trips_losslessly() {
        let mut opts = NamedValues::new();
        opts.insert("flag", "");
        opts.insert("simple", "42");
        opts.insert("semi", "a;b=c");
        opts.insert("looks_like_file", "file:/etc/passwd");
        opts.insert("looks_like_data", "data:3:abc");

        let canonical = opts.format_canonical();
        assert_eq!(
            canonical,
            "flag;looks_like_data=data:10:data:3:abc;looks_like_file=data:16:file:/etc/passwd;semi=data:5:a;b=c;simple=42"
        );

        let reparsed = NamedValues::parse(&canonical).unwrap();
        assert_eq!(reparsed, opts);
    }

    #[test]
    fn typed_getters_report_invalid_conversions() {
        let parsed = NamedValues::parse("b=maybe;u=-5;f=NaN;ok_f=-0.5;ok_b=false").unwrap();
        assert!(matches!(
            parsed.get_bool("b"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            parsed.get_usize("u"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            parsed.get_f64("f"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert_eq!(parsed.get_f64("ok_f").unwrap(), Some(-0.5));
        assert_eq!(parsed.get_bool("ok_b").unwrap(), Some(false));
    }
}
