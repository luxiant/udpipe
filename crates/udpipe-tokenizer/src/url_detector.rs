//! Shared pure-Rust URL and email detector matching `ragel_tokenizer::ragel_url_email`.
//!
//! Used by [`crate::GenericTokenizer`], [`crate::CzechTokenizer`], and the upcoming
//! neural GRU tokenizer (`tokenizer-2`). Supports `version == 0` (disabled),
//! `version == 1` (legacy `urlpath`), and `version >= 2` (balanced parentheses and
//! Unicode alphanumeric `urlpath` characters).

// DD:DQ-31 — Implement ragel_url_email grammar and version branching in pure safe Rust.
// DD:DQ-34 — Follow ragel_tokenizer::ragel_url_email (v0/v1/v2) as the shared URL/email detector canon.
// DD:F-1 — Deterministic prefix matching with zero regex or unsafe dependencies.

use udpipe_infra::unicode::CategoryMask;

use crate::raw::{CharInfo, TokenSpan, make_span};

/// Attempts to match a URL or email token starting at `chars[*current]`.
///
/// When a match is found, pushes its [`TokenSpan`] to `spans`, advances `*current`
/// past the matched prefix, and returns `true`. When `version == 0` or no valid
/// URL/email prefix exists at `*current`, leaves `*current` unchanged and returns `false`.
pub(crate) fn tokenize_url_email(
    version: u8,
    chars: &[CharInfo],
    current: &mut usize,
    spans: &mut Vec<TokenSpan>,
) -> bool {
    let n = chars.len().saturating_sub(1);
    if version == 0 || *current >= n {
        return false;
    }

    let start = *current;
    let end = detect_url_email_end(version, &chars[..n], start);
    if end > start {
        spans.push(make_span(chars, start, end));
        *current = end;
        true
    } else {
        false
    }
}

/// Computes the longest matching end index in `chars` for `(url | email)` starting at `start`.
pub(crate) fn detect_url_email_end(version: u8, chars: &[CharInfo], start: usize) -> usize {
    if version == 0 || start >= chars.len() {
        return start;
    }

    let mut best = start;

    // Branch 1: email = username '@' hostname
    if let Some(after_user) = match_uchar_plus(chars, start)
        && after_user < chars.len()
        && chars[after_user].ch == '@'
    {
        for host_end in hostname_ends(chars, after_user + 1) {
            if host_end > best {
                best = host_end;
            }
        }
    }

    // Branch 2: url = protocol? user? host port? urlpath?
    // Try both without protocol and with protocol (if present at `start`).
    let mut proto_candidates = [start, 0];
    let mut proto_count = 1usize;
    if let Some(after_proto) = match_protocol(chars, start) {
        proto_candidates[1] = after_proto;
        proto_count = 2;
    }

    for &after_proto in &proto_candidates[..proto_count] {
        let mut user_candidates = [after_proto, 0];
        let mut user_count = 1usize;
        if let Some(after_user) = match_user(chars, after_proto) {
            user_candidates[1] = after_user;
            user_count = 2;
        }

        for &host_start in &user_candidates[..user_count] {
            for host_end in host_ends(chars, host_start) {
                if host_end > best {
                    best = host_end;
                }

                // Optional port = ':' digit*
                let mut port_candidates = [host_end, 0];
                let mut port_count = 1usize;
                if host_end < chars.len() && chars[host_end].ch == ':' {
                    let mut p = host_end + 1;
                    while p < chars.len() && chars[p].ch.is_ascii_digit() {
                        p += 1;
                    }
                    if p > best {
                        best = p;
                    }
                    port_candidates[1] = p;
                    port_count = 2;
                }

                // Optional urlpath starting with '/'
                for &path_start in &port_candidates[..port_count] {
                    if let Some(path_end) = match_urlpath(version, chars, path_start)
                        && path_end > best
                    {
                        best = path_end;
                    }
                }
            }
        }
    }

    best
}

#[inline]
fn is_uchar(ch: char) -> bool {
    ch.is_ascii_alphanumeric()
        || matches!(
            ch,
            '$' | '-' | '_' | '.' | '+' | '!' | '*' | '\'' | '(' | ')' | ',' | '%'
        )
}

#[inline]
fn is_xchar(ch: char) -> bool {
    is_uchar(ch) || matches!(ch, ';' | '/' | '?' | ':' | '@' | '&' | '=')
}

#[inline]
fn is_u_alnum(info: CharInfo) -> bool {
    info.ch.is_ascii_alphanumeric()
        || info
            .cat
            .intersects(CategoryMask::L | CategoryMask::M | CategoryMask::N)
}

#[inline]
fn is_v2_xchar_ending(ch: char) -> bool {
    is_xchar(ch) && !matches!(ch, '.' | '!' | '\'' | ',' | ';' | '?' | ':' | ')')
}

fn match_uchar_plus(chars: &[CharInfo], start: usize) -> Option<usize> {
    let mut i = start;
    while i < chars.len() && is_uchar(chars[i].ch) {
        i += 1;
    }
    if i > start { Some(i) } else { None }
}

/// Matches `protocol = alpha{3,} '://'`.
fn match_protocol(chars: &[CharInfo], start: usize) -> Option<usize> {
    let mut i = start;
    while i < chars.len() && chars[i].ch.is_ascii_alphabetic() {
        i += 1;
    }
    if i - start >= 3
        && i + 2 < chars.len()
        && chars[i].ch == ':'
        && chars[i + 1].ch == '/'
        && chars[i + 2].ch == '/'
    {
        Some(i + 3)
    } else {
        None
    }
}

/// Matches `user = username (':' password)? '@'`.
fn match_user(chars: &[CharInfo], start: usize) -> Option<usize> {
    let after_name = match_uchar_plus(chars, start)?;
    if after_name >= chars.len() {
        return None;
    }
    match chars[after_name].ch {
        '@' => Some(after_name + 1),
        ':' => {
            let after_pass = match_uchar_plus(chars, after_name + 1)?;
            if after_pass < chars.len() && chars[after_pass].ch == '@' {
                Some(after_pass + 1)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Collects all valid `host` (`hostname | hostnumber`) end indices starting at `start`.
fn host_ends(chars: &[CharInfo], start: usize) -> Vec<usize> {
    let mut ends = hostname_ends(chars, start);
    for ip_end in hostnumber_ends(chars, start) {
        if !ends.contains(&ip_end) {
            ends.push(ip_end);
        }
    }
    ends
}

/// Collects all valid `hostname = (subdomain '.')+ topdomain` end indices starting at `start`.
fn hostname_ends(chars: &[CharInfo], start: usize) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut pos = start;
    let mut subdomains = 0usize;

    while pos < chars.len() {
        if subdomains >= 1 {
            let mut alpha_end = pos;
            while alpha_end < chars.len() && chars[alpha_end].ch.is_ascii_alphabetic() {
                alpha_end += 1;
            }
            if alpha_end - pos >= 2 {
                ends.push(alpha_end);
            }
        }

        // Advance past one `subdomain '.'` where `subdomain = alnum | alnum (alnum | '-')* alnum`.
        if !chars[pos].ch.is_ascii_alphanumeric() {
            break;
        }
        let mut sub_end = pos + 1;
        while sub_end < chars.len()
            && (chars[sub_end].ch.is_ascii_alphanumeric() || chars[sub_end].ch == '-')
        {
            sub_end += 1;
        }
        if chars[sub_end - 1].ch == '-' || sub_end >= chars.len() || chars[sub_end].ch != '.' {
            break;
        }
        pos = sub_end + 1;
        subdomains += 1;
    }

    ends
}

/// Collects all valid `hostnumber = ip '.' ip '.' ip '.' ip` end indices starting at `start`.
fn hostnumber_ends(chars: &[CharInfo], start: usize) -> Vec<usize> {
    let mut pos = start;
    for _ in 0..3 {
        let Some(octet_end) = match_ip_octet_before_dot(chars, pos) else {
            return Vec::new();
        };
        pos = octet_end + 1;
    }

    let mut ends = Vec::new();
    for len in 1..=3 {
        if pos + len <= chars.len() && is_valid_ip_octet(&chars[pos..pos + len]) {
            ends.push(pos + len);
        }
    }
    ends
}

fn match_ip_octet_before_dot(chars: &[CharInfo], start: usize) -> Option<usize> {
    for len in 1..=3 {
        if start + len < chars.len()
            && chars[start + len].ch == '.'
            && is_valid_ip_octet(&chars[start..start + len])
        {
            return Some(start + len);
        }
    }
    None
}

/// Matches `ip = [0-9] | [1-9][0-9] | '1'[0-9][0-9] | '2'[0-4][0-9] | '25'[0-5]`.
fn is_valid_ip_octet(slice: &[CharInfo]) -> bool {
    match slice.len() {
        1 => slice[0].ch.is_ascii_digit(),
        2 => matches!(slice[0].ch, '1'..='9') && slice[1].ch.is_ascii_digit(),
        3 => matches!(
            (slice[0].ch, slice[1].ch, slice[2].ch),
            ('1', '0'..='9', '0'..='9') | ('2', '0'..='4', '0'..='9') | ('2', '5', '0'..='5')
        ),
        _ => false,
    }
}

/// Matches `urlpath` for version 1 or version >= 2 starting at `start`.
fn match_urlpath(version: u8, chars: &[CharInfo], start: usize) -> Option<usize> {
    if start >= chars.len() || chars[start].ch != '/' {
        return None;
    }

    let mut best = start + 1;
    let mut i = start + 1;

    if version < 2 {
        while i < chars.len() && is_xchar(chars[i].ch) {
            let ch = chars[i].ch;
            if ch.is_ascii_alphanumeric() || ch == '\'' || ch == ')' {
                best = i + 1;
            }
            i += 1;
        }
    } else {
        let mut parens = 0usize;
        while i < chars.len() {
            let info = chars[i];
            let ch = info.ch;
            if ch == '(' {
                parens += 1;
                best = i + 1;
            } else if ch == ')' {
                if parens > 0 {
                    parens -= 1;
                    best = i + 1;
                }
            } else if is_v2_xchar_ending(ch) || is_u_alnum(info) {
                best = i + 1;
            } else if !is_xchar(ch) {
                break;
            }
            i += 1;
        }
    }

    Some(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::build_char_table;

    fn detect(version: u8, input: &str) -> Option<&str> {
        let chars = build_char_table(input);
        let mut cur = 0usize;
        let mut spans = Vec::new();
        if tokenize_url_email(version, &chars, &mut cur, &mut spans) {
            spans[0].slice(input)
        } else {
            None
        }
    }

    #[test]
    fn detects_urls_emails_ips_and_version_differences() {
        assert_eq!(detect(0, "https://example.com"), None);
        assert_eq!(
            detect(2, "https://example.com/wiki/Rust_(programming_language)."),
            Some("https://example.com/wiki/Rust_(programming_language)")
        );
        assert_eq!(
            detect(2, "https://example.com/path),"),
            Some("https://example.com/path")
        );
        assert_eq!(
            detect(1, "https://example.com/path),"),
            Some("https://example.com/path)")
        );
        assert_eq!(
            detect(2, "https://cs.wikipedia.org/wiki/Příliš,"),
            Some("https://cs.wikipedia.org/wiki/Příliš")
        );
        assert_eq!(
            detect(1, "https://cs.wikipedia.org/wiki/Příliš,"),
            Some("https://cs.wikipedia.org/wiki/P")
        );
        assert_eq!(
            detect(2, "user.name+tag@sub.example.co.uk!"),
            Some("user.name+tag@sub.example.co.uk")
        );
        assert_eq!(
            detect(2, "http://user:pass@192.168.0.255:8080/a/b?x=1&y=2."),
            Some("http://user:pass@192.168.0.255:8080/a/b?x=1&y=2")
        );
        assert_eq!(detect(2, "999.1.2.3"), None);
        assert_eq!(detect(2, "127.0.0.1/test"), Some("127.0.0.1/test"));
        assert_eq!(detect(2, "hello.world"), Some("hello.world"));
        assert_eq!(detect(2, "a.b"), None);
    }
}
