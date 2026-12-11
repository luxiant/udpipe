//! Integration tests verifying top-level `udpipe` facade re-exports.

use std::io::Cursor;

use udpipe::infra::hash::{FNV1A_64_OFFSET_BASIS, fnv1a_64, fnv1a_64_str};
use udpipe::infra::json::{
    JsonValue, Udpipe2Manifest, from_json_str, read_jsonl, to_json_string, write_jsonl,
};
use udpipe::infra::unicode::{
    CategoryMask, category_mask, normalize_nfc, normalize_nfd, to_titlecase, validate_utf8,
};
use udpipe::{NamedValues, UdpipeError, UdpipeResult};

fn parse_and_extract_beam(options: &str) -> UdpipeResult<usize> {
    let parsed = NamedValues::parse(options)?;
    Ok(parsed.get_usize("beam_search")?.unwrap_or(5))
}

#[test]
fn facade_propagates_errors_cleanly() {
    assert_eq!(parse_and_extract_beam("beam_search=8").unwrap(), 8);
    assert_eq!(parse_and_extract_beam("").unwrap(), 5);

    let err = parse_and_extract_beam("beam_search=not_a_number").unwrap_err();
    assert!(matches!(err, UdpipeError::InvalidOption(_)));

    let unimpl = UdpipeError::unimplemented("O-1");
    assert_eq!(unimpl, UdpipeError::Unimplemented { deferred_id: "O-1" });
}

#[test]
fn facade_exposes_unicode_validation_casing_and_normalization() {
    assert_eq!(
        validate_utf8("Příliš 한글".as_bytes()).unwrap(),
        "Příliš 한글"
    );
    assert!(matches!(
        validate_utf8(&[0xC3, 0x28]),
        Err(UdpipeError::Unicode(_))
    ));

    let decomposed = normalize_nfd("ěšč한글");
    assert_eq!(normalize_nfc(&decomposed), "ěšč한글");
    assert_eq!(to_titlecase("\u{01C6}EM"), "\u{01C5}em");
    assert!(CategoryMask::LUT.intersects(category_mask('\u{01C5}')));
}

#[test]
fn facade_exposes_named_values_parsing_and_canonical_formatting() {
    let opts = NamedValues::parse("normalized_spaces;note=data:5:a;b=c;ranges").unwrap();
    assert_eq!(opts.get_bool("normalized_spaces").unwrap(), Some(true));
    assert_eq!(opts.get("note"), Some("a;b=c"));

    let canonical = opts.format_canonical();
    assert_eq!(NamedValues::parse(&canonical).unwrap(), opts);
}

#[test]
fn facade_exposes_deterministic_hashing() {
    assert_eq!(fnv1a_64(b""), FNV1A_64_OFFSET_BASIS);
    assert_eq!(fnv1a_64_str("foobar"), 0x8594_4171_f739_67e8);
}

#[test]
fn facade_exposes_json_and_udpipe2_manifest() {
    let raw =
        r#"{"model":"cs-pdt","parse":1,"single_root":1,"tags":"UPOS,LEMMAS","extra_flag":true}"#;
    let manifest: Udpipe2Manifest = from_json_str(raw).unwrap();
    assert_eq!(manifest.model, "cs-pdt");
    assert!(manifest.parse);
    assert!(manifest.single_root);
    assert_eq!(manifest.tag_list(), vec!["UPOS", "LEMMAS"]);
    assert_eq!(
        manifest.extra.get("extra_flag"),
        Some(&JsonValue::Bool(true))
    );

    let serialized = to_json_string(&manifest).unwrap();
    let reparsed: Udpipe2Manifest = from_json_str(&serialized).unwrap();
    assert_eq!(reparsed, manifest);

    let mut buf = Vec::new();
    write_jsonl(&mut buf, std::slice::from_ref(&manifest)).unwrap();
    let streamed: Vec<Udpipe2Manifest> = read_jsonl(Cursor::new(buf)).unwrap();
    assert_eq!(streamed, vec![manifest]);
}
