//! Unicode classification, simple case mapping, UTF-8 validation, and normalization.
//!
//! Replaces UDPipe 1's C++ `unilib` module while isolating external Unicode
//! dependency types behind native Rust wrappers.

// DD:DQ-10 — Implement unilib-equivalent Unicode categories, case mappings, UTF-8 validation, and normalizations.
// DD:F-1 — Enforce strict UTF-8 error propagation and deterministic Unicode processing.
// DD:F-2 — Isolate unicode-general-category and unicode-normalization behind native types.

use std::ops::{BitAnd, BitOr, BitOrAssign};

use unicode_general_category::{GeneralCategory as ExtGeneralCategory, get_general_category};
use unicode_normalization::UnicodeNormalization;

use crate::error::{UdpipeError, UdpipeResult};

/// Unicode General Category for a single scalar value.
///
/// Mirrors the 30 Unicode general categories used by UDPipe 1 `unilib`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GeneralCategory {
    /// `Lu`: Uppercase letter.
    UppercaseLetter,
    /// `Ll`: Lowercase letter.
    LowercaseLetter,
    /// `Lt`: Titlecase letter.
    TitlecaseLetter,
    /// `Lm`: Modifier letter.
    ModifierLetter,
    /// `Lo`: Other letter.
    OtherLetter,
    /// `Mn`: Nonspacing mark.
    NonspacingMark,
    /// `Mc`: Spacing mark.
    SpacingMark,
    /// `Me`: Enclosing mark.
    EnclosingMark,
    /// `Nd`: Decimal number.
    DecimalNumber,
    /// `Nl`: Letter number.
    LetterNumber,
    /// `No`: Other number.
    OtherNumber,
    /// `Pc`: Connector punctuation.
    ConnectorPunctuation,
    /// `Pd`: Dash punctuation.
    DashPunctuation,
    /// `Ps`: Open punctuation.
    OpenPunctuation,
    /// `Pe`: Close punctuation.
    ClosePunctuation,
    /// `Pi`: Initial punctuation.
    InitialPunctuation,
    /// `Pf`: Final punctuation.
    FinalPunctuation,
    /// `Po`: Other punctuation.
    OtherPunctuation,
    /// `Sm`: Math symbol.
    MathSymbol,
    /// `Sc`: Currency symbol.
    CurrencySymbol,
    /// `Sk`: Modifier symbol.
    ModifierSymbol,
    /// `So`: Other symbol.
    OtherSymbol,
    /// `Zs`: Space separator.
    SpaceSeparator,
    /// `Zl`: Line separator.
    LineSeparator,
    /// `Zp`: Paragraph separator.
    ParagraphSeparator,
    /// `Cc`: Control character.
    Control,
    /// `Cf`: Format character.
    Format,
    /// `Cs`: Surrogate code point.
    Surrogate,
    /// `Co`: Private-use character.
    PrivateUse,
    /// `Cn`: Unassigned code point.
    Unassigned,
}

impl GeneralCategory {
    /// Converts this category into its single-bit [`CategoryMask`].
    #[must_use]
    pub const fn mask(self) -> CategoryMask {
        match self {
            Self::UppercaseLetter => CategoryMask::LU,
            Self::LowercaseLetter => CategoryMask::LL,
            Self::TitlecaseLetter => CategoryMask::LT,
            Self::ModifierLetter => CategoryMask::LM,
            Self::OtherLetter => CategoryMask::LO,
            Self::NonspacingMark => CategoryMask::MN,
            Self::SpacingMark => CategoryMask::MC,
            Self::EnclosingMark => CategoryMask::ME,
            Self::DecimalNumber => CategoryMask::ND,
            Self::LetterNumber => CategoryMask::NL,
            Self::OtherNumber => CategoryMask::NO,
            Self::ConnectorPunctuation => CategoryMask::PC,
            Self::DashPunctuation => CategoryMask::PD,
            Self::OpenPunctuation => CategoryMask::PS,
            Self::ClosePunctuation => CategoryMask::PE,
            Self::InitialPunctuation => CategoryMask::PI,
            Self::FinalPunctuation => CategoryMask::PF,
            Self::OtherPunctuation => CategoryMask::PO,
            Self::MathSymbol => CategoryMask::SM,
            Self::CurrencySymbol => CategoryMask::SC,
            Self::ModifierSymbol => CategoryMask::SK,
            Self::OtherSymbol => CategoryMask::SO,
            Self::SpaceSeparator => CategoryMask::ZS,
            Self::LineSeparator => CategoryMask::ZL,
            Self::ParagraphSeparator => CategoryMask::ZP,
            Self::Control => CategoryMask::CC,
            Self::Format => CategoryMask::CF,
            Self::Surrogate => CategoryMask::CS,
            Self::PrivateUse => CategoryMask::CO,
            Self::Unassigned => CategoryMask::CN,
        }
    }

    /// Returns `true` if this category belongs to the Letter (`L`) group.
    #[must_use]
    pub const fn is_letter(self) -> bool {
        self.mask().intersects(CategoryMask::L)
    }

    /// Returns `true` if this category belongs to the Mark (`M`) group.
    #[must_use]
    pub const fn is_mark(self) -> bool {
        self.mask().intersects(CategoryMask::M)
    }

    /// Returns `true` if this category belongs to the Number (`N`) group.
    #[must_use]
    pub const fn is_number(self) -> bool {
        self.mask().intersects(CategoryMask::N)
    }

    /// Returns `true` if this category belongs to the Punctuation (`P`) group.
    #[must_use]
    pub const fn is_punctuation(self) -> bool {
        self.mask().intersects(CategoryMask::P)
    }

    /// Returns `true` if this category belongs to the Symbol (`S`) group.
    #[must_use]
    pub const fn is_symbol(self) -> bool {
        self.mask().intersects(CategoryMask::S)
    }

    /// Returns `true` if this category belongs to the Separator (`Z`) group.
    #[must_use]
    pub const fn is_separator(self) -> bool {
        self.mask().intersects(CategoryMask::Z)
    }

    /// Returns `true` if this category belongs to the Other (`C`) group.
    #[must_use]
    pub const fn is_other(self) -> bool {
        self.mask().intersects(CategoryMask::C)
    }
}

/// Bitmask over Unicode General Categories matching `unilib::unicode::category_t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CategoryMask(u32);

impl CategoryMask {
    /// Empty category mask.
    pub const EMPTY: Self = Self(0);

    /// `Lu` (Uppercase Letter).
    pub const LU: Self = Self(1 << 1);
    /// `Ll` (Lowercase Letter).
    pub const LL: Self = Self(1 << 2);
    /// `Lt` (Titlecase Letter).
    pub const LT: Self = Self(1 << 3);
    /// `Lm` (Modifier Letter).
    pub const LM: Self = Self(1 << 4);
    /// `Lo` (Other Letter).
    pub const LO: Self = Self(1 << 5);
    /// Composite mask `Lu | Lt` matching `unilib::unicode::Lut`.
    pub const LUT: Self = Self(Self::LU.0 | Self::LT.0);
    /// Composite mask `Lu | Ll | Lt` matching `unilib::unicode::LC`.
    pub const LC: Self = Self(Self::LU.0 | Self::LL.0 | Self::LT.0);
    /// Composite Letter mask `L = Lu | Ll | Lt | Lm | Lo`.
    pub const L: Self = Self(Self::LU.0 | Self::LL.0 | Self::LT.0 | Self::LM.0 | Self::LO.0);

    /// `Mn` (Nonspacing Mark).
    pub const MN: Self = Self(1 << 6);
    /// `Mc` (Spacing Mark).
    pub const MC: Self = Self(1 << 7);
    /// `Me` (Enclosing Mark).
    pub const ME: Self = Self(1 << 8);
    /// Composite Mark mask `M = Mn | Mc | Me`.
    pub const M: Self = Self(Self::MN.0 | Self::MC.0 | Self::ME.0);

    /// `Nd` (Decimal Number).
    pub const ND: Self = Self(1 << 9);
    /// `Nl` (Letter Number).
    pub const NL: Self = Self(1 << 10);
    /// `No` (Other Number).
    pub const NO: Self = Self(1 << 11);
    /// Composite Number mask `N = Nd | Nl | No`.
    pub const N: Self = Self(Self::ND.0 | Self::NL.0 | Self::NO.0);

    /// `Pc` (Connector Punctuation).
    pub const PC: Self = Self(1 << 12);
    /// `Pd` (Dash Punctuation).
    pub const PD: Self = Self(1 << 13);
    /// `Ps` (Open Punctuation).
    pub const PS: Self = Self(1 << 14);
    /// `Pe` (Close Punctuation).
    pub const PE: Self = Self(1 << 15);
    /// `Pi` (Initial Punctuation).
    pub const PI: Self = Self(1 << 16);
    /// `Pf` (Final Punctuation).
    pub const PF: Self = Self(1 << 17);
    /// `Po` (Other Punctuation).
    pub const PO: Self = Self(1 << 18);
    /// Composite Punctuation mask `P = Pc | Pd | Ps | Pe | Pi | Pf | Po`.
    pub const P: Self = Self(
        Self::PC.0 | Self::PD.0 | Self::PS.0 | Self::PE.0 | Self::PI.0 | Self::PF.0 | Self::PO.0,
    );

    /// `Sm` (Math Symbol).
    pub const SM: Self = Self(1 << 19);
    /// `Sc` (Currency Symbol).
    pub const SC: Self = Self(1 << 20);
    /// `Sk` (Modifier Symbol).
    pub const SK: Self = Self(1 << 21);
    /// `So` (Other Symbol).
    pub const SO: Self = Self(1 << 22);
    /// Composite Symbol mask `S = Sm | Sc | Sk | So`.
    pub const S: Self = Self(Self::SM.0 | Self::SC.0 | Self::SK.0 | Self::SO.0);

    /// `Zs` (Space Separator).
    pub const ZS: Self = Self(1 << 23);
    /// `Zl` (Line Separator).
    pub const ZL: Self = Self(1 << 24);
    /// `Zp` (Paragraph Separator).
    pub const ZP: Self = Self(1 << 25);
    /// Composite Separator mask `Z = Zs | Zl | Zp`.
    pub const Z: Self = Self(Self::ZS.0 | Self::ZL.0 | Self::ZP.0);

    /// `Cc` (Control).
    pub const CC: Self = Self(1 << 26);
    /// `Cf` (Format).
    pub const CF: Self = Self(1 << 27);
    /// `Cs` (Surrogate).
    pub const CS: Self = Self(1 << 28);
    /// `Co` (Private Use).
    pub const CO: Self = Self(1 << 29);
    /// `Cn` (Unassigned).
    pub const CN: Self = Self(1 << 30);
    /// Composite Other mask `C = Cc | Cf | Cs | Co | Cn`.
    pub const C: Self = Self(Self::CC.0 | Self::CF.0 | Self::CS.0 | Self::CO.0 | Self::CN.0);

    /// Returns the raw underlying 32-bit mask value.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns the bitwise union of two masks.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` if `self` and `other` share at least one category bit.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Returns `true` if all bits in `other` are set in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

impl BitOr for CategoryMask {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for CategoryMask {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for CategoryMask {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

/// Strictly validates a UTF-8 byte slice without silent replacement.
pub fn validate_utf8(bytes: &[u8]) -> UdpipeResult<&str> {
    std::str::from_utf8(bytes).map_err(|err| {
        UdpipeError::Unicode(format!(
            "invalid UTF-8 sequence at byte offset {}: {err}",
            err.valid_up_to()
        ))
    })
}

/// Returns the Unicode [`GeneralCategory`] of a scalar value.
#[must_use]
pub fn general_category(ch: char) -> GeneralCategory {
    match get_general_category(ch) {
        ExtGeneralCategory::UppercaseLetter => GeneralCategory::UppercaseLetter,
        ExtGeneralCategory::LowercaseLetter => GeneralCategory::LowercaseLetter,
        ExtGeneralCategory::TitlecaseLetter => GeneralCategory::TitlecaseLetter,
        ExtGeneralCategory::ModifierLetter => GeneralCategory::ModifierLetter,
        ExtGeneralCategory::OtherLetter => GeneralCategory::OtherLetter,
        ExtGeneralCategory::NonspacingMark => GeneralCategory::NonspacingMark,
        ExtGeneralCategory::SpacingMark => GeneralCategory::SpacingMark,
        ExtGeneralCategory::EnclosingMark => GeneralCategory::EnclosingMark,
        ExtGeneralCategory::DecimalNumber => GeneralCategory::DecimalNumber,
        ExtGeneralCategory::LetterNumber => GeneralCategory::LetterNumber,
        ExtGeneralCategory::OtherNumber => GeneralCategory::OtherNumber,
        ExtGeneralCategory::ConnectorPunctuation => GeneralCategory::ConnectorPunctuation,
        ExtGeneralCategory::DashPunctuation => GeneralCategory::DashPunctuation,
        ExtGeneralCategory::OpenPunctuation => GeneralCategory::OpenPunctuation,
        ExtGeneralCategory::ClosePunctuation => GeneralCategory::ClosePunctuation,
        ExtGeneralCategory::InitialPunctuation => GeneralCategory::InitialPunctuation,
        ExtGeneralCategory::FinalPunctuation => GeneralCategory::FinalPunctuation,
        ExtGeneralCategory::OtherPunctuation => GeneralCategory::OtherPunctuation,
        ExtGeneralCategory::MathSymbol => GeneralCategory::MathSymbol,
        ExtGeneralCategory::CurrencySymbol => GeneralCategory::CurrencySymbol,
        ExtGeneralCategory::ModifierSymbol => GeneralCategory::ModifierSymbol,
        ExtGeneralCategory::OtherSymbol => GeneralCategory::OtherSymbol,
        ExtGeneralCategory::SpaceSeparator => GeneralCategory::SpaceSeparator,
        ExtGeneralCategory::LineSeparator => GeneralCategory::LineSeparator,
        ExtGeneralCategory::ParagraphSeparator => GeneralCategory::ParagraphSeparator,
        ExtGeneralCategory::Control => GeneralCategory::Control,
        ExtGeneralCategory::Format => GeneralCategory::Format,
        ExtGeneralCategory::Surrogate => GeneralCategory::Surrogate,
        ExtGeneralCategory::PrivateUse => GeneralCategory::PrivateUse,
        ExtGeneralCategory::Unassigned => GeneralCategory::Unassigned,
        // External crate marks GeneralCategory #[non_exhaustive], although
        // Unicode Stability Policy fixes the 30 General_Category values above.
        // Fall back to Unassigned (Cn), matching unilib::unicode::DEFAULT_CAT.
        _ => GeneralCategory::Unassigned,
    }
}

/// Returns the [`CategoryMask`] for a single scalar value.
#[must_use]
pub fn category_mask(ch: char) -> CategoryMask {
    general_category(ch).mask()
}

/// Returns `true` if `ch` is in the Unicode Letter (`L`) category group.
#[must_use]
pub fn is_letter(ch: char) -> bool {
    general_category(ch).is_letter()
}

/// Returns `true` if `ch` is in the Unicode Mark (`M`) category group.
#[must_use]
pub fn is_mark(ch: char) -> bool {
    general_category(ch).is_mark()
}

/// Returns `true` if `ch` is in the Unicode Number (`N`) category group.
#[must_use]
pub fn is_number(ch: char) -> bool {
    general_category(ch).is_number()
}

/// Returns `true` if `ch` is in the Unicode Punctuation (`P`) category group.
#[must_use]
pub fn is_punctuation(ch: char) -> bool {
    general_category(ch).is_punctuation()
}

/// Returns `true` if `ch` is in the Unicode Symbol (`S`) category group.
#[must_use]
pub fn is_symbol(ch: char) -> bool {
    general_category(ch).is_symbol()
}

/// Returns `true` if `ch` is in the Unicode Separator (`Z`) category group.
#[must_use]
pub fn is_separator(ch: char) -> bool {
    general_category(ch).is_separator()
}

/// Returns `true` if `ch` is in the Unicode Other (`C`) category group.
#[must_use]
pub fn is_other(ch: char) -> bool {
    general_category(ch).is_other()
}

/// Static table of Greek Extended letters whose Simple Uppercase Mapping is
/// a single titlecase-with-prosgegrammeni scalar whereas full Unicode case
/// mapping expands to two scalars.
const SIMPLE_UPPERCASE_EXCEPTIONS: &[(char, char)] = &[
    ('\u{1F80}', '\u{1F88}'),
    ('\u{1F81}', '\u{1F89}'),
    ('\u{1F82}', '\u{1F8A}'),
    ('\u{1F83}', '\u{1F8B}'),
    ('\u{1F84}', '\u{1F8C}'),
    ('\u{1F85}', '\u{1F8D}'),
    ('\u{1F86}', '\u{1F8E}'),
    ('\u{1F87}', '\u{1F8F}'),
    ('\u{1F90}', '\u{1F98}'),
    ('\u{1F91}', '\u{1F99}'),
    ('\u{1F92}', '\u{1F9A}'),
    ('\u{1F93}', '\u{1F9B}'),
    ('\u{1F94}', '\u{1F9C}'),
    ('\u{1F95}', '\u{1F9D}'),
    ('\u{1F96}', '\u{1F9E}'),
    ('\u{1F97}', '\u{1F9F}'),
    ('\u{1FA0}', '\u{1FA8}'),
    ('\u{1FA1}', '\u{1FA9}'),
    ('\u{1FA2}', '\u{1FAA}'),
    ('\u{1FA3}', '\u{1FAB}'),
    ('\u{1FA4}', '\u{1FAC}'),
    ('\u{1FA5}', '\u{1FAD}'),
    ('\u{1FA6}', '\u{1FAE}'),
    ('\u{1FA7}', '\u{1FAF}'),
    ('\u{1FB3}', '\u{1FBC}'),
    ('\u{1FC3}', '\u{1FCC}'),
    ('\u{1FF3}', '\u{1FFC}'),
];

/// Static table of code points whose `Simple_Titlecase_Mapping` differs from
/// `Simple_Uppercase_Mapping` in Unicode (`unilib::unicode::titlecase` parity).
///
/// Covers the 12 Latin digraph case triples (`Ǆ/ǅ/ǆ`, `Ǉ/ǈ/ǉ`, `Ǌ/ǋ/ǌ`, `Ǳ/ǲ/ǳ`)
/// plus Georgian Mkhedruli letters (`U+10D0..=U+10FA`, `U+10FD..=U+10FF`) which
/// map to Mtavruli in uppercase but remain unchanged in titlecase.
const SIMPLE_TITLECASE_EXCEPTIONS: &[(char, char)] = &[
    ('\u{01C4}', '\u{01C5}'),
    ('\u{01C5}', '\u{01C5}'),
    ('\u{01C6}', '\u{01C5}'),
    ('\u{01C7}', '\u{01C8}'),
    ('\u{01C8}', '\u{01C8}'),
    ('\u{01C9}', '\u{01C8}'),
    ('\u{01CA}', '\u{01CB}'),
    ('\u{01CB}', '\u{01CB}'),
    ('\u{01CC}', '\u{01CB}'),
    ('\u{01F1}', '\u{01F2}'),
    ('\u{01F2}', '\u{01F2}'),
    ('\u{01F3}', '\u{01F2}'),
];

/// Applies Unicode Simple Lowercase Mapping (1:1 scalar mapping) matching `unilib::unicode::lowercase`.
#[must_use]
pub fn to_lowercase_char(ch: char) -> char {
    // U+0130 (Latin Capital Letter I with Dot Above) maps to two scalars in full
    // case mapping, whereas Simple_Lowercase_Mapping maps it to ASCII 'i'.
    if ch == '\u{0130}' {
        return 'i';
    }
    let mut iter = ch.to_lowercase();
    match (iter.next(), iter.next()) {
        (Some(mapped), None) => mapped,
        _ => ch,
    }
}

/// Applies Unicode Simple Uppercase Mapping (1:1 scalar mapping) matching `unilib::unicode::uppercase`.
#[must_use]
pub fn to_uppercase_char(ch: char) -> char {
    if let Ok(idx) = SIMPLE_UPPERCASE_EXCEPTIONS.binary_search_by_key(&ch, |&(k, _)| k) {
        return SIMPLE_UPPERCASE_EXCEPTIONS[idx].1;
    }
    let mut iter = ch.to_uppercase();
    match (iter.next(), iter.next()) {
        (Some(mapped), None) => mapped,
        _ => ch,
    }
}

// DD:DQ-13 — Enforce LUT/LC masks, unilib 1:1 simple case parity tables, and strict UTF-8 errors.
/// Applies Unicode Simple Titlecase Mapping (1:1 scalar mapping) matching `unilib::unicode::titlecase`.
#[must_use]
pub fn to_titlecase_char(ch: char) -> char {
    if let Ok(idx) = SIMPLE_TITLECASE_EXCEPTIONS.binary_search_by_key(&ch, |&(k, _)| k) {
        return SIMPLE_TITLECASE_EXCEPTIONS[idx].1;
    }
    // Georgian Mkhedruli has uppercase Mtavruli equivalents but no titlecase mapping.
    if matches!(ch, '\u{10D0}'..='\u{10FA}' | '\u{10FD}'..='\u{10FF}') {
        return ch;
    }
    to_uppercase_char(ch)
}

/// Maps every scalar in `s` with [`to_lowercase_char`].
#[must_use]
pub fn to_lowercase(s: &str) -> String {
    s.chars().map(to_lowercase_char).collect()
}

/// Maps every scalar in `s` with [`to_uppercase_char`].
#[must_use]
pub fn to_uppercase(s: &str) -> String {
    s.chars().map(to_uppercase_char).collect()
}

/// Converts `s` to titlecase by mapping the first scalar with [`to_titlecase_char`]
/// and all remaining scalars with [`to_lowercase_char`].
#[must_use]
pub fn to_titlecase(s: &str) -> String {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(s.len());
    out.push(to_titlecase_char(first));
    for ch in chars {
        out.push(to_lowercase_char(ch));
    }
    out
}

/// Applies Unicode Normalization Form C (canonical decomposition followed by canonical composition).
#[must_use]
pub fn normalize_nfc(s: &str) -> String {
    s.nfc().collect()
}

/// Applies Unicode Normalization Form D (canonical decomposition).
#[must_use]
pub fn normalize_nfd(s: &str) -> String {
    s.nfd().collect()
}

/// Applies Unicode Normalization Form KC (compatibility decomposition followed by canonical composition).
#[must_use]
pub fn normalize_nfkc(s: &str) -> String {
    s.nfkc().collect()
}

/// Applies Unicode Normalization Form KD (compatibility decomposition).
#[must_use]
pub fn normalize_nfkd(s: &str) -> String {
    s.nfkd().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_utf8_strictly() {
        let valid = "Příliš žluťoučký kůň 한글";
        assert_eq!(validate_utf8(valid.as_bytes()).unwrap(), valid);

        let invalid = &[0x61, 0xFF, 0x62];
        let err = validate_utf8(invalid).unwrap_err();
        assert!(matches!(err, UdpipeError::Unicode(_)));
    }

    #[test]
    fn classifies_general_categories_and_composite_masks() {
        assert_eq!(general_category('A'), GeneralCategory::UppercaseLetter);
        assert_eq!(general_category('ě'), GeneralCategory::LowercaseLetter);
        assert_eq!(general_category('ǅ'), GeneralCategory::TitlecaseLetter);
        assert_eq!(general_category('한'), GeneralCategory::OtherLetter);
        assert_eq!(
            general_category('\u{0301}'),
            GeneralCategory::NonspacingMark
        );
        assert_eq!(general_category('5'), GeneralCategory::DecimalNumber);
        assert_eq!(general_category('.'), GeneralCategory::OtherPunctuation);
        assert_eq!(general_category('+'), GeneralCategory::MathSymbol);
        assert_eq!(general_category(' '), GeneralCategory::SpaceSeparator);
        assert_eq!(general_category('\n'), GeneralCategory::Control);

        assert!(is_letter('č'));
        assert!(is_mark('\u{030C}'));
        assert!(is_number('9'));
        assert!(is_punctuation('—'));
        assert!(is_symbol('€'));
        assert!(is_separator('\u{00A0}'));
        assert!(is_other('\t'));

        // Verify unilib composite masks LUT and LC
        assert!(CategoryMask::LUT.intersects(category_mask('A')));
        assert!(CategoryMask::LUT.intersects(category_mask('ǅ')));
        assert!(!CategoryMask::LUT.intersects(category_mask('a')));

        assert!(CategoryMask::LC.intersects(category_mask('A')));
        assert!(CategoryMask::LC.intersects(category_mask('a')));
        assert!(CategoryMask::LC.intersects(category_mask('ǅ')));
        assert!(!CategoryMask::LC.intersects(category_mask('한')));

        let combined = CategoryMask::LU | CategoryMask::ND;
        assert!(combined.contains(CategoryMask::LU));
        assert!(combined.contains(CategoryMask::ND));
        assert!(!combined.contains(CategoryMask::LL));
    }

    #[test]
    fn simple_case_mappings_match_unilib_parity() {
        // ASCII and Czech diacritics
        assert_eq!(to_lowercase("ĚŠČŘŽÝÁÍÉ"), "ěščřžýáíé");
        assert_eq!(to_uppercase("ěščřžýáíé"), "ĚŠČŘŽÝÁÍÉ");
        assert_eq!(to_titlecase("čESKÝ"), "Český");
        assert_eq!(to_titlecase(""), "");

        // Digraph titlecase exceptions
        assert_eq!(to_titlecase_char('\u{01C4}'), '\u{01C5}');
        assert_eq!(to_titlecase_char('\u{01C5}'), '\u{01C5}');
        assert_eq!(to_titlecase_char('\u{01C6}'), '\u{01C5}');
        assert_eq!(to_uppercase_char('\u{01C6}'), '\u{01C4}');
        assert_eq!(to_lowercase_char('\u{01C5}'), '\u{01C6}');
        assert_eq!(to_titlecase("\u{01C6}EM"), "\u{01C5}em");

        // Georgian Mkhedruli remains unchanged under titlecase, maps to Mtavruli in uppercase
        assert_eq!(to_uppercase_char('\u{10D0}'), '\u{1C90}');
        assert_eq!(to_titlecase_char('\u{10D0}'), '\u{10D0}');

        // Turkish dotted I simple lowercase mapping
        assert_eq!(to_lowercase_char('\u{0130}'), 'i');
        // German sharp s has no 1:1 simple uppercase mapping in unilib
        assert_eq!(to_uppercase_char('\u{00DF}'), '\u{00DF}');
        // Greek ypogegrammeni simple uppercase/titlecase mapping
        assert_eq!(to_uppercase_char('\u{1F80}'), '\u{1F88}');
        assert_eq!(to_titlecase_char('\u{1F80}'), '\u{1F88}');
        assert_eq!(to_uppercase_char('\u{1FB3}'), '\u{1FBC}');
    }

    #[test]
    fn normalizes_czech_combining_marks_and_hangul_jamo() {
        // Czech e + caron (NFD) <-> ě (NFC)
        let czech_nfc = "ěščřž";
        let czech_nfd = normalize_nfd(czech_nfc);
        assert_ne!(czech_nfd, czech_nfc);
        assert_eq!(normalize_nfc(&czech_nfd), czech_nfc);

        // Hangul syllable '한' (U+D55C) <-> Jamo (U+1112, U+1161, U+11AB)
        let hangul_nfc = "한글";
        let hangul_nfd = normalize_nfd(hangul_nfc);
        assert_eq!(hangul_nfd.chars().count(), 6);
        assert_eq!(normalize_nfc(&hangul_nfd), hangul_nfc);

        // Compatibility normalization (NFKC / NFKD)
        assert_eq!(normalize_nfkc("ﬁle²"), "file2");
        assert_eq!(normalize_nfkd("ﬁ"), "fi");
    }
}
