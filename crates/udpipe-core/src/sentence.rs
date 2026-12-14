//! Lossless sentence data model and MISC helpers.
//!
//! Models UDPipe sentences (`Sentence`, `Word`, `MultiwordToken`, `EmptyNode`)
//! with 1-based word indexing backed by a virtual root at `words[0]`, typed
//! `Option<usize>` dependency heads, and lossless CoNLL-U MISC manipulation via
//! [`TokenMisc`].

// DD:DQ-6 — Align core sentence surface with ufal.udpipe using idiomatic Rust types.
// DD:DQ-14 — Mark public domain structs #[non_exhaustive] for forward compatibility.
// DD:DQ-20 — Implement lossless Sentence, Word, MultiwordToken, EmptyNode, and TokenMisc.
// DD:F-1 — Validate head bounds explicitly and avoid silent fallbacks or panics.

use udpipe_resf_infra::{UdpipeError, UdpipeResult};

/// Default surface form, lemma, tags, and features for the virtual root node.
pub const ROOT_FORM: &str = "<root>";

/// Shared CoNLL-U MISC manipulation helpers for [`Word`] and [`MultiwordToken`].
pub trait TokenMisc {
    /// Returns the surface form of the token.
    fn form(&self) -> &str;

    /// Returns the raw CoNLL-U `MISC` column string (empty when unset / `_`).
    fn misc(&self) -> &str;

    /// Returns a mutable reference to the raw CoNLL-U `MISC` column string.
    fn misc_mut(&mut self) -> &mut String;

    /// Returns `true` unless `SpaceAfter=No` is present in `MISC`.
    fn space_after(&self) -> bool {
        !matches!(get_misc_field(self.misc(), "SpaceAfter"), Some("No"))
    }

    /// Sets or removes `SpaceAfter=No` in `MISC`.
    fn set_space_after(&mut self, space_after: bool) {
        if space_after {
            remove_misc_field(self.misc_mut(), "SpaceAfter");
        } else {
            set_misc_field_raw(self.misc_mut(), "SpaceAfter", "No");
        }
    }

    /// Returns the unescaped `SpacesBefore` string, or an empty string if absent.
    fn spaces_before(&self) -> String {
        match get_misc_field(self.misc(), "SpacesBefore") {
            Some(escaped) => unescape_spaces(escaped),
            None => String::new(),
        }
    }

    /// Sets or clears the escaped `SpacesBefore` field in `MISC`.
    fn set_spaces_before(&mut self, spaces: &str) {
        if spaces.is_empty() {
            remove_misc_field(self.misc_mut(), "SpacesBefore");
        } else {
            let escaped = escape_spaces(spaces);
            set_misc_field_raw(self.misc_mut(), "SpacesBefore", &escaped);
        }
    }

    /// Returns the unescaped `SpacesAfter` string.
    ///
    /// When `SpacesAfter` is absent, falls back to `" "` when
    /// [`Self::space_after`] is `true` and `""` otherwise, matching UDPipe 1
    /// `token::get_spaces_after`.
    fn spaces_after(&self) -> String {
        match get_misc_field(self.misc(), "SpacesAfter") {
            Some(escaped) => unescape_spaces(escaped),
            None => {
                if self.space_after() {
                    " ".to_string()
                } else {
                    String::new()
                }
            }
        }
    }

    /// Sets the `SpacesAfter` and `SpaceAfter` fields following UDPipe 1 rules:
    /// - `""` sets `SpaceAfter=No` and removes `SpacesAfter`.
    /// - `" "` removes both `SpaceAfter` and `SpacesAfter`.
    /// - any other string removes `SpaceAfter` and stores escaped `SpacesAfter`.
    fn set_spaces_after(&mut self, spaces: &str) {
        if spaces.is_empty() {
            self.set_space_after(false);
            remove_misc_field(self.misc_mut(), "SpacesAfter");
        } else if spaces == " " {
            self.set_space_after(true);
            remove_misc_field(self.misc_mut(), "SpacesAfter");
        } else {
            self.set_space_after(true);
            let escaped = escape_spaces(spaces);
            set_misc_field_raw(self.misc_mut(), "SpacesAfter", &escaped);
        }
    }

    /// Returns the unescaped `SpacesInToken` string, or an empty string if absent.
    fn spaces_in_token(&self) -> String {
        match get_misc_field(self.misc(), "SpacesInToken") {
            Some(escaped) => unescape_spaces(escaped),
            None => String::new(),
        }
    }

    /// Sets or clears the escaped `SpacesInToken` field in `MISC`.
    fn set_spaces_in_token(&mut self, spaces: &str) {
        if spaces.is_empty() {
            remove_misc_field(self.misc_mut(), "SpacesInToken");
        } else {
            let escaped = escape_spaces(spaces);
            set_misc_field_raw(self.misc_mut(), "SpacesInToken", &escaped);
        }
    }

    /// Parses the `TokenRange=<start>:<end>` character offset pair, if present and valid.
    fn token_range(&self) -> Option<(usize, usize)> {
        let value = get_misc_field(self.misc(), "TokenRange")?;
        let (start_str, end_str) = value.split_once(':')?;
        if start_str.is_empty()
            || end_str.is_empty()
            || !start_str.bytes().all(|b| b.is_ascii_digit())
            || !end_str.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        let start = start_str.parse::<usize>().ok()?;
        let end = end_str.parse::<usize>().ok()?;
        Some((start, end))
    }

    /// Sets or removes the `TokenRange=<start>:<end>` field in `MISC`.
    fn set_token_range(&mut self, range: Option<(usize, usize)>) {
        match range {
            Some((start, end)) => {
                let encoded = format!("{start}:{end}");
                set_misc_field_raw(self.misc_mut(), "TokenRange", &encoded);
            }
            None => remove_misc_field(self.misc_mut(), "TokenRange"),
        }
    }
}

/// Represents a syntactic word (or the virtual root at `id == 0`) inside a [`Sentence`].
///
/// Corresponds to `ufal.udpipe.Word`. Real words use 1-based `id` values matching
/// their index in [`Sentence::words`]; `words[0]` is reserved for the virtual root
/// created by [`Word::root`].
///
/// # Examples
///
/// ```rust
/// use udpipe_resf_core::Word;
///
/// let mut word = Word::new(1, "Prague");
/// word.lemma = "Prague".to_string();
/// word.upostag = "PROPN".to_string();
/// assert_eq!(word.head_id_i32(), -1);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Word {
    /// 1-based word identifier, or `0` for the virtual root node.
    pub id: usize,
    /// Word surface form (`FORM`).
    pub form: String,
    /// Word lemma (`LEMMA`).
    pub lemma: String,
    /// Universal part-of-speech tag (`UPOS`).
    pub upostag: String,
    /// Language-specific part-of-speech tag (`XPOS`).
    pub xpostag: String,
    /// Morphological features (`FEATS`).
    pub feats: String,
    /// Head word ID (`None` if unset, `Some(0)` for root, `Some(k)` for word `k`).
    pub head: Option<usize>,
    /// Universal dependency relation to the head (`DEPREL`).
    pub deprel: String,
    /// Enhanced dependency graph (`DEPS`).
    pub deps: String,
    /// Miscellaneous token annotations (`MISC`).
    pub misc: String,
    /// Sorted IDs of dependent child words.
    pub children: Vec<usize>,
}

impl Word {
    /// Creates a new word with the given `id` and surface `form`.
    #[must_use]
    pub fn new(id: usize, form: impl Into<String>) -> Self {
        Self {
            id,
            form: form.into(),
            lemma: String::new(),
            upostag: String::new(),
            xpostag: String::new(),
            feats: String::new(),
            head: None,
            deprel: String::new(),
            deps: String::new(),
            misc: String::new(),
            children: Vec::new(),
        }
    }

    // DD:DQ-24 — Initialize all five root fields to <root> alongside MultiwordToken::feats and Sentence helpers.
    /// Creates the virtual root node (`id = 0`) initialized with [`ROOT_FORM`]
    /// across `form`, `lemma`, `upostag`, `xpostag`, and `feats`.
    #[must_use]
    pub fn root() -> Self {
        Self {
            id: 0,
            form: ROOT_FORM.to_string(),
            lemma: ROOT_FORM.to_string(),
            upostag: ROOT_FORM.to_string(),
            xpostag: ROOT_FORM.to_string(),
            feats: ROOT_FORM.to_string(),
            head: None,
            deprel: String::new(),
            deps: String::new(),
            misc: String::new(),
            children: Vec::new(),
        }
    }

    /// Returns the head ID in legacy UDPipe `i32` encoding (`-1` when unset).
    #[must_use]
    pub fn head_id_i32(&self) -> i32 {
        match self.head {
            None => -1,
            Some(head) => i32::try_from(head).unwrap_or(i32::MAX),
        }
    }
}

impl TokenMisc for Word {
    fn form(&self) -> &str {
        &self.form
    }

    fn misc(&self) -> &str {
        &self.misc
    }

    fn misc_mut(&mut self) -> &mut String {
        &mut self.misc
    }
}

/// Represents a CoNLL-U multiword token spanning the inclusive range `id_first..=id_last`.
///
/// Corresponds to `ufal.udpipe.MultiwordToken` (including CoNLL-U v2 `feats` support
/// for annotations such as `Typo=Yes`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiwordToken {
    /// First syntactic word ID covered by this multiword token.
    pub id_first: usize,
    /// Last syntactic word ID covered by this multiword token.
    pub id_last: usize,
    /// Surface form of the multiword token (`FORM`).
    pub form: String,
    /// Morphological features (`FEATS`, permitted to hold `Typo=Yes` in CoNLL-U v2).
    pub feats: String,
    /// Miscellaneous token annotations (`MISC`).
    pub misc: String,
}

impl MultiwordToken {
    /// Creates a new multiword token spanning `id_first..=id_last`.
    #[must_use]
    pub fn new(
        id_first: usize,
        id_last: usize,
        form: impl Into<String>,
        misc: impl Into<String>,
    ) -> Self {
        Self {
            id_first,
            id_last,
            form: form.into(),
            feats: String::new(),
            misc: misc.into(),
        }
    }
}

impl TokenMisc for MultiwordToken {
    fn form(&self) -> &str {
        &self.form
    }

    fn misc(&self) -> &str {
        &self.misc
    }

    fn misc_mut(&mut self) -> &mut String {
        &mut self.misc
    }
}

/// Represents a CoNLL-U v2 empty node (`<id>.<index>`) used for ellipsis in enhanced dependencies.
///
/// Corresponds to `ufal.udpipe.EmptyNode`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmptyNode {
    /// Preceding word ID (`0` if appearing before word `1`).
    pub id: usize,
    /// 1-based sub-index for the given `id`.
    pub index: usize,
    /// Surface form (`FORM`).
    pub form: String,
    /// Lemma (`LEMMA`).
    pub lemma: String,
    /// Universal part-of-speech tag (`UPOS`).
    pub upostag: String,
    /// Language-specific part-of-speech tag (`XPOS`).
    pub xpostag: String,
    /// Morphological features (`FEATS`).
    pub feats: String,
    /// Enhanced dependency graph (`DEPS`).
    pub deps: String,
    /// Miscellaneous annotations (`MISC`).
    pub misc: String,
}

impl EmptyNode {
    /// Creates a new empty node at `<id>.<index>`.
    #[must_use]
    pub fn new(id: usize, index: usize) -> Self {
        Self {
            id,
            index,
            form: String::new(),
            lemma: String::new(),
            upostag: String::new(),
            xpostag: String::new(),
            feats: String::new(),
            deps: String::new(),
            misc: String::new(),
        }
    }
}

// DD:DQ-90 — Document Sentence invariants (virtual root at words[0], 1-based IDs) and runnable example.
/// Stores a lossless CoNLL-U sentence with a virtual root node at `words[0]`.
///
/// Corresponds to `ufal.udpipe.Sentence`. Syntactic words occupy `words[1..]` with
/// 1-based `id` values (`words[k].id == k`), while [`Sentence::real_words`] returns
/// the slice of syntactic words without the virtual root. Multiword tokens, empty
/// nodes, and raw comment lines are preserved verbatim across CoNLL-U round-trips.
///
/// # Examples
///
/// ```rust
/// use udpipe_resf_core::Sentence;
///
/// # fn main() -> udpipe_resf_infra::UdpipeResult<()> {
/// let mut sentence = Sentence::new();
/// sentence.add_word("Hello");
/// sentence.add_word("world");
/// sentence.set_head(1, Some(0), "root")?;
/// sentence.set_head(2, Some(1), "vocative")?;
/// assert_eq!(sentence.real_words().len(), 2);
/// assert_eq!(sentence.words[1].head, Some(0));
/// # Ok(())
/// # }
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sentence {
    /// Virtual root at index `0` followed by 1-based syntactic words.
    pub words: Vec<Word>,
    /// Multiword token ranges sorted by `id_first`.
    pub multiword_tokens: Vec<MultiwordToken>,
    /// CoNLL-U v2 empty nodes sorted by `(id, index)`.
    pub empty_nodes: Vec<EmptyNode>,
    /// Raw CoNLL-U comment lines (including leading `#`).
    pub comments: Vec<String>,
}

impl Sentence {
    /// Virtual root sentinel string (`"<root>"`).
    pub const ROOT_FORM: &'static str = ROOT_FORM;

    /// Creates an empty sentence containing only the virtual root node at `words[0]`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            words: vec![Word::root()],
            multiword_tokens: Vec::new(),
            empty_nodes: Vec::new(),
            comments: Vec::new(),
        }
    }

    /// Returns `true` when the sentence has no syntactic words and no empty nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.words.len() <= 1 && self.empty_nodes.is_empty()
    }

    /// Resets the sentence to contain only a fresh virtual root node.
    pub fn clear(&mut self) {
        self.words.clear();
        self.multiword_tokens.clear();
        self.empty_nodes.clear();
        self.comments.clear();
        self.words.push(Word::root());
    }

    /// Appends a new syntactic word with the next 1-based ID and returns a mutable reference.
    pub fn add_word(&mut self, form: impl Into<String>) -> &mut Word {
        if self.words.is_empty() {
            self.words.push(Word::root());
        }
        let id = self.words.len();
        self.words.push(Word::new(id, form));
        &mut self.words[id]
    }

    /// Sets the dependency head and relation for word `id`, maintaining sorted `children` lists.
    ///
    /// Returns [`UdpipeError::InvalidOption`] if `id` is `0` or out of bounds, or if
    /// `head` refers to a word index outside `0..self.words.len()`.
    pub fn set_head(
        &mut self,
        id: usize,
        head: Option<usize>,
        deprel: impl Into<String>,
    ) -> UdpipeResult<()> {
        if id == 0 || id >= self.words.len() {
            return Err(UdpipeError::InvalidOption(format!(
                "word id {id} is out of valid range 1..{}",
                self.words.len()
            )));
        }
        if let Some(h) = head
            && h >= self.words.len()
        {
            return Err(UdpipeError::InvalidOption(format!(
                "head id {h} for word {id} is out of valid range 0..{}",
                self.words.len()
            )));
        }

        if let Some(old_head) = self.words[id].head
            && old_head < self.words.len()
        {
            let children = &mut self.words[old_head].children;
            if let Some(pos) = children.iter().position(|&child| child == id) {
                children.remove(pos);
            }
        }

        self.words[id].head = head;
        self.words[id].deprel = deprel.into();

        if let Some(new_head) = head {
            let children = &mut self.words[new_head].children;
            if let Err(insert_pos) = children.binary_search(&id) {
                children.insert(insert_pos, id);
            }
        }

        Ok(())
    }

    /// Removes all dependency arcs (`head`, `deprel`, and `children`) from every word.
    pub fn unlink_all_words(&mut self) {
        for word in &mut self.words {
            word.head = None;
            word.deprel.clear();
            word.children.clear();
        }
    }

    /// Returns a slice of all non-root syntactic words (`words[1..]`).
    #[must_use]
    pub fn real_words(&self) -> &[Word] {
        if self.words.len() > 1 {
            &self.words[1..]
        } else {
            &[]
        }
    }

    /// Returns a mutable slice of all non-root syntactic words (`words[1..]`).
    #[must_use]
    pub fn real_words_mut(&mut self) -> &mut [Word] {
        if self.words.len() > 1 {
            &mut self.words[1..]
        } else {
            &mut []
        }
    }

    /// Returns `true` if a `# newdoc` or `# newdoc id = ...` comment is present.
    #[must_use]
    pub fn has_new_doc(&self) -> bool {
        self.new_doc().is_some()
    }

    /// Returns the document ID if a `# newdoc` comment is present (`Some("")` when ID is omitted).
    #[must_use]
    pub fn new_doc(&self) -> Option<&str> {
        self.get_comment("newdoc id")
            .or_else(|| self.get_comment("newdoc"))
    }

    /// Sets or removes `# newdoc` / `# newdoc id = <id>` comments.
    pub fn set_new_doc(&mut self, new_doc: bool, id: Option<&str>) {
        self.remove_comment("newdoc");
        self.remove_comment("newdoc id");

        if new_doc {
            match id {
                Some(doc_id) if !doc_id.is_empty() => self.set_comment("newdoc id", Some(doc_id)),
                _ => self.set_comment("newdoc", None),
            }
        }
    }

    /// Returns `true` if a `# newpar` or `# newpar id = ...` comment is present.
    #[must_use]
    pub fn has_new_par(&self) -> bool {
        self.new_par().is_some()
    }

    /// Returns the paragraph ID if a `# newpar` comment is present (`Some("")` when ID is omitted).
    #[must_use]
    pub fn new_par(&self) -> Option<&str> {
        self.get_comment("newpar id")
            .or_else(|| self.get_comment("newpar"))
    }

    /// Sets or removes `# newpar` / `# newpar id = <id>` comments.
    pub fn set_new_par(&mut self, new_par: bool, id: Option<&str>) {
        self.remove_comment("newpar");
        self.remove_comment("newpar id");

        if new_par {
            match id {
                Some(par_id) if !par_id.is_empty() => self.set_comment("newpar id", Some(par_id)),
                _ => self.set_comment("newpar", None),
            }
        }
    }

    /// Returns the value of `# sent_id = ...`, if present.
    #[must_use]
    pub fn sent_id(&self) -> Option<&str> {
        self.get_comment("sent_id")
    }

    /// Sets or removes the `# sent_id = ...` comment.
    pub fn set_sent_id(&mut self, id: Option<&str>) {
        self.remove_comment("sent_id");
        if let Some(sent_id) = id
            && !sent_id.is_empty()
        {
            self.set_comment("sent_id", Some(sent_id));
        }
    }

    /// Returns the value of `# text = ...`, if present.
    #[must_use]
    pub fn text(&self) -> Option<&str> {
        self.get_comment("text")
    }

    /// Sets or removes the `# text = ...` comment.
    pub fn set_text(&mut self, text: Option<&str>) {
        self.remove_comment("text");
        if let Some(text_value) = text
            && !text_value.is_empty()
        {
            self.set_comment("text", Some(text_value));
        }
    }

    fn get_comment(&self, name: &str) -> Option<&str> {
        for comment in &self.comments {
            if let Some(value) = parse_comment_value(comment, name) {
                return Some(value);
            }
        }
        None
    }

    fn remove_comment(&mut self, name: &str) {
        self.comments
            .retain(|comment| parse_comment_value(comment, name).is_none());
    }

    fn set_comment(&mut self, name: &str, value: Option<&str>) {
        self.remove_comment(name);
        let mut line = String::with_capacity(2 + name.len() + value.map_or(0, |v| 3 + v.len()));
        line.push_str("# ");
        line.push_str(name);
        if let Some(val) = value
            && !val.is_empty()
        {
            line.push_str(" = ");
            for ch in val.chars() {
                if ch == '\r' || ch == '\n' {
                    line.push(' ');
                } else {
                    line.push(ch);
                }
            }
        }
        self.comments.push(line);
    }
}

impl Default for Sentence {
    fn default() -> Self {
        Self::new()
    }
}

fn parse_comment_value<'a>(comment: &'a str, name: &str) -> Option<&'a str> {
    let after_hash = comment.strip_prefix('#')?;
    let trimmed = after_hash.trim_start_matches([' ', '\t']);
    let after_name = trimmed.strip_prefix(name)?;
    let after_ws = after_name.trim_start_matches([' ', '\t']);
    if after_ws.is_empty() {
        Some("")
    } else if let Some(after_eq) = after_ws.strip_prefix('=') {
        Some(after_eq.trim_start_matches([' ', '\t']))
    } else {
        None
    }
}

fn get_misc_field<'a>(misc: &'a str, name: &str) -> Option<&'a str> {
    if misc.is_empty() {
        return None;
    }
    for field in misc.split('|') {
        if let Some(rest) = field.strip_prefix(name)
            && let Some(value) = rest.strip_prefix('=')
        {
            return Some(value);
        }
    }
    None
}

fn remove_misc_field(misc: &mut String, name: &str) {
    if misc.is_empty() {
        return;
    }
    let mut rebuilt = String::with_capacity(misc.len());
    let mut first = true;
    for field in misc.split('|') {
        let is_match = field
            .strip_prefix(name)
            .is_some_and(|rest| rest.starts_with('='));
        if is_match {
            continue;
        }
        if !first {
            rebuilt.push('|');
        }
        rebuilt.push_str(field);
        first = false;
    }
    *misc = rebuilt;
}

fn set_misc_field_raw(misc: &mut String, name: &str, value: &str) {
    remove_misc_field(misc, name);
    if !misc.is_empty() {
        misc.push('|');
    }
    misc.push_str(name);
    misc.push('=');
    misc.push_str(value);
}

fn escape_spaces(spaces: &str) -> String {
    let mut out = String::with_capacity(spaces.len());
    for ch in spaces.chars() {
        match ch {
            ' ' => out.push_str("\\s"),
            '|' => out.push_str("\\p"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            '\n' => out.push_str("\\n"),
            '\\' => out.push_str("\\\\"),
            other => out.push(other),
        }
    }
    out
}

fn unescape_spaces(escaped: &str) -> String {
    let mut out = String::with_capacity(escaped.len());
    let mut chars = escaped.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('s') => out.push(' '),
            Some('p') => out.push('|'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('n') => out.push('\n'),
            Some('\\') => out.push('\\'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentence_maintains_virtual_root_and_empty_invariants() {
        let mut s = Sentence::new();
        assert!(s.is_empty());
        assert_eq!(s.words.len(), 1);
        assert!(s.real_words().is_empty());

        let root = &s.words[0];
        assert_eq!(root.id, 0);
        assert_eq!(root.form, "<root>");
        assert_eq!(root.lemma, "<root>");
        assert_eq!(root.upostag, "<root>");
        assert_eq!(root.xpostag, "<root>");
        assert_eq!(root.feats, "<root>");
        assert_eq!(root.head, None);
        assert_eq!(root.head_id_i32(), -1);

        s.empty_nodes.push(EmptyNode::new(0, 1));
        assert!(!s.is_empty());

        s.clear();
        assert!(s.is_empty());
        assert_eq!(s.words.len(), 1);

        let w = s.add_word("Hello");
        assert_eq!(w.id, 1);
        assert_eq!(w.form, "Hello");
        assert!(!s.is_empty());
        assert_eq!(s.real_words().len(), 1);
    }

    #[test]
    fn set_head_updates_sorted_children_and_rejects_out_of_bounds() {
        let mut s = Sentence::new();
        s.add_word("The");
        s.add_word("dog");
        s.add_word("barks");

        s.set_head(3, Some(0), "root").unwrap();
        s.set_head(2, Some(3), "nsubj").unwrap();
        s.set_head(1, Some(2), "det").unwrap();
        assert_eq!(s.words[0].children, vec![3]);
        assert_eq!(s.words[3].children, vec![2]);
        assert_eq!(s.words[2].children, vec![1]);
        assert_eq!(s.words[3].head_id_i32(), 0);

        // Re-attaching maintains sorted children and cleans up the old parent.
        s.set_head(1, Some(3), "dep").unwrap();
        assert!(s.words[2].children.is_empty());
        assert_eq!(s.words[3].children, vec![1, 2]);

        // Unlinking individual word removes it from its parent.
        s.set_head(1, None, "").unwrap();
        assert_eq!(s.words[3].children, vec![2]);
        assert_eq!(s.words[1].head, None);

        // Bounds checks
        assert!(matches!(
            s.set_head(0, Some(0), "root"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            s.set_head(4, Some(0), "root"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            s.set_head(1, Some(4), "dep"),
            Err(UdpipeError::InvalidOption(_))
        ));

        s.unlink_all_words();
        for w in &s.words {
            assert_eq!(w.head, None);
            assert!(w.deprel.is_empty());
            assert!(w.children.is_empty());
        }
    }

    #[test]
    fn token_misc_escapes_round_trip_and_follows_spaces_after_rules() {
        let mut w = Word::new(1, "word");
        assert!(w.space_after());
        assert_eq!(w.spaces_after(), " ");
        assert_eq!(w.spaces_before(), "");
        assert_eq!(w.spaces_in_token(), "");
        assert_eq!(w.token_range(), None);

        w.misc = "Custom=1|Other=2".to_string();
        w.set_space_after(false);
        assert!(!w.space_after());
        assert_eq!(w.spaces_after(), "");
        assert_eq!(w.misc, "Custom=1|Other=2|SpaceAfter=No");

        w.set_spaces_before(" \t|\r\n\\");
        assert_eq!(w.spaces_before(), " \t|\r\n\\");
        assert!(w.misc.contains(r"SpacesBefore=\s\t\p\r\n\\"));

        w.set_spaces_in_token("a b\tc");
        assert_eq!(w.spaces_in_token(), "a b\tc");

        // SpacesAfter special rules
        w.set_spaces_after("");
        assert!(!w.space_after());
        assert!(!w.misc.contains("SpacesAfter="));

        w.set_spaces_after(" ");
        assert!(w.space_after());
        assert!(!w.misc.contains("SpaceAfter="));
        assert!(!w.misc.contains("SpacesAfter="));

        w.set_spaces_after("\n\n");
        assert!(w.space_after());
        assert_eq!(w.spaces_after(), "\n\n");
        assert!(w.misc.contains(r"SpacesAfter=\n\n"));

        // TokenRange
        w.set_token_range(Some((12, 16)));
        assert_eq!(w.token_range(), Some((12, 16)));
        w.set_token_range(None);
        assert_eq!(w.token_range(), None);

        // Unknown escape sequences and trailing backslash stay literal
        let mut mwt = MultiwordToken::new(1, 2, "del", r"SpacesBefore=\q\");
        assert_eq!(mwt.spaces_before(), r"\q\");
        mwt.feats = "Typo=Yes".to_string();
        assert_eq!(mwt.feats, "Typo=Yes");
    }

    #[test]
    fn sentence_comment_helpers_create_update_and_remove_comments() {
        let mut s = Sentence::new();
        assert!(!s.has_new_doc());
        assert_eq!(s.new_doc(), None);
        assert!(!s.has_new_par());
        assert_eq!(s.new_par(), None);

        s.set_new_doc(true, None);
        assert!(s.has_new_doc());
        assert_eq!(s.new_doc(), Some(""));
        assert_eq!(s.comments, vec!["# newdoc"]);

        s.set_new_doc(true, Some("doc-1"));
        assert!(s.has_new_doc());
        assert_eq!(s.new_doc(), Some("doc-1"));
        assert_eq!(s.comments, vec!["# newdoc id = doc-1"]);

        s.set_new_par(true, None);
        assert!(s.has_new_par());
        assert_eq!(s.new_par(), Some(""));

        s.set_sent_id(Some("s1"));
        s.set_text(Some("Line 1\nLine 2\rDone"));
        assert_eq!(s.sent_id(), Some("s1"));
        assert_eq!(s.text(), Some("Line 1 Line 2 Done"));

        s.set_new_doc(false, None);
        s.set_new_par(false, None);
        s.set_sent_id(None);
        s.set_text(None);
        assert!(s.comments.is_empty());
    }
}
