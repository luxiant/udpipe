//! Deterministic 64-bit FNV-1a hashing and ordered map/set aliases.
//!
//! Avoids `std::collections::HashMap`'s randomized `RandomState` so that hash
//! digests and iteration order remain bit-for-bit identical across runs.

// DD:DQ-11 — Provide deterministic 64-bit FNV-1a hashing and BTreeMap-based ordered containers.
// DD:F-1 — Guarantee cross-run determinism for all hash digests and collections.

use std::collections::{BTreeMap, BTreeSet};
use std::hash::{BuildHasher, Hasher};

/// Standard 64-bit FNV-1a offset basis (`14695981039346656037`).
pub const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// Standard 64-bit FNV-1a prime (`1099511628211`).
pub const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Deterministically ordered map alias backed by [`BTreeMap`].
pub type DeterministicMap<K, V> = BTreeMap<K, V>;

/// Deterministically ordered set alias backed by [`BTreeSet`].
pub type DeterministicSet<T> = BTreeSet<T>;

/// Computes the deterministic 64-bit FNV-1a hash of `bytes` using the standard offset basis.
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_64_with_seed(FNV1A_64_OFFSET_BASIS, bytes)
}

/// Computes the deterministic 64-bit FNV-1a hash of a UTF-8 string slice.
#[must_use]
pub fn fnv1a_64_str(s: &str) -> u64 {
    fnv1a_64(s.as_bytes())
}

/// Computes the deterministic 64-bit FNV-1a hash of `bytes` starting from `seed`.
#[must_use]
pub fn fnv1a_64_with_seed(seed: u64, bytes: &[u8]) -> u64 {
    let mut state = seed;
    for &byte in bytes {
        state ^= u64::from(byte);
        state = state.wrapping_mul(FNV1A_64_PRIME);
    }
    state
}

/// Deterministic [`Hasher`] implementing 64-bit FNV-1a with a fixed seed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeterministicHasher {
    state: u64,
}

impl DeterministicHasher {
    /// Creates a new hasher initialized with [`FNV1A_64_OFFSET_BASIS`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: FNV1A_64_OFFSET_BASIS,
        }
    }

    /// Creates a new hasher initialized with an explicit fixed `seed`.
    #[must_use]
    pub const fn with_seed(seed: u64) -> Self {
        Self { state: seed }
    }
}

impl Default for DeterministicHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Hasher for DeterministicHasher {
    fn finish(&self) -> u64 {
        self.state
    }

    fn write(&mut self, bytes: &[u8]) {
        self.state = fnv1a_64_with_seed(self.state, bytes);
    }
}

/// Deterministic [`BuildHasher`] producing [`DeterministicHasher`] instances
/// from a fixed seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeterministicBuildHasher {
    seed: u64,
}

impl DeterministicBuildHasher {
    /// Creates a builder using [`FNV1A_64_OFFSET_BASIS`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            seed: FNV1A_64_OFFSET_BASIS,
        }
    }

    /// Creates a builder initialized with a fixed `seed`.
    #[must_use]
    pub const fn with_seed(seed: u64) -> Self {
        Self { seed }
    }

    /// Returns the fixed seed used by this builder.
    #[must_use]
    pub const fn seed(self) -> u64 {
        self.seed
    }
}

impl Default for DeterministicBuildHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl BuildHasher for DeterministicBuildHasher {
    type Hasher = DeterministicHasher;

    fn build_hasher(&self) -> Self::Hasher {
        DeterministicHasher::with_seed(self.seed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn matches_standard_fnv1a_64_test_vectors() {
        // Official IETF FNV-1a 64-bit reference vectors
        assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a_64(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a_64_str("foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn custom_seed_changes_digest_deterministically() {
        let h1 = fnv1a_64_with_seed(42, b"udpipe");
        let h2 = fnv1a_64_with_seed(42, b"udpipe");
        let h3 = fnv1a_64_with_seed(43, b"udpipe");
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
    }

    #[test]
    fn build_hasher_produces_stable_hashes_across_instances() {
        let b1 = DeterministicBuildHasher::new();
        let b2 = DeterministicBuildHasher::default();
        assert_eq!(b1.hash_one("sentence-1"), b2.hash_one("sentence-1"));

        let mut map: HashMap<&str, usize, DeterministicBuildHasher> =
            HashMap::with_hasher(DeterministicBuildHasher::with_seed(99));
        map.insert("upos", 1);
        map.insert("xpos", 2);
        assert_eq!(map.get("upos"), Some(&1));
        assert_eq!(map.get("xpos"), Some(&2));
    }
}
