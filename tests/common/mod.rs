//! Shared test helpers: fixed-seed SplitMix64, digest and
//! fingerprint helpers, and random state builders.
//!
//! The generator is a plain SplitMix64 implementation (the same public
//! algorithm), written here so the crate keeps zero dependencies and the
//! test runs are reproducible bit-for-bit across debug and release.

#![allow(dead_code)]

use weight_lattice::{HlcWord, TensorKind, WeightState};

/// Fixed-seed SplitMix64: deterministic across debug/release and platforms.
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// New generator from a seed.
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Next 64-bit output.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform value in `0..n` (n > 0).
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// Deterministic 32-byte digest for a tag byte.
///
/// Not a real hash: the crate treats digests as opaque 32-byte values, so
/// the fixtures only need distinct, reproducible ones.
pub fn digest_of(tag: u8) -> [u8; 32] {
    let mut d = [0u8; 32];
    let mut x = (tag as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    for byte in d.iter_mut() {
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 29;
        *byte = (x >> 24) as u8;
    }
    d
}

/// FNV-1a 64-bit fingerprint of a byte string.
///
/// Used to pin a state's canonical bytes compactly in golden fixtures. It is
/// a checksum for drift detection, not a security primitive.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Hex form of a 64-bit fingerprint.
pub fn hex64(v: u64) -> String {
    format!("{v:016x}")
}

/// Fingerprint of a state's canonical bytes.
pub fn fingerprint(state: &WeightState) -> String {
    hex64(fnv1a64(&state.to_bytes()))
}

/// Number of tensor ids a random state can touch.
pub const TENSOR_IDS: u64 = 4;

/// Number of actors a random state can report.
pub const ACTORS: u64 = 3;

/// A random timestamp: small millisecond value, small counter.
pub fn ts(rng: &mut SplitMix64) -> HlcWord {
    HlcWord::new(rng.below(4), rng.below(3) as u32)
}

/// Apply one random operation to a state.
pub fn random_op(rng: &mut SplitMix64, state: &mut WeightState) {
    match rng.below(5) {
        0 => {
            // Observe a digest.
            let id = rng.below(TENSOR_IDS);
            let ts = ts(rng);
            let actor = 1 + rng.below(ACTORS);
            let digest = digest_of(rng.below(4) as u8);
            state.observe_digest(id, ts, actor, digest);
        }
        1 => {
            // Observe a kind (or presence only).
            let id = rng.below(TENSOR_IDS);
            let kind = if rng.below(3) == 0 {
                None
            } else {
                Some(TensorKind::ALL[rng.below(TensorKind::ALL.len() as u64) as usize])
            };
            state.observe_kind(id, kind);
        }
        2 => {
            // Record an edit.
            let id = rng.below(TENSOR_IDS);
            let actor = 1 + rng.below(ACTORS);
            let by = 1 + rng.below(3);
            state.record_edit(id, actor, by, ts(rng));
        }
        3 => {
            // Note that an actor was seen.
            let actor = 1 + rng.below(ACTORS);
            state.note_seen(actor, ts(rng));
        }
        _ => {
            // Note presence without a kind.
            state.observe_kind(rng.below(TENSOR_IDS), None);
        }
    }
}

/// A state built from `ops` random operations.
pub fn random_state(rng: &mut SplitMix64, ops: usize) -> WeightState {
    let mut state = WeightState::new();
    for _ in 0..ops {
        random_op(rng, &mut state);
    }
    state
}
