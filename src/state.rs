//! The observable state of a live-edited weight artifact.
//!
//! A [`WeightState`] is what an engine *knows* about a weight artifact: per
//! tensor, the digest it last saw, the kinds it saw, and how many edits each
//! actor reported; plus which actors have been seen and when.
//!
//! The join is a union over tensor ids with a field-wise join inside each
//! tensor, so two engines that observed the same artifact converge on the
//! same state no matter which observations arrive first.

use alloc::vec::Vec;

use crate::cell::{ActorCounts, Delta, HlcWord, JoinSemilattice, LwwCell, MaxWord, OrCell};

/// The kind of a tensor, as observed without decoding its payload.
///
/// Seven classes are enough to separate the layouts an editor has to treat
/// differently; a caller that needs finer granularity can carry it in the
/// digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TensorKind {
    /// 32-bit float.
    F32,
    /// 16-bit float.
    F16,
    /// Brain float (16-bit, exponent, mantissa).
    BF16,
    /// 8-bit integer.
    I8,
    /// 16-bit integer.
    I16,
    /// 32-bit integer.
    I32,
    /// 64-bit float.
    F64,
}

impl TensorKind {
    /// Every kind, in bit order.
    pub const ALL: [TensorKind; 7] = [
        TensorKind::F32,
        TensorKind::F16,
        TensorKind::BF16,
        TensorKind::I8,
        TensorKind::I16,
        TensorKind::I32,
        TensorKind::F64,
    ];

    /// The kind's ordinal.
    pub const fn index(self) -> u8 {
        self as u8
    }

    /// The bit this kind occupies in a [`TensorObs::kind_slot`].
    ///
    /// Bit 0 is reserved for presence, so the kinds live in bits 1..=7.
    pub const fn bit(self) -> u8 {
        1u8 << (1 + self.index())
    }

    /// The kind a bit stands for, if any.
    pub fn from_bit(bit: u8) -> Option<TensorKind> {
        if bit == 0 {
            return None;
        }
        TensorKind::ALL.get(bit as usize - 1).copied()
    }
}

/// What one engine observed about one tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorObs {
    /// The tensor this observation is about.
    pub tensor_id: u64,
    /// The winning digest: last writer wins on `(ts, actor, digest)`.
    pub digest_slot: LwwCell<[u8; 32]>,
    /// Presence bit plus the bits of every kind that was observed.
    pub kind_slot: OrCell,
    /// Per-actor edit counters for this tensor.
    pub edit_count: ActorCounts,
}

impl TensorObs {
    /// A bottom observation of `tensor_id`: nothing known yet.
    pub fn new(tensor_id: u64) -> Self {
        Self {
            tensor_id,
            digest_slot: LwwCell::new(HlcWord::default(), 0, [0u8; 32]),
            kind_slot: OrCell::empty(),
            edit_count: ActorCounts::new(),
        }
    }

    /// Record a digest observation. The join keeps the greater key, so a
    /// stale observation never overwrites a fresher one.
    pub fn observe_digest(&mut self, ts: HlcWord, actor: u64, digest: [u8; 32]) {
        self.digest_slot.join(&LwwCell::new(ts, actor, digest));
    }

    /// Record that the tensor exists, and optionally which kind it is.
    pub fn observe_kind(&mut self, kind: Option<TensorKind>) {
        self.kind_slot.join(&OrCell::new(OrCell::PRESENT));
        if let Some(kind) = kind {
            self.kind_slot.join(&OrCell::new(kind.bit()));
        }
    }

    /// Record an edit by `actor`, and when it happened.
    pub fn record_edit(&mut self, actor: u64, by: u64, ts: HlcWord) {
        self.edit_count.add(actor, by);
        self.edit_count.note_seen(actor, ts);
    }

    /// True when the tensor was observed to exist.
    pub fn present(&self) -> bool {
        self.kind_slot.has(OrCell::PRESENT)
    }

    /// The kinds that were observed.
    pub fn observed_kinds(&self) -> impl Iterator<Item = TensorKind> + '_ {
        TensorKind::ALL
            .into_iter()
            .filter(move |kind| self.kind_slot.has(kind.bit()))
    }

    /// The winning digest, if any observation carried one.
    pub fn digest(&self) -> Option<[u8; 32]> {
        if self.digest_slot.is_bottom() {
            None
        } else {
            Some(*self.digest_slot.value())
        }
    }

    /// The `version | actor | digest-prefix` ordering key of this
    /// observation.
    ///
    /// Word 0 is the tensor id, word 1 the raw clock word, word 2 the actor
    /// id, words 3 and 4 the first 16 bytes of the digest read big-endian.
    pub fn order_key(&self) -> MaxWord {
        let mut key = MaxWord::new();
        key.set_word(0, self.tensor_id);
        key.set_word(1, self.digest_slot.ts().raw());
        key.set_word(2, self.digest_slot.actor());
        let digest = self.digest_slot.value();
        key.set_bytes(3, &digest[0..8].try_into().expect("8 bytes"));
        key.set_bytes(4, &digest[8..16].try_into().expect("8 bytes"));
        key
    }

    /// The part of this observation that `other` does not have, or `None`
    /// when `other` already has all of it.
    ///
    /// The delta follows the crate-wide discipline:
    /// `join(other, self.delta(other)) == join(other, self)`.
    ///
    /// When `other` has no entry for this tensor at all, the delta is
    /// always returned — even if every field is bottom — because the
    /// *existence* of the entry is itself something the peer lacks.
    pub fn delta(&self, other: Option<&TensorObs>) -> Option<TensorObs> {
        let other_digest = other.map_or_else(
            || LwwCell::new(HlcWord::default(), 0, [0u8; 32]),
            |o| o.digest_slot,
        );
        let other_kind = other.map_or_else(OrCell::empty, |o| o.kind_slot);
        let other_counts = other.map_or_else(ActorCounts::new, |o| o.edit_count.clone());

        let digest_slot = self.digest_slot.delta(&other_digest);
        let kind_slot = self.kind_slot.delta(&other_kind);
        let edit_count = self.edit_count.delta(&other_counts);

        let empty_digest = digest_slot.is_bottom();
        if other.is_some() && empty_digest && kind_slot.is_empty() && edit_count.is_empty() {
            return None;
        }
        Some(Self {
            tensor_id: self.tensor_id,
            digest_slot,
            kind_slot,
            edit_count,
        })
    }
}

/// The observable state of a weight artifact.
///
/// `tensors` is kept sorted by tensor id and holds at most one entry per
/// id, so the state has exactly one canonical form and one canonical byte
/// encoding.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WeightState {
    /// One observation per known tensor, sorted by tensor id.
    pub tensors: Vec<TensorObs>,
    /// Per-actor observation counters and last-seen timestamps.
    pub seen_actors: ActorCounts,
}

impl WeightState {
    /// The empty state: the bottom of the lattice.
    pub fn new() -> Self {
        Self {
            tensors: Vec::new(),
            seen_actors: ActorCounts::new(),
        }
    }

    /// The observation of one tensor.
    pub fn tensor(&self, tensor_id: u64) -> Option<&TensorObs> {
        self.tensors
            .binary_search_by_key(&tensor_id, |t| t.tensor_id)
            .ok()
            .map(|index| &self.tensors[index])
    }

    /// The mutable observation of one tensor, inserting a bottom entry if it
    /// is not there yet.
    pub fn tensor_mut(&mut self, tensor_id: u64) -> &mut TensorObs {
        match self
            .tensors
            .binary_search_by_key(&tensor_id, |t| t.tensor_id)
        {
            Ok(index) => &mut self.tensors[index],
            Err(index) => {
                self.tensors.insert(index, TensorObs::new(tensor_id));
                &mut self.tensors[index]
            }
        }
    }

    /// Record a digest observation of a tensor.
    pub fn observe_digest(&mut self, tensor_id: u64, ts: HlcWord, actor: u64, digest: [u8; 32]) {
        self.tensor_mut(tensor_id).observe_digest(ts, actor, digest);
    }

    /// Record that a tensor exists, and optionally which kind it is.
    pub fn observe_kind(&mut self, tensor_id: u64, kind: Option<TensorKind>) {
        self.tensor_mut(tensor_id).observe_kind(kind);
    }

    /// Record an edit by an actor on a tensor.
    pub fn record_edit(&mut self, tensor_id: u64, actor: u64, by: u64, ts: HlcWord) {
        self.tensor_mut(tensor_id).record_edit(actor, by, ts);
    }

    /// Record that an actor was seen at a time.
    pub fn note_seen(&mut self, actor: u64, ts: HlcWord) {
        self.seen_actors.note_seen(actor, ts);
    }

    /// Join two states: the union of their tensor sets, joined field by
    /// field inside each tensor.
    ///
    /// The join is idempotent, commutative and associative, so the order in
    /// which observations arrive cannot change the result.
    pub fn join(&mut self, other: &Self) {
        let merged = self.merged_with(other);
        self.tensors = merged.tensors;
        self.seen_actors = merged.seen_actors;
    }

    /// Join and report whether the state changed.
    pub fn join_changed(&mut self, other: &Self) -> bool {
        let merged = self.merged_with(other);
        let changed = merged.tensors != self.tensors || merged.seen_actors != self.seen_actors;
        if changed {
            self.tensors = merged.tensors;
            self.seen_actors = merged.seen_actors;
        }
        changed
    }

    /// The union of two states, without mutating either.
    pub fn merged_with(&self, other: &Self) -> Self {
        let mut out = Self::new();
        let mut i = 0usize;
        let mut j = 0usize;
        while i < self.tensors.len() && j < other.tensors.len() {
            match self.tensors[i].tensor_id.cmp(&other.tensors[j].tensor_id) {
                core::cmp::Ordering::Less => {
                    out.tensors.push(self.tensors[i].clone());
                    i += 1;
                }
                core::cmp::Ordering::Greater => {
                    out.tensors.push(other.tensors[j].clone());
                    j += 1;
                }
                core::cmp::Ordering::Equal => {
                    out.tensors
                        .push(join_tensor(&self.tensors[i], &other.tensors[j]));
                    i += 1;
                    j += 1;
                }
            }
        }
        out.tensors.extend_from_slice(&self.tensors[i..]);
        out.tensors.extend_from_slice(&other.tensors[j..]);
        out.seen_actors = self.seen_actors.clone();
        out.seen_actors.join(&other.seen_actors);
        out
    }

    /// The part of this state that `other` does not have.
    ///
    /// The delta follows the crate-wide discipline:
    /// `join(other, self.delta(other)) == join(other, self)`. Sending the
    /// delta to the peer has the same effect as sending the whole state.
    pub fn delta(&self, other: &Self) -> Self {
        let mut out = Self::new();
        for tensor in &self.tensors {
            let peer = other.tensor(tensor.tensor_id);
            if let Some(delta) = tensor.delta(peer) {
                out.tensors.push(delta);
            }
        }
        out.seen_actors = self.seen_actors.delta(&other.seen_actors);
        out
    }
}

/// The field-wise join of two observations of the same tensor.
fn join_tensor(a: &TensorObs, b: &TensorObs) -> TensorObs {
    let mut out = a.clone();
    out.digest_slot.join(&b.digest_slot);
    out.kind_slot.join(&b.kind_slot);
    out.edit_count.join(&b.edit_count);
    out
}
