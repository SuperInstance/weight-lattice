//! Join cells: the lattice primitives `weight-lattice` is built from.
//!
//! Every cell in this module implements [`JoinSemilattice`]: a join that is
//! idempotent, commutative and associative, so the order in which two
//! observations arrive cannot change the merged result. Cells with a
//! meaningful "information the peer lacks" subset also implement [`Delta`].

use alloc::collections::BTreeMap;
use core::cmp::Ordering;

/// A value that can be joined with another value of the same type.
///
/// The join is the least upper bound in a partial order. It is
/// idempotent (`join(a, a) == a`), commutative (`join(a, b) ==
/// join(b, a)`) and associative (`join(join(a, b), c) == join(a, join(b,
/// c))`).
pub trait JoinSemilattice {
    /// Least upper bound of `self` and `other`, applied in place.
    fn join(&mut self, other: &Self);

    /// Join and report whether the value changed.
    ///
    /// A changed flag lets a gossip path skip re-serialising a cell it did
    /// not learn anything from.
    fn join_changed(&mut self, other: &Self) -> bool;
}

/// Delta extraction: the portion of `self` that `other` does not already
/// have.
///
/// Implementations must satisfy
/// `join(other, self.delta(other)) == join(other, self)`: sending the delta
/// to the peer has the same effect as sending the whole value.
pub trait Delta {
    /// The minimal delta.
    fn delta(&self, other: &Self) -> Self;
}

/// Bitwise-OR cell over one byte.
///
/// Join is `|`, so any bit that is set in either operand stays set. This is
/// the presence cell: a tensor that one actor has observed exists can never
/// be un-observed by a join.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct OrCell(u8);

impl OrCell {
    /// Presence bit: the tensor was observed to exist.
    pub const PRESENT: u8 = 0b0000_0001;

    /// A cell holding exactly these bits.
    pub const fn new(bits: u8) -> Self {
        Self(bits)
    }

    /// The bottom cell: no bits set.
    pub const fn empty() -> Self {
        Self(0)
    }

    /// The raw bit set.
    pub const fn get(self) -> u8 {
        self.0
    }

    /// Overwrite the cell. Use only to initialise or replace local state;
    /// the monotone join is [`JoinSemilattice::join`].
    pub fn set(&mut self, bits: u8) {
        self.0 = bits;
    }

    /// True when every bit of `mask` is set.
    pub const fn has(self, mask: u8) -> bool {
        self.0 & mask == mask
    }

    /// True when no bit is set.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl JoinSemilattice for OrCell {
    #[inline]
    fn join(&mut self, other: &Self) {
        self.0 |= other.0;
    }

    #[inline]
    fn join_changed(&mut self, other: &Self) -> bool {
        let changed = self.0 & other.0 != other.0;
        self.0 |= other.0;
        changed
    }
}

impl Delta for OrCell {
    #[inline]
    fn delta(&self, other: &Self) -> Self {
        Self(self.0 & !other.0)
    }
}

/// Number of 64-bit words in a [`MaxWord`].
pub const MAX_WORD_WORDS: usize = 5;

/// A fixed-width word compared **lexicographically**.
///
/// The word is a single scalar in a total order, not a vector of independent
/// lanes: `join` takes the greater *whole* word, never a component-wise
/// maximum. Ordering is by word 0 first, then word 1, and so on; the first
/// differing word decides.
///
/// The packing used by this crate (see [`crate::TensorObs::order_key`) is
/// `tensor_id | timestamp | actor | digest-prefix`: word 0 is the tensor
/// id, word 1 the raw hybrid-logical-clock word, word 2 the actor id, and
/// words 3 and 4 the first 16 bytes of the digest read big-endian. The
/// digest prefix is enough to separate two observations that share a
/// timestamp and an actor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MaxWord {
    words: [u64; MAX_WORD_WORDS],
}

impl MaxWord {
    /// The bottom word: all words zero.
    pub const fn new() -> Self {
        Self {
            words: [0u64; MAX_WORD_WORDS],
        }
    }

    /// A word from its five 64-bit lanes.
    pub const fn from_words(words: [u64; MAX_WORD_WORDS]) -> Self {
        Self { words }
    }

    /// The five lanes.
    pub const fn words(&self) -> &[u64; MAX_WORD_WORDS] {
        &self.words
    }

    /// One lane.
    pub const fn word(&self, index: usize) -> u64 {
        self.words[index]
    }

    /// Overwrite one lane (local mutation; the monotone join is
    /// [`JoinSemilattice::join`]).
    pub fn set_word(&mut self, index: usize, value: u64) {
        self.words[index] = value;
    }

    /// Write eight bytes into a lane, big-endian.
    pub fn set_bytes(&mut self, index: usize, bytes: &[u8; 8]) {
        self.words[index] = u64::from_be_bytes(*bytes);
    }
}

impl PartialOrd for MaxWord {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MaxWord {
    fn cmp(&self, other: &Self) -> Ordering {
        self.words.cmp(&other.words)
    }
}

impl JoinSemilattice for MaxWord {
    #[inline]
    fn join(&mut self, other: &Self) {
        if *other > *self {
            *self = *other;
        }
    }

    #[inline]
    fn join_changed(&mut self, other: &Self) -> bool {
        if *other > *self {
            *self = *other;
            true
        } else {
            false
        }
    }
}

impl Delta for MaxWord {
    #[inline]
    fn delta(&self, other: &Self) -> Self {
        if *self > *other {
            *self
        } else {
            Self::new()
        }
    }
}

/// Hybrid logical clock packed into one 64-bit word.
///
/// Layout: bits 0..=19 hold a 20-bit intra-millisecond counter, bits
/// 20..=63 hold a 44-bit millisecond field.
///
/// * `millis` is the caller's monotone physical clock; this type never
///   reads a clock.
/// * The millisecond field is masked to 44 bits, so it wraps after
///   `2^44` milliseconds — about 557 years of continuous physical time.
///   The counter is 20 bits, so it wraps after 1,048,576 ticks inside one
///   millisecond; [`HlcWord::tick`] carries into the millisecond field
///   when it does.
/// * After a millisecond wrap the raw word restarts from zero, so the
///   timestamp is no longer comparable with pre-wrap values. A caller that
///   can live that long must own an epoch of its own; this crate does not
///   provide one in 0.1.0.
///
/// Because the counter sits below the millisecond field, the numeric
/// maximum of two raw words equals the lexicographic maximum of their
/// `(millis, counter)` pairs, so join is a plain `max`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct HlcWord(u64);

impl HlcWord {
    /// Bits reserved for the intra-millisecond counter.
    pub const COUNTER_BITS: u32 = 20;

    /// Largest representable counter value.
    pub const COUNTER_MAX: u32 = (1u32 << 20) - 1;

    /// Largest representable millisecond value (`2^44 - 1`).
    pub const MAX_MILLIS: u64 = u64::MAX >> Self::COUNTER_BITS;

    /// Pack `(millis, counter)`; excess bits are masked.
    pub const fn new(millis: u64, counter: u32) -> Self {
        Self(
            ((millis & Self::MAX_MILLIS) << Self::COUNTER_BITS)
                | ((counter as u64) & (Self::COUNTER_MAX as u64)),
        )
    }

    /// A word from its raw 64 bits.
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// The raw 64 bits.
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// The millisecond field.
    pub const fn millis(self) -> u64 {
        self.0 >> Self::COUNTER_BITS
    }

    /// The intra-millisecond counter.
    pub const fn counter(self) -> u32 {
        (self.0 & (Self::COUNTER_MAX as u64)) as u32
    }

    /// Advance the logical clock: increment the counter, carrying into the
    /// millisecond field when the counter is exhausted. The millisecond field
    /// wraps at [`HlcWord::MAX_MILLIS`].
    pub fn tick(&mut self) -> HlcWord {
        let counter = self.counter();
        if counter < Self::COUNTER_MAX {
            *self = Self::new(self.millis(), counter + 1);
        } else {
            *self = Self::new(self.millis().wrapping_add(1) & Self::MAX_MILLIS, 0);
        }
        *self
    }
}

impl JoinSemilattice for HlcWord {
    #[inline]
    fn join(&mut self, other: &Self) {
        if other.0 > self.0 {
            self.0 = other.0;
        }
    }

    #[inline]
    fn join_changed(&mut self, other: &Self) -> bool {
        if other.0 > self.0 {
            self.0 = other.0;
            true
        } else {
            false
        }
    }
}

impl Delta for HlcWord {
    #[inline]
    fn delta(&self, other: &Self) -> Self {
        if self.0 > other.0 {
            *self
        } else {
            Self(0)
        }
    }
}

/// Last-writer-wins register.
///
/// The ordering key is `(ts, actor, value)`, compared lexicographically:
/// the hybrid-logical-clock word decides first, the actor id breaks a
/// timestamp tie, and the value breaks a tie between two observations that
/// share a timestamp *and* an actor. The value takes part in the key so
/// that the key is a **total** order — without it, two observations with the
/// same `(ts, actor)` and different values would not join commutatively,
/// and the merge would depend on arrival order.
///
/// The value is kept, not computed: the winner's payload is stored as-is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LwwCell<T> {
    ts: HlcWord,
    actor: u64,
    value: T,
}

impl<T> LwwCell<T> {
    /// A cell with an explicit ordering key.
    pub const fn new(ts: HlcWord, actor: u64, value: T) -> Self {
        Self { ts, actor, value }
    }

    /// The timestamp half of the key.
    pub const fn ts(&self) -> HlcWord {
        self.ts
    }

    /// The actor half of the key.
    pub const fn actor(&self) -> u64 {
        self.actor
    }

    /// The stored value.
    pub const fn value(&self) -> &T {
        &self.value
    }

    /// Replace the stored value, keeping the key. Use only to initialise or
    /// replace local state; the monotone join is
    /// [`JoinSemilattice::join`].
    pub fn set_value(&mut self, value: T) {
        self.value = value;
    }
}

impl<T: Ord + Clone> LwwCell<T> {
    /// The ordering key.
    pub fn key(&self) -> (HlcWord, u64, &T) {
        (self.ts, self.actor, &self.value)
    }
}

impl<T: Ord + Clone + Default + PartialEq> LwwCell<T> {
    /// True when the cell holds the bottom observation: a zero timestamp, a
    /// zero actor and the default value.
    ///
    /// An observation that should be distinguishable from the bottom must
    /// carry a non-zero timestamp or a non-zero actor id.
    pub fn is_bottom(&self) -> bool {
        self.ts == HlcWord::default() && self.actor == 0 && self.value == T::default()
    }
}

impl<T: Ord + Clone> JoinSemilattice for LwwCell<T> {
    #[inline]
    fn join(&mut self, other: &Self) {
        if (other.ts, other.actor, &other.value) > (self.ts, self.actor, &self.value) {
            self.ts = other.ts;
            self.actor = other.actor;
            self.value = other.value.clone();
        }
    }

    #[inline]
    fn join_changed(&mut self, other: &Self) -> bool {
        if (other.ts, other.actor, &other.value) > (self.ts, self.actor, &self.value) {
            self.ts = other.ts;
            self.actor = other.actor;
            self.value = other.value.clone();
            true
        } else {
            false
        }
    }
}

impl<T: Ord + Clone + Default> Delta for LwwCell<T> {
    #[inline]
    fn delta(&self, other: &Self) -> Self {
        if (self.ts, self.actor, &self.value) > (other.ts, other.actor, &other.value) {
            self.clone()
        } else {
            LwwCell::new(HlcWord::default(), 0, T::default())
        }
    }
}

/// One actor's lane: how many things it reported, and when it was last seen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActorLane {
    /// The grow-only counter for this actor.
    pub count: u64,
    /// The latest timestamp at which this actor was seen.
    pub last_seen: HlcWord,
}

impl ActorLane {
    /// A lane with an explicit count and last-seen word.
    pub const fn new(count: u64, last_seen: HlcWord) -> Self {
        Self { count, last_seen }
    }
}

/// Per-actor grow-only counters: a GCounter with a dynamic lane set.
///
/// Each actor owns its own lane: only the owner is meant to increment it, and
/// a join takes the **maximum** of the two lane values, never their sum. A
/// count therefore never shrinks ([`crate::WeightState`] invariant I2) and
/// two engines that both counted the same thing converge on one number.
///
/// The last-seen word of a lane grows by maximum as well: it is a timestamp,
/// not a counter.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ActorCounts {
    lanes: BTreeMap<u64, ActorLane>,
}

impl ActorCounts {
    /// An empty set of lanes.
    pub fn new() -> Self {
        Self {
            lanes: BTreeMap::new(),
        }
    }

    /// Add `by` to an actor's counter, saturating at `u64::MAX` so a lane
    /// can never wrap.
    pub fn add(&mut self, actor: u64, by: u64) {
        let lane = self.lanes.entry(actor).or_default();
        lane.count = lane.count.saturating_add(by);
    }

    /// Record that an actor was seen at `ts`; the last-seen word only ever
    /// grows.
    pub fn note_seen(&mut self, actor: u64, ts: HlcWord) {
        let lane = self.lanes.entry(actor).or_default();
        if ts > lane.last_seen {
            lane.last_seen = ts;
        }
    }

    /// An actor's counter.
    pub fn count(&self, actor: u64) -> u64 {
        self.lanes.get(&actor).map_or(0, |lane| lane.count)
    }

    /// An actor's last-seen word.
    pub fn last_seen(&self, actor: u64) -> Option<HlcWord> {
        self.lanes.get(&actor).map(|lane| lane.last_seen)
    }

    /// Insert a lane directly. Used to rebuild a lane set from a
    /// canonical encoding; ordinary callers should use
    /// [`ActorCounts::add`] and [`ActorCounts::note_seen`], which keep
    /// the grow-only invariant.
    pub(crate) fn lanes_insert(&mut self, actor: u64, lane: ActorLane) {
        self.lanes.insert(actor, lane);
    }

    /// One actor's lane.
    pub fn lane(&self, actor: u64) -> Option<&ActorLane> {
        self.lanes.get(&actor)
    }

    /// Number of actors with a lane.
    pub fn len(&self) -> usize {
        self.lanes.len()
    }

    /// True when no actor has a lane.
    pub fn is_empty(&self) -> bool {
        self.lanes.is_empty()
    }

    /// The sum of all counters, saturating at `u64::MAX`.
    pub fn total(&self) -> u64 {
        self.lanes
            .values()
            .fold(0u64, |acc, lane| acc.saturating_add(lane.count))
    }

    /// The lanes, ordered by actor id.
    pub fn iter(&self) -> impl Iterator<Item = (u64, ActorLane)> + '_ {
        self.lanes.iter().map(|(&actor, lane)| (actor, *lane))
    }
}

impl JoinSemilattice for ActorCounts {
    fn join(&mut self, other: &Self) {
        for (&actor, lane) in other.lanes.iter() {
            let mine = self.lanes.entry(actor).or_default();
            if lane.count > mine.count {
                mine.count = lane.count;
            }
            if lane.last_seen > mine.last_seen {
                mine.last_seen = lane.last_seen;
            }
        }
    }

    fn join_changed(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (&actor, lane) in other.lanes.iter() {
            let mine = self.lanes.entry(actor).or_default();
            if lane.count > mine.count {
                mine.count = lane.count;
                changed = true;
            }
            if lane.last_seen > mine.last_seen {
                mine.last_seen = lane.last_seen;
                changed = true;
            }
        }
        changed
    }
}

impl Delta for ActorCounts {
    fn delta(&self, other: &Self) -> Self {
        let mut out = Self::new();
        for (&actor, lane) in self.lanes.iter() {
            match other.lanes.get(&actor) {
                // The peer has no lane for this actor at all: the existence
                // of the lane is itself something the peer lacks, so the
                // whole lane travels.
                None => {
                    out.lanes.insert(actor, *lane);
                }
                Some(&other_lane) => {
                    let count = if lane.count > other_lane.count {
                        lane.count
                    } else {
                        0
                    };
                    let last_seen = if lane.last_seen > other_lane.last_seen {
                        lane.last_seen
                    } else {
                        HlcWord::default()
                    };
                    if count != 0 || last_seen != HlcWord::default() {
                        out.lanes.insert(actor, ActorLane { count, last_seen });
                    }
                }
            }
        }
        out
    }
}
