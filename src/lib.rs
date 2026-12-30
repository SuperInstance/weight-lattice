//! # weight-lattice
//!
//! Converge concurrent observations of weight state without a coordinator.
//!
//! When two engines watch the same live-edited weight artifact, each of
//! them ends up holding a *partial* view: which tensors exist, which digest
//! each tensor had at the moment it was looked at, how many edits each
//! actor reported, and when each actor was last seen. `weight-lattice`
//! models that view as a product lattice, so two partial views join into
//! one and the result does not depend on which view arrived first.
//!
//! This is the state-side companion to `tensor-region-merge`, which merges
//! edit *descriptions* (and reports conflicts) where this crate merges
//! *observations* (and converges them).
//!
//! When two engines watch the same live-edited weight artifact, each of
//! them ends up holding a *partial* view: which tensors exist, which digest
//! each tensor had at the moment it was looked at, how many edits each
//! actor reported, and when each actor was last seen. `weight-lattice`
//! models that view as a product lattice, so two partial views join into
//! one and the result does not depend on which view arrived first.
//!
//! # The model
//!
//! A [`WeightState`] holds one [`TensorObs`] per tensor id. Each
//! observation carries four lattice cells:
//!
//! | Field | Cell | Join |
//! |---|---|---|
//! | `digest_slot` | [`LwwCell<[u8; 32]>`] | greatest `(ts, actor, digest)` wins |
//! | `kind_slot` | [`OrCell`] | bitwise OR (presence bit plus kind bits) |
//! | `edit_count` | [`ActorCounts`] | per-actor maximum, saturating |
//! | `seen_actors` | [`ActorCounts`] | per-actor maximum, saturating |
//!
//! The join is a union over tensor ids with a field-wise join inside each
//! tensor, so it is idempotent, commutative and associative: the merge
//! order cannot change the result.
//!
//! # Quick start
//!
//! ```
//! use weight_lattice::{HlcWord, TensorKind, WeightState};
//!
//! let mut a = WeightState::new();
//! a.observe_kind(7, Some(TensorKind::F16));
//! a.observe_digest(7, HlcWord::new(1_000, 0), 1, [0xAA; 32]);
//! a.record_edit(7, 1, 2, HlcWord::new(1_000, 0));
//! a.note_seen(1, HlcWord::new(1_000, 0));
//!
//! let mut b = WeightState::new();
//! b.observe_kind(7, Some(TensorKind::F16));
//! b.observe_digest(7, HlcWord::new(2_000, 0), 2, [0xBB; 32]);
//! b.record_edit(7, 2, 3, HlcWord::new(2_000, 0));
//!
//! // The fresher digest wins; the edit counters add up per actor.
//! let mut joined = a.clone();
//! joined.join(&b);
//! assert_eq!(joined.tensor(7).unwrap().digest(), Some([0xBB; 32]));
//! assert_eq!(joined.tensor(7).unwrap().edit_count.count(1), 2);
//! assert_eq!(joined.tensor(7).unwrap().edit_count.count(2), 3);
//!
//! // The merge is order-independent, and the encoding round-trips.
//! let mut other = b.clone();
//! other.join(&a);
//! assert_eq!(joined.to_bytes(), other.to_bytes());
//! assert_eq!(WeightState::from_bytes(&joined.to_bytes()).unwrap(), joined);
//! ```
//!
//! # Limits of 0.1.0
//!
//! * There is no delete. A tensor that is absent from one state and present
//!   in another joins to *present*; a tombstone would be needed to remove
//!   one, and tombstone semantics are deferred.
//! * The digest is opaque: the crate compares digests, it never hashes or
//!   interprets them.
//! * [`HlcWord`] wraps its millisecond field after about 557 years and
//!   has no epoch of its own.
//!
//! The crate is `#![no_std]` plus `alloc`, has zero dependencies and
//! forbids `unsafe`.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

#[cfg(feature = "std")]
extern crate std;

mod cell;
mod encoding;
mod state;

pub use cell::{
    ActorCounts, ActorLane, Delta, HlcWord, JoinSemilattice, LwwCell, MaxWord, OrCell,
    MAX_WORD_WORDS,
};
pub use encoding::{DecodeError, OrderKind, MAGIC, VERSION};
pub use state::{TensorKind, TensorObs, WeightState};
