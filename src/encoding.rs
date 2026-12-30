//! Canonical byte encoding: `WLAT` version 1.
//!
//! Layout (every integer big-endian):
//!
//! ```text
//! header:  magic[4] = b"WLAT" | version u8 = 1 | flags u8 = 0
//!          | tensor_count u64 | actor_count u64
//! tensor:  tensor_id u64 | kind_mask u8 | digest_ts u64 | digest_actor u64
//!          | digest[32] | lane_count u64
//! lane:    actor u64 | count u64 | last_seen u64
//! actor:   actor u64 | count u64 | last_seen u64
//! ```
//!
//! Tensors are written in ascending tensor id, lanes in ascending actor id,
//! actors in ascending actor id. The encoding is canonical: one state has
//! exactly one byte string, the same state encodes to the same bytes in
//! debug and release, and `decode(encode(state)) == state`.

use alloc::vec::Vec;

use crate::cell::{ActorCounts, ActorLane, HlcWord, LwwCell, OrCell};
use crate::state::{TensorObs, WeightState};

/// Magic bytes at the start of every encoded state.
pub const MAGIC: [u8; 4] = *b"WLAT";

/// Encoding version this crate writes and reads.
pub const VERSION: u8 = 1;

/// Size of the encoded header in bytes.
pub const HEADER_LEN: usize = 4 + 1 + 1 + 8 + 8;

/// Which id sequence broke the canonical ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderKind {
    /// The tensor ids were not strictly ascending.
    TensorId,
    /// The actor ids were not strictly ascending.
    ActorId,
}

/// Errors from [`WeightState::from_bytes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// The magic bytes did not match.
    BadMagic,
    /// The version byte is not one this crate reads.
    BadVersion,
    /// The reserved flags byte was not zero.
    BadFlags {
        /// The flags byte that was read.
        got: u8,
    },
    /// The input ended before the structure it declares.
    ShortInput {
        /// Bytes the header says are needed.
        needed: usize,
        /// Bytes actually available.
        got: usize,
    },
    /// Bytes were left over after the declared structure was read.
    TrailingBytes {
        /// Bytes left over.
        extra: usize,
    },
    /// Ids were not in the canonical ascending order.
    NonCanonicalOrder {
        /// Which id sequence was wrong.
        kind: OrderKind,
        /// Index of the offending entry.
        index: usize,
    },
}

#[cfg(feature = "std")]
impl std::error::Error for DecodeError {}

impl core::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            DecodeError::BadMagic => write!(f, "bad magic bytes"),
            DecodeError::BadVersion => write!(f, "unsupported version"),
            DecodeError::BadFlags { got } => write!(f, "reserved flags byte was {got}"),
            DecodeError::ShortInput { needed, got } => {
                write!(f, "input too short: needed {needed} bytes, got {got}")
            }
            DecodeError::TrailingBytes { extra } => {
                write!(f, "{extra} trailing bytes after the declared structure")
            }
            DecodeError::NonCanonicalOrder { kind, index } => {
                write!(
                    f,
                    "{kind:?} ids are not strictly ascending at index {index}"
                )
            }
        }
    }
}

impl WeightState {
    /// Write the canonical encoding of this state into `out`.
    ///
    /// Returns the number of bytes written, or `None` if `out` is too
    /// short. No allocation.
    pub fn write_to(&self, out: &mut [u8]) -> Option<usize> {
        let needed = self.encoded_len();
        if out.len() < needed {
            return None;
        }
        out[..4].copy_from_slice(&MAGIC);
        out[4] = VERSION;
        out[5] = 0;
        out[6..14].copy_from_slice(&(self.tensors.len() as u64).to_be_bytes());
        out[14..22].copy_from_slice(&(self.seen_actors.len() as u64).to_be_bytes());

        let mut p = HEADER_LEN;
        for tensor in &self.tensors {
            out[p..p + 8].copy_from_slice(&tensor.tensor_id.to_be_bytes());
            out[p + 8] = tensor.kind_slot.get();
            out[p + 9..p + 17].copy_from_slice(&tensor.digest_slot.ts().raw().to_be_bytes());
            out[p + 17..p + 25].copy_from_slice(&tensor.digest_slot.actor().to_be_bytes());
            out[p + 25..p + 57].copy_from_slice(tensor.digest_slot.value());
            let lane_count = tensor.edit_count.len() as u64;
            out[p + 57..p + 65].copy_from_slice(&lane_count.to_be_bytes());
            p += 65;
            for (actor, lane) in tensor.edit_count.iter() {
                out[p..p + 8].copy_from_slice(&actor.to_be_bytes());
                out[p + 8..p + 16].copy_from_slice(&lane.count.to_be_bytes());
                out[p + 16..p + 24].copy_from_slice(&lane.last_seen.raw().to_be_bytes());
                p += 24;
            }
        }
        for (actor, lane) in self.seen_actors.iter() {
            out[p..p + 8].copy_from_slice(&actor.to_be_bytes());
            out[p + 8..p + 16].copy_from_slice(&lane.count.to_be_bytes());
            out[p + 16..p + 24].copy_from_slice(&lane.last_seen.raw().to_be_bytes());
            p += 24;
        }
        Some(p)
    }

    /// The canonical encoding of this state.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = alloc::vec![0u8; self.encoded_len()];
        let n = self.write_to(&mut out).expect("buffer sized to the state");
        out.truncate(n);
        out
    }

    /// The exact number of bytes the canonical encoding takes.
    pub fn encoded_len(&self) -> usize {
        let lanes: usize = self.tensors.iter().map(|t| t.edit_count.len() * 24).sum();
        HEADER_LEN + self.tensors.len() * 65 + lanes + self.seen_actors.len() * 24
    }

    /// Decode a canonical `WLAT`/v1 state.
    ///
    /// Rejects: bad magic, an unsupported version, a non-zero reserved flags
    /// byte, a truncated body, trailing bytes and ids that are not in
    /// strictly ascending order.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DecodeError> {
        if bytes.len() < HEADER_LEN {
            return Err(DecodeError::ShortInput {
                needed: HEADER_LEN,
                got: bytes.len(),
            });
        }
        if bytes[..4] != MAGIC {
            return Err(DecodeError::BadMagic);
        }
        if bytes[4] != VERSION {
            return Err(DecodeError::BadVersion);
        }
        if bytes[5] != 0 {
            return Err(DecodeError::BadFlags { got: bytes[5] });
        }
        let tensor_count = u64::from_be_bytes(bytes[6..14].try_into().expect("8 bytes")) as usize;
        let actor_count = u64::from_be_bytes(bytes[14..22].try_into().expect("8 bytes")) as usize;

        // Walk the body, checking that the declared structure fits.
        let mut p = HEADER_LEN;
        let mut tensors: Vec<TensorObs> = Vec::with_capacity(tensor_count.min(1024));
        let mut previous_id: Option<u64> = None;
        for index in 0..tensor_count {
            let need = p + 65;
            if bytes.len() < need {
                return Err(DecodeError::ShortInput {
                    needed: need,
                    got: bytes.len(),
                });
            }
            let tensor_id = u64::from_be_bytes(bytes[p..p + 8].try_into().expect("8 bytes"));
            if let Some(prev) = previous_id {
                if tensor_id <= prev {
                    return Err(DecodeError::NonCanonicalOrder {
                        kind: OrderKind::TensorId,
                        index,
                    });
                }
            }
            previous_id = Some(tensor_id);
            let kind_mask = bytes[p + 8];
            let ts = HlcWord::from_raw(u64::from_be_bytes(
                bytes[p + 9..p + 17].try_into().expect("8 bytes"),
            ));
            let actor = u64::from_be_bytes(bytes[p + 17..p + 25].try_into().expect("8 bytes"));
            let mut digest = [0u8; 32];
            digest.copy_from_slice(&bytes[p + 25..p + 57]);
            let lane_count =
                u64::from_be_bytes(bytes[p + 57..p + 65].try_into().expect("8 bytes")) as usize;
            p += 65;

            let mut counts = ActorCounts::new();
            let mut previous_actor: Option<u64> = None;
            for lane_index in 0..lane_count {
                let need = p + 24;
                if bytes.len() < need {
                    return Err(DecodeError::ShortInput {
                        needed: need,
                        got: bytes.len(),
                    });
                }
                let lane_actor = u64::from_be_bytes(bytes[p..p + 8].try_into().expect("8 bytes"));
                if let Some(prev) = previous_actor {
                    if lane_actor <= prev {
                        return Err(DecodeError::NonCanonicalOrder {
                            kind: OrderKind::ActorId,
                            index: lane_index,
                        });
                    }
                }
                previous_actor = Some(lane_actor);
                let count = u64::from_be_bytes(bytes[p + 8..p + 16].try_into().expect("8 bytes"));
                let last_seen = HlcWord::from_raw(u64::from_be_bytes(
                    bytes[p + 16..p + 24].try_into().expect("8 bytes"),
                ));
                counts.lanes_insert(lane_actor, ActorLane::new(count, last_seen));
                p += 24;
            }

            tensors.push(TensorObs {
                tensor_id,
                digest_slot: LwwCell::new(ts, actor, digest),
                kind_slot: OrCell::new(kind_mask),
                edit_count: counts,
            });
        }

        let mut seen_actors = ActorCounts::new();
        let mut previous_actor: Option<u64> = None;
        for index in 0..actor_count {
            let need = p + 24;
            if bytes.len() < need {
                return Err(DecodeError::ShortInput {
                    needed: need,
                    got: bytes.len(),
                });
            }
            let actor = u64::from_be_bytes(bytes[p..p + 8].try_into().expect("8 bytes"));
            if let Some(prev) = previous_actor {
                if actor <= prev {
                    return Err(DecodeError::NonCanonicalOrder {
                        kind: OrderKind::ActorId,
                        index,
                    });
                }
            }
            previous_actor = Some(actor);
            let count = u64::from_be_bytes(bytes[p + 8..p + 16].try_into().expect("8 bytes"));
            let last_seen = HlcWord::from_raw(u64::from_be_bytes(
                bytes[p + 16..p + 24].try_into().expect("8 bytes"),
            ));
            seen_actors.lanes_insert(actor, ActorLane::new(count, last_seen));
            p += 24;
        }

        if bytes.len() != p {
            return Err(DecodeError::TrailingBytes {
                extra: bytes.len() - p,
            });
        }

        Ok(Self {
            tensors,
            seen_actors,
        })
    }
}
