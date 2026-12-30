//! The malformed-input rejection table.
//!
//! Every vector below is a canonical encoding with exactly one thing wrong
//! with it, plus the error the decoder must return. A decoder that accepts
//! any of these, or rejects one with a different error, fails the suite.

mod common;

use common::digest_of;
use weight_lattice::{DecodeError, HlcWord, OrderKind, TensorKind, WeightState};

/// A state with two tensors, two lanes on one of them and two actors.
fn sample_state() -> WeightState {
    let mut state = WeightState::new();
    state.observe_kind(1, Some(TensorKind::F16));
    state.observe_digest(1, HlcWord::new(100, 0), 1, digest_of(1));
    state.record_edit(1, 1, 3, HlcWord::new(100, 0));
    state.record_edit(1, 2, 4, HlcWord::new(100, 0));
    state.observe_kind(2, Some(TensorKind::I32));
    state.observe_digest(2, HlcWord::new(200, 0), 2, digest_of(2));
    state.record_edit(2, 1, 5, HlcWord::new(200, 0));
    state.note_seen(1, HlcWord::new(300, 0));
    state.note_seen(2, HlcWord::new(300, 0));
    state
}

#[test]
fn malformed_inputs_are_rejected() {
    let valid = sample_state().to_bytes();

    // Byte offsets in the canonical encoding.
    const TENSOR_1_ID: usize = 22 + 65 + 24 * 2;
    const LANE_1_ACTOR: usize = 22 + 65 + 24;
    const ACTOR_0: usize = 22 + 2 * 65 + 24 * 2 + 24;

    let mut dup_tensor = valid.clone();
    dup_tensor[TENSOR_1_ID..TENSOR_1_ID + 8].copy_from_slice(&1u64.to_be_bytes());

    let mut reversed_tensors = valid.clone();
    reversed_tensors[TENSOR_1_ID..TENSOR_1_ID + 8].copy_from_slice(&0u64.to_be_bytes());

    let mut dup_lane_actor = valid.clone();
    dup_lane_actor[LANE_1_ACTOR..LANE_1_ACTOR + 8].copy_from_slice(&1u64.to_be_bytes());

    let mut dup_actor = valid.clone();
    dup_actor[ACTOR_0 + 24..ACTOR_0 + 32].copy_from_slice(&1u64.to_be_bytes());

    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';

    let mut bad_version = valid.clone();
    bad_version[4] = 2;

    let mut bad_flags = valid.clone();
    bad_flags[5] = 7;

    let mut truncated_body = valid.clone();
    truncated_body.truncate(valid.len() - 10);

    let mut trailing = valid.clone();
    trailing.extend_from_slice(&[0u8; 3]);

    let mut lying_count = valid.clone();
    lying_count[6..14].copy_from_slice(&99u64.to_be_bytes());

    let cases: Vec<(&str, Vec<u8>, DecodeError)> = vec![
        (
            "empty input",
            Vec::new(),
            DecodeError::ShortInput { needed: 22, got: 0 },
        ),
        (
            "truncated header",
            valid[..21].to_vec(),
            DecodeError::ShortInput {
                needed: 22,
                got: 21,
            },
        ),
        ("bad magic", bad_magic, DecodeError::BadMagic),
        ("bad version", bad_version, DecodeError::BadVersion),
        ("bad flags", bad_flags, DecodeError::BadFlags { got: 7 }),
        (
            "truncated body",
            truncated_body,
            DecodeError::ShortInput {
                needed: valid.len(),
                got: valid.len() - 10,
            },
        ),
        (
            "trailing bytes",
            trailing,
            DecodeError::TrailingBytes { extra: 3 },
        ),
        (
            "tensor count larger than the body",
            lying_count,
            DecodeError::ShortInput {
                needed: 224 + 65,
                got: valid.len(),
            },
        ),
        (
            "duplicate tensor id",
            dup_tensor,
            DecodeError::NonCanonicalOrder {
                kind: OrderKind::TensorId,
                index: 1,
            },
        ),
        (
            "tensor ids out of order",
            reversed_tensors,
            DecodeError::NonCanonicalOrder {
                kind: OrderKind::TensorId,
                index: 1,
            },
        ),
        (
            "duplicate lane actor",
            dup_lane_actor,
            DecodeError::NonCanonicalOrder {
                kind: OrderKind::ActorId,
                index: 1,
            },
        ),
        (
            "duplicate actor in the actor table",
            dup_actor,
            DecodeError::NonCanonicalOrder {
                kind: OrderKind::ActorId,
                index: 1,
            },
        ),
    ];

    let mut failures = Vec::new();
    for (name, bytes, expected) in &cases {
        match WeightState::from_bytes(bytes) {
            Ok(_) => failures.push(format!("{name}: accepted a malformed input")),
            Err(got) => {
                if got != *expected {
                    failures.push(format!("{name}: expected {expected:?}, got {got:?}"));
                }
            }
        }
    }

    eprintln!(
        "weight-lattice decode rejection table: vectors={} failures={}",
        cases.len(),
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "decode rejection table failures: {failures:?}"
    );
    assert!(
        cases.len() >= 8,
        "the rejection table needs at least eight vectors"
    );
}

#[test]
fn well_formed_inputs_decode() {
    let state = sample_state();
    let bytes = state.to_bytes();
    let decoded = WeightState::from_bytes(&bytes).expect("valid encoding");
    assert_eq!(decoded, state);
    assert_eq!(decoded.to_bytes(), bytes);

    let empty = WeightState::new();
    assert_eq!(
        WeightState::from_bytes(&empty.to_bytes()).expect("empty state"),
        empty
    );
}
