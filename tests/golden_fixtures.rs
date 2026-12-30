//! Golden fixtures: pinned fingerprints of the canonical encoding.
//!
//! Each fixture builds a state, asserts its *semantics* (the join did what
//! the name says) and pins the fingerprint of its canonical bytes. A change
//! in the encoding, in the join order or in a cell's tiebreak moves the
//! fingerprint and fails the suite.
//!
//! The fingerprint is FNV-1a 64: a drift-detection checksum, not a security
//! primitive.

mod common;

use common::{digest_of, fingerprint};
use weight_lattice::{HlcWord, TensorKind, WeightState};

/// The pinned fingerprints, by fixture name.
const PINS: [(&str, &str); 10] = [
    ("fresh_join", "4db1204b654f1b97"),
    ("same_digest_dedup", "b46cc4b8bd244399"),
    ("cross_actor_same_ts_tiebreak", "71624e467c22c5d2"),
    ("counter_merge", "c343bcdf8136d688"),
    ("kind_presence", "212f0642dfc52b36"),
    (
        "ordering_stability_under_permuted_input",
        "80b4e060e66a4910",
    ),
    ("empty_state_identity", "48040662d12bd63a"),
    ("multi_tensor_union", "8c2d762dd589883c"),
    ("digest_monotony_frontier", "cf248d583dbf36ab"),
    ("delta_roundtrip", "d9a074d329c622bd"),
];

/// Every fixture, by name, in the order of [`PINS`].
fn fixtures() -> Vec<(&'static str, WeightState)> {
    let mut out: Vec<(&'static str, WeightState)> = Vec::new();

    // 1. Fresh join: two actors observe the same tensor; the fresher
    //    observation wins.
    {
        let mut a = WeightState::new();
        a.observe_kind(7, Some(TensorKind::F16));
        a.observe_digest(7, HlcWord::new(1_000, 0), 1, digest_of(1));
        a.record_edit(7, 1, 1, HlcWord::new(1_000, 0));
        let mut b = WeightState::new();
        b.observe_kind(7, Some(TensorKind::F16));
        b.observe_digest(7, HlcWord::new(2_000, 0), 2, digest_of(2));
        b.record_edit(7, 2, 1, HlcWord::new(2_000, 0));
        let mut joined = a.clone();
        joined.join(&b);
        assert_eq!(joined.tensor(7).unwrap().digest(), Some(digest_of(2)));
        assert_eq!(joined.tensor(7).unwrap().edit_count.count(1), 1);
        assert_eq!(joined.tensor(7).unwrap().edit_count.count(2), 1);
        out.push(("fresh_join", joined));
    }

    // 2. Same digest, same timestamp, different actors: the digest is
    //    unchanged and the actor tiebreak decides the key.
    {
        let mut a = WeightState::new();
        a.observe_digest(3, HlcWord::new(500, 0), 1, digest_of(9));
        let mut b = WeightState::new();
        b.observe_digest(3, HlcWord::new(500, 0), 2, digest_of(9));
        let mut joined = a.clone();
        joined.join(&b);
        assert_eq!(joined.tensor(3).unwrap().digest(), Some(digest_of(9)));
        assert_eq!(joined.tensor(3).unwrap().digest_slot.actor(), 2);
        out.push(("same_digest_dedup", joined));
    }

    // 3. Same timestamp, different digests, different actors: the larger
    //    actor id breaks the tie.
    {
        let mut a = WeightState::new();
        a.observe_digest(3, HlcWord::new(500, 0), 1, digest_of(1));
        let mut b = WeightState::new();
        b.observe_digest(3, HlcWord::new(500, 0), 2, digest_of(2));
        let mut joined = a.clone();
        joined.join(&b);
        assert_eq!(joined.tensor(3).unwrap().digest(), Some(digest_of(2)));
        assert_eq!(joined.tensor(3).unwrap().digest_slot.actor(), 2);
        out.push(("cross_actor_same_ts_tiebreak", joined));
    }

    // 4. Counter merge: per-actor lanes grow, they never sum across actors.
    {
        let mut a = WeightState::new();
        a.record_edit(1, 1, 3, HlcWord::new(10, 0));
        a.record_edit(1, 2, 5, HlcWord::new(10, 0));
        let mut b = WeightState::new();
        b.record_edit(1, 2, 2, HlcWord::new(20, 0));
        b.record_edit(1, 3, 7, HlcWord::new(20, 0));
        let mut joined = a.clone();
        joined.join(&b);
        let counts = &joined.tensor(1).unwrap().edit_count;
        assert_eq!(counts.count(1), 3);
        assert_eq!(counts.count(2), 5);
        assert_eq!(counts.count(3), 7);
        assert_eq!(counts.total(), 15);
        out.push(("counter_merge", joined));
    }

    // 5. Kind presence: presence bit plus every observed kind bit.
    {
        let mut a = WeightState::new();
        a.observe_kind(4, Some(TensorKind::F32));
        let mut b = WeightState::new();
        b.observe_kind(4, Some(TensorKind::I8));
        let mut joined = a.clone();
        joined.join(&b);
        let kinds: Vec<TensorKind> = joined.tensor(4).unwrap().observed_kinds().collect();
        assert_eq!(kinds, vec![TensorKind::F32, TensorKind::I8]);
        assert!(joined.tensor(4).unwrap().present());
        out.push(("kind_presence", joined));
    }

    // 6. Ordering stability: the same observations inserted in a different
    //    order encode to the same bytes.
    {
        let mut first = WeightState::new();
        first.observe_digest(1, HlcWord::new(10, 0), 1, digest_of(1));
        first.observe_digest(2, HlcWord::new(20, 0), 1, digest_of(2));
        first.observe_digest(3, HlcWord::new(30, 0), 2, digest_of(3));
        let mut second = WeightState::new();
        second.observe_digest(3, HlcWord::new(30, 0), 2, digest_of(3));
        second.observe_digest(1, HlcWord::new(10, 0), 1, digest_of(1));
        second.observe_digest(2, HlcWord::new(20, 0), 1, digest_of(2));
        assert_eq!(first.to_bytes(), second.to_bytes());
        out.push(("ordering_stability_under_permuted_input", first));
    }

    // 7. Empty-state identity: joining the empty state changes nothing.
    {
        let empty = WeightState::new();
        let mut with_empty = empty.clone();
        with_empty.join(&WeightState::new());
        assert_eq!(with_empty.to_bytes(), empty.to_bytes());
        out.push(("empty_state_identity", empty));
    }

    // 8. Multi-tensor union: disjoint tensor sets union, shared ones join.
    {
        let mut a = WeightState::new();
        a.observe_kind(1, Some(TensorKind::I32));
        a.observe_kind(3, Some(TensorKind::I32));
        let mut b = WeightState::new();
        b.observe_kind(2, Some(TensorKind::F64));
        b.observe_kind(3, Some(TensorKind::F64));
        let mut joined = a.clone();
        joined.join(&b);
        let ids: Vec<u64> = joined.tensors.iter().map(|t| t.tensor_id).collect();
        assert_eq!(ids, vec![1, 2, 3]);
        assert!(joined.tensor(3).unwrap().present());
        out.push(("multi_tensor_union", joined));
    }

    // 9. Digest monotony: a fresher digest survives a join with a staler one.
    {
        let mut a = WeightState::new();
        a.observe_digest(5, HlcWord::new(5_000, 0), 1, digest_of(4));
        let mut b = WeightState::new();
        b.observe_digest(5, HlcWord::new(100, 0), 2, digest_of(5));
        let mut joined = a.clone();
        joined.join(&b);
        assert_eq!(joined.tensor(5).unwrap().digest(), Some(digest_of(4)));
        assert_eq!(joined.tensor(5).unwrap().digest_slot.ts().millis(), 5_000);
        out.push(("digest_monotony_frontier", joined));
    }

    // 10. Delta roundtrip: the delta that completes the merge reproduces
    //     the merged bytes exactly.
    {
        let mut a = WeightState::new();
        a.observe_digest(9, HlcWord::new(100, 0), 1, digest_of(6));
        let mut b = WeightState::new();
        b.observe_digest(9, HlcWord::new(200, 0), 2, digest_of(7));
        b.record_edit(9, 2, 4, HlcWord::new(200, 0));
        let mut merged = a.clone();
        merged.join(&b);
        let delta = merged.delta(&a);
        let mut completed = a.clone();
        completed.join(&delta);
        assert_eq!(completed.to_bytes(), merged.to_bytes());
        out.push(("delta_roundtrip", merged));
    }

    out
}

#[test]
fn golden_fixtures_are_pinned() {
    let fixtures = fixtures();
    assert_eq!(fixtures.len(), PINS.len());
    let mut moved = Vec::new();
    for ((name, state), (pin_name, pin)) in fixtures.iter().zip(PINS.iter()) {
        assert_eq!(name, pin_name, "fixture order drifted");
        let got = fingerprint(state);
        if &got != pin {
            moved.push(format!("{name}: {got} (pinned {pin})"));
        }
    }
    assert!(moved.is_empty(), "golden fixtures moved: {moved:?}");
}

#[test]
fn golden_fixture_fingerprints_are_stable() {
    // Re-encoding a fixture must reproduce the same bytes.
    for (name, state) in fixtures() {
        let once = state.to_bytes();
        let twice = WeightState::from_bytes(&once)
            .expect("roundtrip")
            .to_bytes();
        assert_eq!(once, twice, "fixture {name} is not byte-stable");
    }
}
