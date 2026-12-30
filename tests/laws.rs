//! Property gates for `WeightState::join`.
//!
//! Fixed-seed SplitMix64, 5,000 rounds, five random operations per state.
//! Every round checks the four lattice laws at the **byte** level (the
//! canonical encoding of the two sides must be identical), the delta
//! discipline, and the three weight invariants:
//!
//! * **I1 — digest monotony.** The digest key of a tensor never goes
//!   backwards across a join: the joined `(ts, actor, digest)` key is at
//!   least the one it had before.
//! * **I2 — counts never shrink.** An actor's counter, in the state and in
//!   every tensor's edit counter, never decreases across a join.
//! * **I3 — delta idempotence.** The delta that completes a merge does not
//!   change the merged state when it is applied to it again.
//!
//! Any violation fails the suite; the counts are reported so a run leaves
//! evidence behind.

mod common;

use common::{digest_of, random_state, ts, SplitMix64};
use weight_lattice::{Delta, JoinSemilattice, WeightState};

/// The number of rounds in the harness.
const ROUNDS: usize = 5_000;

/// The number of random operations applied to each state.
const OPS: usize = 5;

/// Join two states into a fresh one.
fn joined(a: &WeightState, b: &WeightState) -> WeightState {
    let mut out = a.clone();
    out.join(b);
    out
}

/// The digest key of a tensor observation: `(ts, actor, digest)`.
fn digest_key(state: &WeightState, tensor_id: u64) -> Option<(u64, u64, [u8; 32])> {
    state.tensor(tensor_id).and_then(|t| {
        t.digest()
            .map(|d| (t.digest_slot.ts().raw(), t.digest_slot.actor(), d))
    })
}

#[test]
fn join_satisfies_the_lattice_laws_and_the_weight_invariants() {
    let mut rng = SplitMix64::new(0x7A11_5EED_0000_0001);

    let mut commutativity = 0usize;
    let mut associativity = 0usize;
    let mut idempotence = 0usize;
    let mut bottom_identity = 0usize;
    let mut delta_discipline = 0usize;
    let mut i1_digest_monotony = 0usize;
    let mut i2_counts_never_shrink = 0usize;
    let mut i3_delta_idempotence = 0usize;

    let empty = WeightState::new();

    for round in 0..ROUNDS {
        let a = random_state(&mut rng, OPS);
        let b = random_state(&mut rng, OPS);
        let c = random_state(&mut rng, OPS);

        // Commutativity: join(a, b) and join(b, a) are byte-identical.
        let ab = joined(&a, &b);
        let ba = joined(&b, &a);
        if ab.to_bytes() != ba.to_bytes() {
            commutativity += 1;
            eprintln!("commutativity violation at round {round}");
        }

        // Associativity: join(join(a, b), c) and join(a, join(b, c)) are
        // byte-identical.
        let left = joined(&ab, &c);
        let right = joined(&a, &joined(&b, &c));
        if left.to_bytes() != right.to_bytes() {
            associativity += 1;
            eprintln!("associativity violation at round {round}");
        }

        // Idempotence: join(a, a) is join(a, empty).
        let aa = joined(&a, &a);
        let ae = joined(&a, &empty);
        if aa.to_bytes() != ae.to_bytes() {
            idempotence += 1;
            eprintln!("idempotence violation at round {round}");
        }

        // Bottom identity: join(a, empty) is a, byte for byte.
        if ae.to_bytes() != a.to_bytes() {
            bottom_identity += 1;
            eprintln!("bottom identity violation at round {round}");
        }

        // Delta discipline: join(b, a.delta(b)) is join(b, a).
        let delta = a.delta(&b);
        let from_delta = joined(&b, &delta);
        if from_delta.to_bytes() != ba.to_bytes() {
            delta_discipline += 1;
            eprintln!("delta discipline violation at round {round}");
        }

        // I1: digest monotony. For every tensor the joined digest key is at
        // least the key it had before the join.
        for tensor in &a.tensors {
            let before = digest_key(&a, tensor.tensor_id);
            let after = digest_key(&ab, tensor.tensor_id);
            let grew = match (before, after) {
                (None, _) => true,
                (Some(_), None) => false,
                (Some(before), Some(after)) => after >= before,
            };
            if !grew {
                i1_digest_monotony += 1;
                eprintln!("digest monotony violation at round {round}");
            }
        }

        // I2: actor counts never shrink, in the state and per tensor.
        for (actor, lane) in a.seen_actors.iter() {
            if ab.seen_actors.count(actor) < lane.count {
                i2_counts_never_shrink += 1;
                eprintln!("actor count shrank at round {round}");
            }
        }
        for tensor in &a.tensors {
            for (actor, lane) in tensor.edit_count.iter() {
                let joined_count = ab
                    .tensor(tensor.tensor_id)
                    .map_or(0, |t| t.edit_count.count(actor));
                if joined_count < lane.count {
                    i2_counts_never_shrink += 1;
                    eprintln!("edit count shrank at round {round}");
                }
            }
        }

        // I3: delta idempotence. The delta that completes the merge leaves
        // the merged state unchanged when it is applied to it again, and it
        // completes the merge when it is applied to the weaker side.
        let merged = joined(&a, &b);
        let completing = merged.delta(&a);
        if joined(&a, &completing).to_bytes() != merged.to_bytes() {
            i3_delta_idempotence += 1;
            eprintln!("delta did not complete the merge at round {round}");
        }
        if joined(&merged, &completing).to_bytes() != merged.to_bytes() {
            i3_delta_idempotence += 1;
            eprintln!("delta was not idempotent at round {round}");
        }
        if !merged.delta(&merged).tensors.is_empty()
            || !merged.delta(&merged).seen_actors.is_empty()
        {
            i3_delta_idempotence += 1;
            eprintln!("delta against itself was not bottom at round {round}");
        }
    }

    eprintln!(
        "weight-lattice property gates: rounds={ROUNDS} ops_per_state={OPS} \
commutativity={commutativity} associativity={associativity} \
idempotence={idempotence} bottom_identity={bottom_identity} \
delta_discipline={delta_discipline} i1_digest_monotony={i1_digest_monotony} \
i2_counts_never_shrink={i2_counts_never_shrink} i3_delta_idempotence={i3_delta_idempotence}"
    );

    assert_eq!(commutativity, 0, "commutativity violations");
    assert_eq!(associativity, 0, "associativity violations");
    assert_eq!(idempotence, 0, "idempotence violations");
    assert_eq!(bottom_identity, 0, "bottom identity violations");
    assert_eq!(delta_discipline, 0, "delta discipline violations");
    assert_eq!(i1_digest_monotony, 0, "digest monotony violations");
    assert_eq!(i2_counts_never_shrink, 0, "actor count shrink violations");
    assert_eq!(i3_delta_idempotence, 0, "delta idempotence violations");
}

#[test]
fn cells_satisfy_their_own_laws() {
    let mut rng = SplitMix64::new(0xC0FF_EE00_1234_5678);

    let mut violations = 0usize;
    for _ in 0..2_000 {
        // OrCell.
        let a = weight_lattice::OrCell::new(rng.below(256) as u8);
        let b = weight_lattice::OrCell::new(rng.below(256) as u8);
        let mut ab = a;
        ab.join(&b);
        let mut ba = b;
        ba.join(&a);
        if ab != ba || ab.delta(&b).join_to(&b) != ab {
            violations += 1;
        }

        // MaxWord.
        let a = weight_lattice::MaxWord::from_words([
            rng.below(4),
            rng.below(4),
            rng.below(4),
            rng.below(4),
            rng.below(4),
        ]);
        let b = weight_lattice::MaxWord::from_words([
            rng.below(4),
            rng.below(4),
            rng.below(4),
            rng.below(4),
            rng.below(4),
        ]);
        let mut ab = a;
        ab.join(&b);
        let mut ba = b;
        ba.join(&a);
        if ab != ba {
            violations += 1;
        }

        // LwwCell.
        let a = weight_lattice::LwwCell::new(ts(&mut rng), 1 + rng.below(3), digest_of(0));
        let b = weight_lattice::LwwCell::new(ts(&mut rng), 1 + rng.below(3), digest_of(1));
        let mut ab = a;
        ab.join(&b);
        let mut ba = b;
        ba.join(&a);
        if ab != ba {
            violations += 1;
        }

        // HlcWord.
        let a = ts(&mut rng);
        let b = ts(&mut rng);
        let mut ab = a;
        ab.join(&b);
        let mut ba = b;
        ba.join(&a);
        if ab != ba {
            violations += 1;
        }

        // ActorCounts.
        let mut a = weight_lattice::ActorCounts::new();
        a.add(1 + rng.below(3), rng.below(64));
        a.note_seen(1 + rng.below(3), ts(&mut rng));
        let mut b = weight_lattice::ActorCounts::new();
        b.add(1 + rng.below(3), rng.below(64));
        b.note_seen(1 + rng.below(3), ts(&mut rng));
        let mut ab = a.clone();
        ab.join(&b);
        let mut ba = b.clone();
        ba.join(&a);
        if ab != ba {
            violations += 1;
        }
    }

    eprintln!("weight-lattice cell laws: rounds=2000 violations={violations}");
    assert_eq!(violations, 0, "cell law violations");
}

/// Helper trait used by the cell-law check.
trait JoinTo {
    fn join_to(&self, other: &Self) -> Self;
}

impl<T: JoinSemilattice + Clone> JoinTo for T {
    fn join_to(&self, other: &Self) -> Self {
        let mut out = self.clone();
        out.join(other);
        out
    }
}
