# weight-lattice

Converge concurrent observations of weight state without a coordinator.

Two engines are watching the same live-edited weight artifact. One of them
sees tensor 7 with digest `0xAA..`, the other sees tensor 7 with digest
`0xBB..`; one of them has seen actor 4, the other has not; one of them
counted three edits, the other counted five. Neither engine is wrong, and
neither needs to stop and ask the other.

`weight-lattice` models that partial view as a **product lattice**: a join
that is idempotent, commutative and associative, so the two partial views
merge into one and the result does not depend on which view arrived first.
There is no coordinator, no lock, no round trip and no "who wins" question
to ask.

- Zero external dependencies. `#![forbid(unsafe_code)]`.
- `no_std` core (with `alloc` for the `Vec`/`BTreeMap` state). The
  default `std` feature only adds `std::error::Error` impls; build with
  `--no-default-features` for the bare core.
- Digests are opaque: the crate compares digests, it never hashes or
  interprets them.
- MSRV: 1.70 (verified; see `RESULTS.md`).

## What is in the box

| Module | What it does |
|---|---|
| `cell` | `OrCell`, `MaxWord`, `HlcWord`, `LwwCell<T>`, `ActorCounts` — the join cells |
| `state` | `WeightState`, `TensorObs`, `TensorKind` — the observable state and its join |
| `encoding` | the canonical `WLAT`/v1 byte format and a typed `DecodeError` |

## The state, field by field

A `WeightState` holds one `TensorObs` per tensor id, plus the actors that
have been seen. Each observation carries four lattice cells:

| Field | Cell | Join rule | What it models |
|---|---|---|---|
| `digest_slot` | `LwwCell<[u8; 32]>` | the greatest `(ts, actor, digest)` wins | the content of the tensor at the moment it was looked at |
| `kind_slot` | `OrCell` | bitwise OR: presence bit plus one bit per observed kind | that the tensor exists, and what kind it is |
| `edit_count` | `ActorCounts` | per-actor maximum, saturating | how many edits each actor reported for this tensor |
| `seen_actors` | `ActorCounts` | per-actor maximum, saturating | which actors exist, and when each was last seen |

The state-level join is a **union over tensor ids** with a field-wise join
inside each tensor: a tensor only one side knows about joins in as-is, a
tensor both sides know about joins field by field.

### The ordering rules, precisely

- **`LwwCell`** is ordered by `(ts, actor, value)`, compared
  lexicographically. The timestamp decides first, the actor id breaks a
  timestamp tie, and the value breaks a tie between two observations that
  share a timestamp *and* an actor. The value takes part in the key so that
  the key is a **total** order: without it, two observations with the same
  `(ts, actor)` and different values would not join commutatively, and the
  merge would depend on arrival order. The winning payload is kept as-is.
- **`MaxWord`** is compared **lexicographically**: word 0 first, then word
  1, and the first differing word decides. The join takes the greater
  *whole* word, never a component-wise maximum. `TensorObs::order_key()`
  packs it as `tensor_id | timestamp | actor | digest-prefix` (the first 16
  bytes of the digest, big-endian).
- **`HlcWord`** packs a 44-bit millisecond field above a 20-bit
  intra-millisecond counter: `raw = (millis << 20) | counter`. The
  millisecond field wraps after about 557 years of continuous physical time
  and the counter carries into it after 1,048,576 ticks. The type never
  reads a clock: the caller owns the physical clock. Because the counter
  sits below the millisecond field, the numeric maximum of two words equals
  the lexicographic maximum of their `(millis, counter)` pairs.
- **`ActorCounts`** is a grow-only counter per actor. Only the owner of a
  lane is meant to increment it, and a join takes the **maximum** of the
  two lane values, never their sum — so a count never shrinks, and two
  engines that both counted the same thing converge on one number. Lanes
  saturate at `u64::MAX`; they never wrap.

## Quick start

```rust
use weight_lattice::{HlcWord, TensorKind, WeightState};

let mut a = WeightState::new();
a.observe_kind(7, Some(TensorKind::F16));
a.observe_digest(7, HlcWord::new(1_000, 0), 1, [0xAA; 32]);
a.record_edit(7, 1, 2, HlcWord::new(1_000, 0));
a.note_seen(1, HlcWord::new(1_000, 0));

let mut b = WeightState::new();
b.observe_kind(7, Some(TensorKind::F16));
b.observe_digest(7, HlcWord::new(2_000, 0), 2, [0xBB; 32]);
b.record_edit(7, 2, 3, HlcWord::new(2_000, 0));

// The fresher digest wins; the edit counters stay per actor.
let mut joined = a.clone();
joined.join(&b);
assert_eq!(joined.tensor(7).unwrap().digest(), Some([0xBB; 32]));
assert_eq!(joined.tensor(7).unwrap().edit_count.count(1), 2);
assert_eq!(joined.tensor(7).unwrap().edit_count.count(2), 3);

// The merge is order-independent, and the encoding round-trips.
let mut other = b.clone();
other.join(&a);
assert_eq!(joined.to_bytes(), other.to_bytes());
assert_eq!(WeightState::from_bytes(&joined.to_bytes()).unwrap(), joined);
```

## The guarantees

The state join is a join-semilattice over the union of the observations it
is given. Every rule is computed over that union, so:

- **Commutative** — `join(a, b)` and `join(b, a)` give byte-identical
  states.
- **Associative** — `join(join(a, b), c)` and `join(a, join(b, c))` give
  byte-identical states.
- **Idempotent** — `join(a, a)` equals `join(a, empty)`.
- **Bottom identity** — `join(a, empty)` equals `a`, byte for byte.
- **Delta discipline** — `join(b, a.delta(b))` equals `join(b, a)`, so a
  peer can be sent only what it lacks.

Three weight invariants hold across every join:

- **I1 — digest monotony.** The digest key of a tensor never goes backwards
  across a join: the joined `(ts, actor, digest)` key is at least the one
  the tensor had before.
- **I2 — counts never shrink.** An actor's counter, in the state and in every
  tensor's edit counter, never decreases across a join.
- **I3 — delta idempotence.** The delta that completes a merge does not
  change the merged state when it is applied to it again.

The property harness in `tests/` checks all of them over 5,000 fixed-seed
random rounds; `RESULTS.md` has the counts.

## The encoding

`WLAT` version 1 is a canonical byte format: magic `WLAT`, version 1, a
reserved flags byte, the tensor and actor counts, then the tensors in
ascending tensor id, their per-actor lanes in ascending actor id, and the
actors in ascending actor id. Every integer is big-endian.

One state has exactly one byte string, the same state encodes to the same
bytes in debug and in release, and `decode(encode(state)) == state`. A
malformed input is rejected with a typed error: `BadMagic`, `BadVersion`,
`BadFlags`, `ShortInput`, `TrailingBytes` or `NonCanonicalOrder`.

## Limits of 0.1.0

- **There is no delete.** A tensor that is absent from one state and present
  in another joins to *present*; the lattice has no tombstone, so a tensor
  that has been observed cannot be un-observed. Tombstone semantics are
  deferred to a later version.
- **The digest is opaque.** The crate compares digests for order and
  equality; it never hashes and never interprets them.
- **No epoch.** `HlcWord` wraps its millisecond field after about 557
  years and carries no epoch of its own; a caller that must outlive that
  wrap owns an epoch of its own.
- **Cross-target coverage.** The embedded target was built on the stable
  toolchain only; see `RESULTS.md` for the MSRV caveat.

## Relationship to `tensor-region-merge`

Both crates are ours, in the same weightloom lane, and they cover the two
halves of a concurrent edit from opposite ends:

- `tensor-region-merge` merges **edit descriptions** — three-way, over a
  tensor's byte space, and it *reports* conflicts instead of resolving them.
- `weight-lattice` merges **observations of state** — what each engine
  thinks the artifact currently is — and resolves them into one convergent
  view without picking a winner.

They compose: the merge tells you which regions disagree, and the lattice
tells you what two engines agree the artifact looks like once they have
exchanged what they saw.

## Relationship to `bare-lattice`

The cell patterns here — the OR cell, the lexicographic max word, the
last-writer-wins register, the grow-only per-actor counter, the hybrid
logical clock, and the `join` / `join_changed` / `delta` discipline —
follow the discipline of the `bare-lattice` prototype in this research
area.

This crate does **not** depend on `bare-lattice`: it is zero-dependency
and `no_std`, and the cells it needs are small enough to own. That is a
deliberate coupling decision for 0.1.0 — pattern reuse now, an upstream
merge proposal (making these cells the ones `bare-lattice` publishes)
later, once the shape has survived contact with real weight tooling.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
