# Changelog

All notable changes to this project will be documented in this file.

## 0.1.0 — 2026-12-30

### Added

- `cell`: the join cells the state is built from.
  - `OrCell` — bitwise-OR cell over one byte; the presence cell.
  - `MaxWord` — a five-lane word compared **lexicographically**, joined as
    a whole word (never component-wise); the `version | actor |
    digest-prefix` ordering primitive.
  - `HlcWord` — hybrid logical clock in one 64-bit word
    (`millis << 20 | counter`, 44-bit millisecond field, 20-bit counter),
    with the wrap behaviour documented.
  - `LwwCell<T>` — last-writer-wins register ordered by
    `(ts, actor, value)`, the value kept.
  - `ActorCounts` — grow-only per-actor counters and last-seen words;
    saturating adds, maximum joins.
- `state`: `WeightState` (a `Vec<TensorObs>` plus `ActorCounts`),
  `TensorObs` (`tensor_id`, `digest_slot`, `kind_slot`,
  `edit_count`) and `TensorKind` (seven kind classes with one bit each).
  The join is a union over tensor ids with a field-wise join inside each
  tensor; `join`, `join_changed` and `delta` are provided.
- `encoding`: the canonical `WLAT`/v1 byte format — magic, version, a
  reserved flags byte, big-endian fields, tensors and actors in ascending id
  order — with a typed `DecodeError` (`BadMagic`, `BadVersion`,
  `BadFlags`, `ShortInput`, `TrailingBytes`, `NonCanonicalOrder`).
- Test suite: a 5,000-round fixed-seed property harness over the four
  lattice laws, the delta discipline and the three weight invariants (I1
  digest monotony, I2 counts never shrink, I3 delta idempotence); ten pinned
  golden fixtures; a twelve-vector malformed-decode rejection table; and
  direct checks of every documented ordering rule.

### Notes

- MSRV 1.70, verified on installed toolchains (see `RESULTS.md`).
- Zero dependencies; `#![forbid(unsafe_code)]`; the core is `no_std` plus
  `alloc`.
- No delete: a tensor absent from one state and present in another joins to
  present. Tombstone semantics are deferred.
- The crate does not depend on `bare-lattice`; the cell patterns follow its
  discipline. See the README for the coupling decision.
