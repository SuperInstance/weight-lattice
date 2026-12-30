# RESULTS — weight-lattice 0.1.0 (task wlt-08)

**Date:** 2026-12-30 AKST. **Lane:** weightloom, builder subagent.
**Spec:** `weightloom/CRATE-MAP.md` C8 + task brief. Prior art read for
*pattern*: `bare-lattice/prototype/src/cell.rs` (join cells, delta
discipline) and the weightloom-side conventions in
`weightloom/crates/tensor-region-merge` and `weightloom/crates/weight-journal`.
The cell patterns are re-implemented; no code was copied, and the crate has
zero dependencies.

## Evidence labels

| Label | Meaning |
|---|---|
| [measured] | Produced by this crate's test suite or a gate run in this workspace, on the toolchains named below |
| [proved: path] | Read directly in a cited workspace file |
| [unverified] | Not checkable here |

## Measured counts

All numbers below are [measured] from `cargo test` runs in this workspace
unless noted. PRNG: fixed-seed SplitMix64 (seed pinned in
`tests/laws.rs`), so the runs reproduce bit-for-bit across debug and
release.

### Property gates (the release blockers)

| Law / invariant | Rounds | Ops per state | Violations |
|---|---|---|---|
| Commutativity (byte-identical canonical encodings) | 5,000 | 5 | 0 |
| Associativity (byte-identical) | 5,000 | 5 | 0 |
| Idempotence (byte-identical) | 5,000 | 5 | 0 |
| Bottom identity (`join(a, empty) == a`, byte-identical) | 5,000 | 5 | 0 |
| Delta discipline (`join(b, a.delta(b)) == join(b, a)`) | 5,000 | 5 | 0 |
| **I1** digest monotony (joined digest key never goes backwards) | 5,000 | 5 | 0 |
| **I2** actor counts never shrink (state lanes and per-tensor lanes) | 5,000 | 5 | 0 |
| **I3** delta idempotence (delta completes the merge, then changes nothing) | 5,000 | 5 | 0 |
| Cell-level laws (OrCell, MaxWord, LwwCell, HlcWord, ActorCounts) | 2,000 | — | 0 |

The same counts were produced in the debug and the release run.

### Golden fixtures

10 fixtures, each pinned by the FNV-1a 64 fingerprint of its canonical
bytes, and each asserting the semantics its name claims [measured]:

| Fixture | Pinned fingerprint |
|---|---|
| `fresh_join` | `4db1204b654f1b97` |
| `same_digest_dedup` | `b46cc4b8bd244399` |
| `cross_actor_same_ts_tiebreak` | `71624e467c22c5d2` |
| `counter_merge` | `c343bcdf8136d688` |
| `kind_presence` | `212f0642dfc52b36` |
| `ordering_stability_under_permuted_input` | `80b4e060e66a4910` |
| `empty_state_identity` | `48040662d12bd63a` |
| `multi_tensor_union` | `8c2d762dd589883c` |
| `digest_monotony_frontier` | `cf248d583dbf36ab` |
| `delta_roundtrip` | `d9a074d329c622bd` |

The fingerprint is a drift-detection checksum, not a security primitive.

### Malformed-decode rejection table

12 vectors, each a canonical encoding with exactly one defect, each with
the error the decoder must return [measured]: empty input, truncated
header, bad magic, bad version, non-zero reserved flags, truncated body,
trailing bytes, a tensor count larger than the body, a duplicate tensor id,
tensor ids out of order, a duplicate lane actor, a duplicate actor in the
actor table. **0 failures** — every vector was rejected with the expected
typed error.

### Test suite

| Suite | Tests | Result |
|---|---|---|
| `tests/laws.rs` (property gates + cell laws) | 2 | pass |
| `tests/golden_fixtures.rs` (pins + byte stability) | 2 | pass |
| `tests/decode_table.rs` (rejection table + well-formed inputs) | 2 | pass |
| `tests/semantics.rs` (documented ordering rules) | 7 | pass |
| doc test (`src/lib.rs`) | 1 | pass |

## Gates

| Gate | Command | Result |
|---|---|---|
| Tests, debug | `cargo test` | pass [measured] |
| Tests, release | `cargo test --release` | pass [measured] |
| Lint | `cargo clippy --all-targets -- -D warnings` | clean [measured] |
| Format | `cargo fmt --all -- --check` | clean [measured] |
| Docs | `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps` | clean [measured] |
| Package | `cargo package` | 17 files, 106.1 KiB (29.6 KiB compressed); verification build ok [measured] |
| no_std core | `cargo build --no-default-features` | ok [measured] |
| Embedded target | `cargo build --no-default-features --target thumbv7em-none-eabihf` | ok, stable toolchain [measured] |
| MSRV | `cargo +1.70.0 build` and `cargo +1.70.0 test` | ok [measured] |

Toolchains used: stable `rustc 1.99.1`, MSRV `rustc 1.70.0`. The
`Cargo.lock` was moved aside for the 1.70.0 run — stable cargo writes lock
format v4, which cargo 1.70 cannot read — and cargo 1.70.0 regenerated it
in format v3, which is the format committed here.

## Name availability

The crates.io sparse index entry for `weight-lattice` returned **404**
[measured: `https://index.crates.io/we/ig/weight-lattice`, 2026-12-30],
while a control query for the already-published sibling
`tensor-region-merge` returned **200** with its version record — so the
404 is a real "not taken", not a blocked request. The crates.io web API
answers 403 to this environment, so the sparse index was used instead. The
repository URL `https://github.com/SuperInstance/weight-lattice` also
answers 404, as expected for a repository that does not exist yet.

**Nothing was published.** Publication is a user-gated decision.

## Limits, stated honestly

- **No delete.** A tensor absent from one state and present in another joins
  to *present*. The lattice has no tombstone, so an observed tensor cannot
  be un-observed. Tombstone semantics are deferred past 0.1.0.
- **MSRV-cross caveat.** The embedded target was built on the **stable**
  toolchain only. The 1.70.0 toolchain in this workspace has only
  `x86_64-unknown-linux-gnu` installed, so the 1.70.0 cross build cannot
  be verified here (`E0463: can't find crate for core`); installing
  `thumbv7em-none-eabihf` for 1.70.0 needs network access. The MSRV
  claim is therefore verified on the host target only [unverified for the
  cross target].
- **No transport.** The crate models and encodes state; it does not move it
  over a wire, retry, or authenticate a peer.
- **Digests are opaque.** The crate compares digests for order and
  equality; it never hashes and never interprets them. Two engines that
  compute digests over different bytes will not agree, and nothing here
  detects that.
- **HLC has no epoch.** The 44-bit millisecond field wraps after about 557
  years of continuous physical time; the type reads no clock and the caller
  owns the physical clock.
- **Actor lanes are owner-written.** `ActorCounts` joins lanes by
  maximum, so two engines that both increment the *same* actor's lane
  converge on the larger count, not the sum. The crate documents the
  convention but cannot enforce it.
- **One embedded target.** Only `thumbv7em-none-eabihf` was built; other
  cross targets [unverified].
