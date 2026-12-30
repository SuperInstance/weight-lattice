//! Documented semantics of the cells, checked directly.
//!
//! Each test here pins a rule the crate documents in its API docs: the
//! lexicographic order of a [`MaxWord`], the bit layout of an
//! [`HlcWord`], the tiebreak order of an [`LwwCell`], the saturation of
//! an [`ActorCounts`] lane, and the "absent joins to present" rule that
//! replaces a delete in 0.1.0.

use weight_lattice::{
    ActorCounts, Delta, HlcWord, JoinSemilattice, LwwCell, MaxWord, OrCell, TensorKind, WeightState,
};

#[test]
fn or_cell_joins_by_or_and_never_clears_a_bit() {
    let mut cell = OrCell::new(OrCell::PRESENT);
    assert!(cell.join_changed(&OrCell::new(0b0000_0010)));
    assert_eq!(cell.get(), 0b0000_0011);
    assert!(!cell.join_changed(&OrCell::new(0b0000_0010)));
    assert_eq!(cell.delta(&OrCell::new(0b0000_0011)).get(), 0);
}

#[test]
fn max_word_is_lexicographic_and_never_component_wise() {
    let mut high = MaxWord::from_words([5, 0, 0, 0, 0]);
    let low = MaxWord::from_words([4, 9, 9, 9, 9]);
    // Word 0 dominates: [5, 0, ...] is the greater word.
    assert!(high > low);
    high.join(&low);
    assert_eq!(high, MaxWord::from_words([5, 0, 0, 0, 0]));
    // The join takes the greater *word*, it does not mix the lanes.
    let mut other = MaxWord::from_words([4, 9, 9, 9, 9]);
    other.join(&MaxWord::from_words([5, 1, 0, 0, 0]));
    assert_eq!(other, MaxWord::from_words([5, 1, 0, 0, 0]));
}

#[test]
fn hlc_word_packs_millis_and_counter_and_wraps_honestly() {
    let word = HlcWord::new(1_234, 7);
    assert_eq!(word.millis(), 1_234);
    assert_eq!(word.counter(), 7);
    assert_eq!(word.raw(), (1_234u64 << 20) | 7);
    // The counter is 20 bits and the millisecond field is 44 bits.
    assert_eq!(HlcWord::MAX_MILLIS, u64::MAX >> 20);
    assert_eq!(HlcWord::COUNTER_MAX, (1 << 20) - 1);
    // Excess bits are masked, not carried.
    assert_eq!(HlcWord::new(1, 1 << 20).counter(), 0);
    // The counter carries into the millisecond field.
    let mut word = HlcWord::new(5, HlcWord::COUNTER_MAX);
    word.tick();
    assert_eq!(word.millis(), 6);
    assert_eq!(word.counter(), 0);
    // The millisecond field wraps rather than growing past 44 bits.
    let mut word = HlcWord::new(HlcWord::MAX_MILLIS, HlcWord::COUNTER_MAX);
    word.tick();
    assert_eq!(word.millis(), 0);
    assert_eq!(word.counter(), 0);
}

#[test]
fn lww_cell_breaks_ties_by_actor_then_value() {
    let mut cell = LwwCell::new(HlcWord::new(10, 0), 1, [1u8; 32]);
    // Same timestamp, higher actor wins.
    cell.join(&LwwCell::new(HlcWord::new(10, 0), 2, [2u8; 32]));
    assert_eq!(cell.actor(), 2);
    assert_eq!(cell.value(), &[2u8; 32]);
    // Same timestamp and actor, greater digest wins.
    cell.join(&LwwCell::new(HlcWord::new(10, 0), 2, [3u8; 32]));
    assert_eq!(cell.value(), &[3u8; 32]);
    // An older timestamp never wins, whatever the actor.
    cell.join(&LwwCell::new(HlcWord::new(9, 0), 99, [4u8; 32]));
    assert_eq!(cell.value(), &[3u8; 32]);
    assert_eq!(cell.actor(), 2);
}

#[test]
fn actor_counts_saturate_and_join_by_maximum() {
    let mut counts = ActorCounts::new();
    counts.add(1, u64::MAX);
    counts.add(1, 5);
    assert_eq!(counts.count(1), u64::MAX);
    let mut other = ActorCounts::new();
    other.add(1, 3);
    other.add(2, 7);
    counts.join(&other);
    assert_eq!(counts.count(1), u64::MAX);
    assert_eq!(counts.count(2), 7);
    assert_eq!(counts.total(), u64::MAX);
}

#[test]
fn an_absent_tensor_joins_to_present_and_is_never_removed() {
    let mut absent = WeightState::new();
    let mut present = WeightState::new();
    present.observe_kind(5, Some(TensorKind::F32));
    assert!(!matches!(absent.tensor(5), Some(t) if t.present()));

    absent.join(&present);
    assert!(absent.tensor(5).unwrap().present());

    // A join never removes a tensor that was known.
    let mut later = absent.clone();
    later.join(&WeightState::new());
    assert!(later.tensor(5).unwrap().present());
    assert_eq!(later.tensors.len(), 1);
}

#[test]
fn the_encoding_is_canonical_and_round_trips() {
    let mut state = WeightState::new();
    state.observe_kind(2, Some(TensorKind::BF16));
    state.observe_digest(2, HlcWord::new(3, 0), 1, [7u8; 32]);
    state.record_edit(2, 1, 4, HlcWord::new(3, 0));
    state.note_seen(1, HlcWord::new(3, 0));

    let bytes = state.to_bytes();
    let decoded = WeightState::from_bytes(&bytes).expect("valid encoding");
    assert_eq!(decoded, state);
    assert_eq!(decoded.to_bytes(), bytes);

    // The magic and the version are the ones the crate documents.
    assert_eq!(&bytes[..4], b"WLAT");
    assert_eq!(bytes[4], 1);
    assert_eq!(bytes[5], 0);
}
