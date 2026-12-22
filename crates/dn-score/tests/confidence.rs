//! Integration tests for `dn_score` — see also the crate's other tests/ files.

use dn_score::*;

#[test]
fn confidence_is_monotonic_in_margin() {
    let low = confidence(10.0, Some(9.5), 8);
    let high = confidence(10.0, Some(2.0), 8);
    assert!(high > low);
    assert!((0.0..=1.0).contains(&high));
}

#[test]
fn confidence_zero_for_empty() {
    assert_eq!(confidence(5.0, None, 0), 0.0);
}
