//! Integration tests for `dn_core` — see also the crate's other tests/ files.

use dn_core::*;

#[test]
fn trypsin_counts_match_legacy_rule() {
    let e = EnzymeSpec::trypsin();
    // Ends in K, one internal R (not before P), one internal K-before-P (no cut).
    let res: Vec<char> = "RKPSAMK".chars().collect();
    // sites: R(0) internal -> next K != P -> counted; K(1) internal -> next P -> skip; K(6) terminal.
    let (term, internal) = e.cleavage_counts(&res);
    assert_eq!(term, 1);
    assert_eq!(internal, 1);
}

#[test]
fn trypsin_p_cleaves_before_proline() {
    // Trypsin/P has no P restriction: an internal K-before-P IS a missed cleavage.
    let e = EnzymeSpec::from_name("trypsin/p").unwrap();
    assert_eq!(e.restrict, None);
    let res: Vec<char> = "RKPSAMK".chars().collect();
    // R(0) internal counted; K(1)-before-P now ALSO counted (no restriction); K(6) terminal.
    let (term, internal) = e.cleavage_counts(&res);
    assert_eq!(term, 1);
    assert_eq!(internal, 2);
}

#[test]
fn nonspecific_via_empty_sites() {
    assert!(EnzymeSpec::from_sites("", CleavageSide::C, None).is_none());
    assert!(EnzymeSpec::from_name("nonspecific").is_none());
}

#[test]
fn asp_n_uses_nterminus() {
    let e = EnzymeSpec::asp_n();
    let res: Vec<char> = "DAADE".chars().collect();
    // terminal = first residue D is a site; internal D at index 3.
    let (term, internal) = e.cleavage_counts(&res);
    assert_eq!(term, 1);
    assert_eq!(internal, 1);
}
