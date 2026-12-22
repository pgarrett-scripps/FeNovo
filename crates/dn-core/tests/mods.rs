//! Integration tests for `dn_core` — see also the crate's other tests/ files.

use dn_core::*;

#[test]
fn parses_targets() {
    assert_eq!(ModTarget::parse("C"), Some(ModTarget::Residue('C')));
    assert_eq!(ModTarget::parse("^"), Some(ModTarget::PeptideNTerm(None)));
    assert_eq!(ModTarget::parse("^Q"), Some(ModTarget::PeptideNTerm(Some('Q'))));
    assert_eq!(ModTarget::parse("$"), Some(ModTarget::PeptideCTerm(None)));
    assert_eq!(ModTarget::parse("["), Some(ModTarget::ProteinNTerm(None)));
    assert_eq!(ModTarget::parse("]K"), Some(ModTarget::ProteinCTerm(Some('K'))));
}

#[test]
fn terminal_shift_sums() {
    let cfg = ModConfig {
        static_mods: vec![ModSpec { target: ModTarget::PeptideNTerm(None), mass: 304.207 }],
        ..Default::default()
    };
    assert!((cfg.static_nterm_shift() - 304.207).abs() < 1e-9);
    assert_eq!(cfg.static_cterm_shift(), 0.0);
}
