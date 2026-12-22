//! Integration tests for `dn_core` — see also the crate's other tests/ files.

use dn_core::*;
use dn_core::mods::{ModSpec, ModTarget};

#[test]
fn static_mod_shifts_in_place() {
    let cfg = ModConfig {
        static_mods: vec![ModSpec { target: ModTarget::Residue('C'), mass: 57.021_464 }],
        ..Default::default()
    };
    let a = Alphabet::from_mods(&cfg);
    let c = a.base_residue('C').unwrap();
    assert!((c.mass - (103.009_184_785 + 57.021_464)).abs() < 1e-5);
    // No extra C entry was added.
    assert_eq!(a.residues.iter().filter(|r| r.base == 'C').count(), 1);
}

#[test]
fn variable_mod_adds_entry() {
    let cfg = ModConfig {
        variable_mods: vec![ModSpec { target: ModTarget::Residue('M'), mass: 15.994_915 }],
        ..Default::default()
    };
    let a = Alphabet::from_mods(&cfg);
    let m_entries: Vec<_> = a.residues.iter().filter(|r| r.base == 'M').collect();
    assert_eq!(m_entries.len(), 2);
    assert!(m_entries.iter().any(|r| r.modification.is_some() && r.symbol.contains("15.99")));
}
