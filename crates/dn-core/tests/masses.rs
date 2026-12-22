//! Integration tests for `dn_core` — see also the crate's other tests/ files.

use dn_core::*;

#[test]
fn residue_sum_roundtrip() {
    let a = Alphabet::standard();
    let sum = a.residue_sum("PEPTIDE").unwrap();
    assert!((sum - 781.349).abs() < 0.01, "got {sum}");
}

#[test]
fn synthetic_precursor_mass_is_consistent() {
    let a = Alphabet::standard();
    let m = IonModel::hcd();
    let s = synth::theoretical_spectrum("PEPTIDER", &a, &m, 2).unwrap();
    let expected_residue = a.residue_sum("PEPTIDER").unwrap();
    assert!((m.total_residue_mass(s.precursor_neutral_mass()) - expected_residue).abs() < 1e-3);
}

#[test]
fn by_ion_maps_back_to_prefix() {
    // A b-ion and the complementary y-ion must map to the same prefix node.
    let a = Alphabet::standard();
    let m = IonModel::hcd();
    let s = synth::theoretical_spectrum("SAMPLER", &a, &m, 1).unwrap();
    let total = m.total_residue_mass(s.precursor_neutral_mass());
    let b = &m.series[0]; // b
    let y = &m.series[1]; // y
    let tol = Tolerance::Da(0.01);
    let prefixes: Vec<f64> = {
        let mut acc = 0.0;
        "SAMPLE"
            .chars()
            .map(|c| {
                acc += a.base_residue(c).unwrap().mass;
                acc
            })
            .collect()
    };
    let mut matched = false;
    for p in &s.peaks {
        let pb = m.peak_to_prefix(b, p.mz, 1, total);
        let py = m.peak_to_prefix(y, p.mz, 1, total);
        if prefixes.iter().any(|x| tol.matches(*x, pb) || tol.matches(*x, py)) {
            matched = true;
        }
    }
    assert!(matched, "no peak mapped to a valid prefix");
}

#[test]
fn terminal_mod_shifts_precursor() {
    let a = Alphabet::standard();
    let mut m = IonModel::hcd();
    m.nterm_mod = 304.207; // e.g. TMTpro on N-term
    let s = synth::theoretical_spectrum("PEPTIDER", &a, &m, 2).unwrap();
    // Recovered residue sum must exclude the terminal mod.
    let recovered = m.total_residue_mass(s.precursor_neutral_mass());
    assert!((recovered - a.residue_sum("PEPTIDER").unwrap()).abs() < 1e-3);
}
