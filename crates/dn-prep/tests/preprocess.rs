//! Integration tests for `dn_prep` — see also the crate's other tests/ files.

use dn_prep::*;
use dn_core::mass::{neutral_to_mz, ISOTOPE_SPACING};
use dn_core::{Alphabet, IonModel, Peak, Spectrum};

#[test]
fn preprocess_keeps_signal_peaks() {
    let a = Alphabet::standard();
    let m = IonModel::hcd();
    let spec = dn_core::synth::theoretical_spectrum("PEPTIDEK", &a, &m, 2).unwrap();
    let cleaned = preprocess(&spec, &a, &PrepConfig::default());
    assert!(!cleaned.peaks.is_empty());
}

#[test]
fn detects_charge_two_and_decharges() {
    // A 2+ ion at neutral mass 1000: m/z = (1000 + 2*proton)/2, plus its +1
    // isotope at +0.5014. Preprocessing should recover neutral ~1000 at z=2.
    let neutral = 1000.0;
    let mz2 = neutral_to_mz(neutral, 2);
    let peaks = vec![
        Peak { mz: mz2, intensity: 1000.0 },
        Peak { mz: mz2 + ISOTOPE_SPACING / 2.0, intensity: 500.0 },
    ];
    let spec = Spectrum::new("t", neutral_to_mz(3000.0, 3), 3, peaks);
    let a = Alphabet::standard();
    let cfg = PrepConfig { sqrt_intensity: false, ..Default::default() };
    let out = preprocess(&spec, &a, &cfg);
    // One decharged peak near neutral 1000, charge 2.
    assert_eq!(out.peaks.len(), 1);
    assert_eq!(out.peaks[0].charge, 2);
    assert!((out.peaks[0].neutral_mass - neutral).abs() < 0.05, "got {}", out.peaks[0].neutral_mass);
}

#[test]
fn connectivity_resolves_ambiguous_charge() {
    // Two anchor peaks one residue apart, plus an ambiguous peak whose 2+
    // interpretation extends the ladder by another residue.
    let a = Alphabet::standard();
    let gly = a.base_residue('G').unwrap().mass; // 57.02
    let anchors_neutral = [400.0, 400.0 + gly];
    // Ambiguous peak: at z=2 its neutral = 400 + 2*gly (connects); a bogus
    // z=1 reading would not line up with the anchors.
    let target_neutral = 400.0 + 2.0 * gly;
    let mz2 = neutral_to_mz(target_neutral, 2);
    let mut peaks: Vec<Peak> =
        anchors_neutral.iter().map(|&nm| Peak { mz: neutral_to_mz(nm, 1), intensity: 1000.0 }).collect();
    peaks.push(Peak { mz: mz2, intensity: 300.0 });
    let spec = Spectrum::new("t", neutral_to_mz(2000.0, 3), 3, peaks);
    let cfg = PrepConfig { sqrt_intensity: false, ..Default::default() };
    let out = preprocess(&spec, &a, &cfg);
    let resolved = out.peaks.iter().find(|p| (p.neutral_mass - target_neutral).abs() < 0.05);
    assert!(resolved.is_some(), "ambiguous peak not resolved to neutral {target_neutral}");
    assert_eq!(resolved.unwrap().charge, 2);
}
