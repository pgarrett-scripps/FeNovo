//! Integration tests for `dn_engine` — end-to-end sequencing.

use dn_core::{Alphabet, IonModel, ScoringConfig};
use dn_engine::*;

#[test]
fn recovers_variable_modification() {
    use dn_core::{ModConfig, ModSpec, ModTarget};
    let oxidation = 15.994_915;
    // Synthesize a spectrum where M is oxidized (static shift on M).
    let synth_alpha = Alphabet::from_mods(&ModConfig {
        static_mods: vec![ModSpec { target: ModTarget::Residue('M'), mass: oxidation }],
        ..Default::default()
    });
    let spec = dn_core::synth::theoretical_spectrum("PEPMK", &synth_alpha, &IonModel::hcd(), 2).unwrap();

    // Search with M oxidation as a *variable* mod (both M and M[+15.99] exist).
    let search_alpha = Alphabet::from_mods(&ModConfig {
        variable_mods: vec![ModSpec { target: ModTarget::Residue('M'), mass: oxidation }],
        ..Default::default()
    });
    let cfg = EngineConfig { alphabet: search_alpha, model: IonModel::hcd(), ..Default::default() };
    let res = sequence_one(&spec, &cfg);
    let best = res.best().expect("a candidate");
    assert!(best.peptide.contains("M[+15.99"), "expected oxidized M, got {}", best.peptide);
}

#[test]
fn end_to_end_recovers_peptide() {
    let cfg = EngineConfig { model: IonModel::hcd(), ..Default::default() };
    let spec = dn_core::synth::theoretical_spectrum("PEPTIDER", &cfg.alphabet, &cfg.model, 2).unwrap();
    let res = sequence_one(&spec, &cfg);
    let best = res.best().expect("a candidate");
    let norm = |s: &str| s.chars().map(|c| if c == 'I' { 'L' } else { c }).collect::<String>();
    assert_eq!(norm(&best.peptide), norm("PEPTIDER"), "got {}", best.peptide);
}

#[test]
fn bidirectional_consensus_flags_single_ladder_residues() {
    use dn_core::NeutralPeak;
    let a = Alphabet::standard();
    let model = IonModel::hcd();
    let res: Vec<f64> = "PEPTIDE".chars().map(|c| a.base_residue(c).unwrap().mass).collect();
    let total: f64 = res.iter().sum();
    let off = |name: &str| model.series.iter().find(|s| s.name == name).unwrap().offset;
    let (ob, oy) = (off("b"), off("y"));
    let mk = |m: f64| NeutralPeak { neutral_mass: m, intensity: 1.0, charge: 1 };

    // Both ladders present at every internal cleavage vs. b-ions only.
    let (mut full, mut bonly) = (Vec::new(), Vec::new());
    let mut prefix = 0.0;
    for k in 1..res.len() {
        prefix += res[k - 1];
        let suffix = total - prefix;
        full.push(mk(prefix + ob + model.nterm_mod));
        full.push(mk(suffix + oy + model.cterm_mod));
        bonly.push(mk(prefix + ob + model.nterm_mod));
    }
    let cmp = |x: &NeutralPeak, y: &NeutralPeak| x.neutral_mass.partial_cmp(&y.neutral_mass).unwrap();
    full.sort_by(cmp);
    bonly.sort_by(cmp);
    let tol = ScoringConfig::default().tolerance;

    // Both ladders agree everywhere → full (= overall) confidence.
    let rc_full = bidirectional_residue_confidence(&full, &res, &model, total, tol, 1.0);
    assert_eq!(rc_full.len(), res.len());
    assert!(rc_full.iter().all(|&c| (c - 1.0).abs() < 1e-6), "both ladders: {rc_full:?}");

    // Only the b-ladder localizes each residue → single-ladder weight.
    let rc_b = bidirectional_residue_confidence(&bonly, &res, &model, total, tol, 1.0);
    assert!(rc_b.iter().all(|&c| (c - CONSENSUS_SINGLE as f32).abs() < 1e-6), "b-only: {rc_b:?}");
}
