//! Integration tests for `dn_search` — k-best path search and tags.

use dn_search::*;
use dn_core::mass::mz_to_neutral;
use dn_core::{Alphabet, IonModel, NeutralPeak, ProcessedSpectrum, ScoringConfig, Spectrum};
use dn_graph::build_graph;

fn processed(spec: &Spectrum) -> ProcessedSpectrum {
    ProcessedSpectrum {
        id: spec.id.clone(),
        precursor_neutral_mass: spec.precursor_neutral_mass(),
        precursor_charge: spec.precursor_charge,
        peaks: spec
            .peaks
            .iter()
            .map(|p| NeutralPeak { neutral_mass: mz_to_neutral(p.mz, 1), intensity: p.intensity, charge: 1 })
            .collect(),
        ground_truth: None,
    }
}

fn recover(peptide: &str) -> Option<String> {
    let a = Alphabet::standard();
    let m = IonModel::hcd();
    let spec = dn_core::synth::theoretical_spectrum(peptide, &a, &m, 2).unwrap();
    let g = build_graph(&processed(&spec), &a, &m, &ScoringConfig::default());
    search_peptides(&g, 5).first().map(|p| p.peptide())
}

/// I/L are isobaric, so compare treating them as equivalent.
fn il_eq(a: &str, b: &str) -> bool {
    let norm = |s: &str| s.chars().map(|c| if c == 'I' { 'L' } else { c }).collect::<String>();
    norm(a) == norm(b)
}

#[test]
fn recovers_clean_peptide() {
    let got = recover("PEPTIDER").expect("a path");
    assert!(il_eq(&got, "PEPTIDER"), "recovered {got}");
}

#[test]
fn recovers_second_peptide() {
    let got = recover("SAMPLERK").expect("a path");
    assert!(il_eq(&got, "SAMPLERK"), "recovered {got}");
}

#[test]
fn tags_present_for_clean_spectrum() {
    let a = Alphabet::standard();
    let m = IonModel::hcd();
    let spec = dn_core::synth::theoretical_spectrum("PEPTIDER", &a, &m, 2).unwrap();
    let g = build_graph(&processed(&spec), &a, &m, &ScoringConfig::default());
    let tags = search_tags(&g, 3, 3);
    assert!(!tags.is_empty());
    assert!(tags[0].residue_len() >= 3);
}
