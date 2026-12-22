//! Integration tests for `dn_graph` — see also the crate's other tests/ files.

use dn_core::{Alphabet, ProcessedSpectrum, ScoringConfig};
use dn_graph::*;
use dn_core::mass::mz_to_neutral;
use dn_core::{IonModel, NeutralPeak, Spectrum};

/// Decharge a synthetic (charge-1) spectrum into neutral space for testing.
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

#[test]
fn graph_has_source_and_sink() {
    let a = Alphabet::standard();
    let m = IonModel::hcd();
    let spec = dn_core::synth::theoretical_spectrum("PEPTIDEK", &a, &m, 2).unwrap();
    let g = build_graph(&processed(&spec), &a, &m, &ScoringConfig::default());
    assert!((g.nodes[g.source].mass - 0.0).abs() < 1e-6);
    assert!((g.nodes[g.sink].mass - g.total_residue_mass).abs() < 1e-3);
    assert!(g.nodes.len() > 2);
}

#[test]
fn single_edges_exist_for_clean_spectrum() {
    let a = Alphabet::standard();
    let m = IonModel::hcd();
    let spec = dn_core::synth::theoretical_spectrum("SAMPLER", &a, &m, 2).unwrap();
    let g = build_graph(&processed(&spec), &a, &m, &ScoringConfig::default());
    let n_edges: usize = g.adj.iter().map(|e| e.len()).sum();
    assert!(n_edges > 0, "expected edges in a clean spectrum graph");
}
