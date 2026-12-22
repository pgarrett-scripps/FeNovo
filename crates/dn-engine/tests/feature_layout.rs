//! The reranker's feature-vector layout must match what its model was trained
//! on. A drift here does not crash — the model simply indexes the wrong columns
//! and scores every candidate wrongly — so it is worth pinning explicitly.
//!
//! `rerank_feature_names` is the declared layout; `candidate_training_rows`
//! produces the actual rows (it calls the same builder inference uses). The two
//! must agree for every combination of optional priors.

use std::path::PathBuf;
use std::sync::Arc;

use dn_core::{Alphabet, IonModel};
use dn_engine::{candidate_training_rows, rerank_feature_names, EngineConfig};
use dn_graph::GbdtModel;

fn repo_file(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(rel)
}

/// A synthetic spectrum plus the residue masses of the peptide it came from.
fn synthetic(peptide: &str) -> (dn_core::Spectrum, Vec<f64>) {
    let a = Alphabet::standard();
    let spec = dn_core::synth::theoretical_spectrum(peptide, &a, &IonModel::hcd(), 2)
        .expect("standard residues");
    let truth = peptide.chars().map(|c| a.base_residue(c).unwrap().mass).collect();
    (spec, truth)
}

fn row_width(cfg: &EngineConfig) -> usize {
    let (spec, truth) = synthetic("PEPTIDER");
    let rows = candidate_training_rows(&spec, cfg, &truth);
    assert!(!rows.is_empty(), "expected candidate rows for a clean synthetic spectrum");
    let widths: Vec<usize> = rows.iter().map(|(f, _)| f.len()).collect();
    assert!(
        widths.iter().all(|w| *w == widths[0]),
        "ragged feature rows: {widths:?}"
    );
    widths[0]
}

#[test]
fn layout_matches_with_no_priors() {
    let cfg = EngineConfig { model: IonModel::hcd(), ..Default::default() };
    assert_eq!(row_width(&cfg), rerank_feature_names(false).len());
}

#[test]
fn layout_matches_with_intensity_model() {
    let m = GbdtModel::load(repo_file("models/intensity_model.json"))
        .expect("shipped intensity model loads");
    let cfg = EngineConfig {
        model: IonModel::hcd(),
        intensity_model: Some(Arc::new(m)),
        ..Default::default()
    };
    assert_eq!(row_width(&cfg), rerank_feature_names(true).len());
}

/// The optional features are appended, never inserted, so every layout must be
/// a prefix-extension of the bare one. This is what makes a length check a
/// sufficient guard for models that predate stored feature names.
#[test]
fn optional_features_are_appended_not_inserted() {
    let bare = rerank_feature_names(false);
    let ext = rerank_feature_names(true);
    assert!(ext.len() > bare.len(), "expected the intensity features to be appended");
    assert_eq!(&ext[..bare.len()], &bare[..], "layout reordered when intensity was added");
}

/// The shipped reranker must be loadable against its production
/// configuration (node + intensity model).
#[test]
fn shipped_reranker_validates_against_its_production_config() {
    let cfg = EngineConfig {
        model: IonModel::hcd(),
        rerank_model: Some(Arc::new(
            GbdtModel::load(repo_file("models/rerank_model.json")).unwrap(),
        )),
        intensity_model: Some(Arc::new(
            GbdtModel::load(repo_file("models/intensity_model.json")).unwrap(),
        )),
        ..Default::default()
    };
    cfg.validate_rerank_features().expect("shipped reranker matches its production layout");
}

/// ...and must be rejected when the intensity model it was trained with is absent.
#[test]
fn shipped_reranker_rejects_missing_intensity_model() {
    let cfg = EngineConfig {
        model: IonModel::hcd(),
        rerank_model: Some(Arc::new(
            GbdtModel::load(repo_file("models/rerank_model.json")).unwrap(),
        )),
        ..Default::default()
    };
    assert!(
        cfg.validate_rerank_features().is_err(),
        "a reranker trained with intensity features must not silently run without them"
    );
}
