//! Pin production settings that affect accuracy. The production
//! refinement breadth is 10.

use std::path::{Path, PathBuf};

use dn_core::Tolerance;

fn configs_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs")
}

fn load(name: &str) -> dn_engine::EngineConfig {
    let path = configs_dir().join(name);
    let loaded = dn_config::load(&path).unwrap_or_else(|e| panic!("{name} failed to load: {e}"));
    loaded.engine
}

fn ppm(t: Tolerance) -> f64 {
    match t {
        Tolerance::Ppm(p) => p,
        other => panic!("expected a ppm tolerance, got {other:?}"),
    }
}

#[test]
fn every_shipped_config_loads() {
    let dir = configs_dir();
    let mut seen = 0;
    for entry in std::fs::read_dir(&dir).expect("configs/ exists") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let loaded = dn_config::load(&path)
            .unwrap_or_else(|e| panic!("{} failed to load: {e}", path.display()));
        assert!(loaded.engine.k >= 1, "{} produced k = 0", path.display());
        seen += 1;
    }
    assert!(seen >= 4, "expected the shipped configs, found {seen}");
}

/// The production config: tolerance decoupling, refinement, and triple bridges.
#[test]
fn nine_species_ml_pins_the_production_settings() {
    let cfg = load("nine_species_ml.json");
    // Tolerance decoupling — the dominant candidate-generation lever.
    assert_eq!(ppm(cfg.scoring.tolerance), 45.0, "edge-match tolerance");
    assert_eq!(ppm(cfg.scoring.node_merge_tolerance), 3.0, "node-merge tolerance");
    assert!(
        ppm(cfg.scoring.tolerance) > ppm(cfg.scoring.node_merge_tolerance),
        "merge tolerance must stay strictly tighter than match tolerance"
    );
    assert_eq!(cfg.k, 100, "k-best breadth");
    assert!(cfg.refine, "refinement is the largest post-tolerance lever");
    assert_eq!(cfg.refine_m, 10, "refinement breadth");
    assert_eq!(cfg.rerank_topm, 32, "two-stage rerank cut");
    assert_eq!(cfg.refine_gate, 1.0, "adaptive refinement gate");
    assert!(cfg.scoring.allow_triple_edges, "three-residue bridge edges");
}

/// The non-tryptic config must not apply tryptic cleavage priors — that is the
/// whole point of it, and the priors reverse sign on non-tryptic data.
#[test]
fn nonenz_config_disables_tryptic_priors() {
    let cfg = load("nonenz_ml.json");
    assert_eq!(cfg.tryptic_cterm_bonus, 0.0);
    assert_eq!(cfg.tryptic_internal_penalty, 0.0);
    assert!(cfg.refine, "refinement is enzyme-independent and stays on");
    assert_eq!(cfg.refine_m, 10, "non-tryptic refinement breadth");
    assert_eq!(cfg.rerank_topm, 32, "non-tryptic rerank cut");
    assert_eq!(cfg.refine_gate, 1.0, "non-tryptic adaptive refinement gate");

    let tryptic = load("nine_species_ml.json");
    assert!(tryptic.tryptic_cterm_bonus > 0.0, "the tryptic config still applies its prior");
}

/// Removed knobs must not become hard errors for anyone carrying an old config.
#[test]
fn unknown_denovo_keys_are_ignored() {
    let json = r#"{
        "database": {},
        "denovo": { "hyperscore_weight": 1.5, "run_weight": 2.0, "rerank_bridge_penalty": 3.0 }
    }"#;
    let loaded = dn_config::from_str(json).expect("an old config with removed keys still loads");
    assert!(loaded.engine.k >= 1);
}

/// A config path that does not exist must be an error, not a silent default.
#[test]
fn missing_config_is_an_error() {
    assert!(dn_config::load(Path::new("/nonexistent/config.json")).is_err());
}

/// The whole-path models rerank every candidate, and 25 is their default: on 2,500
/// development spectra each it was within 0.5 points of 100 on three datasets.
#[test]
fn whole_path_configs_keep_25_candidates() {
    for name in ["nine_species_crf.json", "nonenz_crf.json"] {
        let cfg = load(name);
        assert_eq!((cfg.k, cfg.rerank_topm, cfg.refine_keep_margin), (25, 0, Some(0.0)), "{name}");
    }
}
