//! Integration tests for `dn_config` — see also the crate's other tests/ files.

use dn_config::*;
use dn_core::{EnzymeSpec, Tolerance};

#[test]
fn parses_sage_style_config() {
    let json = r#"{
        "database": {
            "static_mods": { "C": 57.02146, "^": 304.207 },
            "variable_mods": { "M": [15.9949] },
            "ion_kinds": ["b", "y"]
        },
        "fragment_tol": { "ppm": [-15, 15] },
        "max_fragment_charge": 2,
        "report_psms": 3,
        "deisotope": true
    }"#;
    let loaded = from_str(json).unwrap();
    let cfg = &loaded.engine;
    assert_eq!(cfg.k, 3);
    // C is statically shifted; M has an extra oxidized entry.
    assert!((cfg.alphabet.base_residue('C').unwrap().mass - (103.0092 + 57.02146)).abs() < 1e-3);
    assert_eq!(cfg.alphabet.residues.iter().filter(|r| r.base == 'M').count(), 2);
    // N-terminal static shift applied to the ion model.
    assert!((cfg.model.nterm_mod - 304.207).abs() < 1e-6);
    // Only b and y series.
    assert_eq!(cfg.model.series.len(), 2);
    match cfg.scoring.tolerance {
        Tolerance::Ppm(p) => assert!((p - 15.0).abs() < 1e-9),
        _ => panic!("expected ppm tolerance"),
    }
}

#[test]
fn enzyme_defaults_to_trypsin_and_parses_overrides() {
    // No enzyme block => trypsin.
    let loaded = from_str(r#"{"database":{}}"#).unwrap();
    assert_eq!(loaded.engine.scoring.enzyme, EnzymeSpec::trypsin());

    // Named non-specific => empty cleavage sites (priors inert).
    let loaded = from_str(r#"{"database":{"enzyme":{"name":"nonspecific"}}}"#).unwrap();
    assert!(loaded.engine.scoring.enzyme.sites.is_empty());

    // Explicit Sage-style cleave_at/restrict => trypsin-equivalent.
    let json = r#"{"database":{"enzyme":{"cleave_at":"KR","restrict":"P"}}}"#;
    let loaded = from_str(json).unwrap();
    assert_eq!(loaded.engine.scoring.enzyme, EnzymeSpec::trypsin());

    // N-terminal enzyme (Asp-N).
    let json = r#"{"database":{"enzyme":{"name":"asp-n"}}}"#;
    let loaded = from_str(json).unwrap();
    assert_eq!(loaded.engine.scoring.enzyme, EnzymeSpec::asp_n());
}

#[test]
fn ignores_unknown_db_search_fields() {
    // FASTA / enzyme / quant present but irrelevant: must not error.
    let json = r#"{
        "database": { "enzyme": { "cleave_at": "KR" }, "fasta": "x.fasta", "bucket_size": 8192 },
        "quant": { "tmt": "Tmt16" },
        "precursor_tol": { "ppm": [-10, 10] }
    }"#;
    let loaded = from_str(json).unwrap();
    assert!(loaded.engine.k >= 1);
}
