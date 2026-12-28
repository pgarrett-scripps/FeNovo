//! A supplied sequence must get exactly the score the search gives it.

use std::path::PathBuf;
use std::sync::Arc;

use dn_core::{Alphabet, IonModel, ModConfig, ModSpec, ModTarget, Spectrum};
use dn_engine::crf::{tables, Crf, Params, Rng};
use dn_engine::exchange::{score_candidates, Source};
use dn_engine::{sequence_one, EngineConfig};
use dn_graph::GbdtModel;

fn config() -> EngineConfig {
    let model = |f: &str| {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models").join(f);
        Some(Arc::new(GbdtModel::load(p).unwrap()))
    };
    let spec = |c: char, mass: f64| ModSpec { target: ModTarget::Residue(c), mass };
    let mods = ModConfig {
        static_mods: vec![spec('C', 57.02146)],
        variable_mods: vec![spec('M', 15.9949), spec('N', 0.98402), spec('Q', 0.98402)],
        ..Default::default()
    };
    let mut cfg = EngineConfig {
        alphabet: Alphabet::from_mods(&mods),
        model: IonModel::hcd(), k: 25, refine: true, refine_keep_margin: Some(0.0), rerank_topm: 0, emit_tags: false, fragment_features: 8,
        rerank_model: model("rerank_model.json"), intensity_model: model("intensity_model.json"), ..Default::default()
    };
    // An untrained whole-path model is enough: only the bookkeeping is under test.
    cfg.crf = Some(Arc::new(Crf { params: Params::new(8, 3), tables: tables(&cfg) }));
    cfg
}

/// Theoretical spectra with a third of the peaks removed and noise added.
fn spectra() -> Vec<Spectrum> {
    let mut r = Rng(11);
    ["PEPTIDER", "SAMPLERGK", "ELVISLIVESK", "AGGQTVSK", "LNQDGAVLR", "YFDSTMPK"].iter().map(|p| {
        let mut s = dn_core::synth::theoretical_spectrum(p, &Alphabet::standard(), &IonModel::hcd(), 2).unwrap();
        s.peaks.retain(|_| r.u() > 0.33);
        for _ in 0..30 {
            let mut q = s.peaks[0];
            q.mz = 150.0 + 700.0 * r.u();
            s.peaks.push(q);
        }
        s.peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
        s
    }).collect()
}

#[test]
fn supplied_scores_match_searched_scores() {
    let cfg = config();
    let mut n = 0;
    for s in spectra() {
        let own: Vec<_> = score_candidates(&s, &cfg, &[]).into_iter().filter(|c| c.source == Source::Search).collect();
        let peps: Vec<&str> = own.iter().map(|c| c.peptide.as_str()).collect();
        let back: Vec<_> = score_candidates(&s, &cfg, &peps).into_iter().filter(|c| c.source == Source::Supplied).collect();
        assert_eq!(own.len(), back.len());
        for (a, b) in own.iter().zip(&back) {
            assert!(b.spelled);
            assert_eq!((&a.peptide, a.path_score, a.path_rank, a.score), (&b.peptide, b.path_score, b.path_rank, b.score));
            n += 1;
        }
    }
    assert!(n > 50, "only {n} candidates compared");
}

#[test]
fn best_candidate_is_the_engine_answer() {
    let cfg = config();
    for s in spectra() {
        let c = score_candidates(&s, &cfg, &[]);
        let res = sequence_one(&s, &cfg);
        let best = c.iter().map(|x| x.score).fold(f64::NEG_INFINITY, f64::max);
        assert!(c.iter().any(|x| x.score == best && x.peptide == res.candidates[0].peptide));
        let mut own: Vec<f64> = c.iter().filter(|x| x.source == Source::Search).map(|x| x.score).collect();
        own.sort_by(|a, b| b.total_cmp(a));
        assert_eq!(own, res.candidates.iter().map(|x| x.score).collect::<Vec<_>>());
    }
}

#[test]
fn sequences_that_miss_the_precursor_mass_are_dropped() {
    let s = &spectra()[0];
    assert!(score_candidates(s, &config(), &["PEPTLDEK", "PEP?"]).iter().all(|c| c.source != Source::Supplied));
}
