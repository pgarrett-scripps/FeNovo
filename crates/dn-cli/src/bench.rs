//! Accuracy benchmark + diagnostics against annotated spectra (MGF `SEQ=`).
//!
//! Reports the literature-standard metrics (Tran et al., Casanovo): top-1
//! **peptide accuracy**, **amino-acid precision/recall** via cumulative-mass
//! matching, and a **precision–coverage** table. Plus a diagnostics block that
//! tells us *what to fix*: how close near-misses are, where errors land, whether
//! the correct answer is in the k-best list (→ reranking), and how many spectra
//! have a precursor isotope offset (→ isotope-error search).
//!
//! Comparison is residue-mass based, so it is I/L-insensitive and
//! notation-agnostic (`M[+15.9949]` vs `M(+15.99)`), with static mods folded
//! into the engine alphabet lining up with explicit ground-truth deltas.

use dn_core::aa::Alphabet;
use dn_core::mass::PROTON;
use dn_core::{Peak, ResultKind, Spectrum};
use dn_engine::{
    candidate_training_rows, edge_feature_names, edge_training_rows, intensity_feature_names,
    intensity_training_rows, neutral_loss_recovery, node_feature_names, node_training_rows, oracle_candidates,
    reconstructability, sequence_all, top1_provenance, top_peptide_score, EngineConfig,
};
use rayon::prelude::*;
use std::io::Write;
use std::path::Path;

mod enum_check;
mod fdr;
mod metrics;
mod report;

pub use enum_check::EnumCheckOpts;
pub use fdr::run_fdr;
use metrics::*;
use report::*;


#[allow(clippy::too_many_arguments)]
pub fn run_benchmark(
    spectra: &[Spectrum],
    cfg: &EngineConfig,
    reconstruct: bool,
    provenance: bool,
    neutral_loss: bool,
    consensus: bool,
    true_path: bool,
    enum_check: Option<&EnumCheckOpts>,
) {
    let base_std = Alphabet::standard();
    let truth_base = |c: char| base_std.base_residue(c).map(|r| r.mass);
    let pred_base = |c: char| cfg.alphabet.base_residue(c).map(|r| r.mass);

    let results = sequence_all(spectra, cfg);
    let mut a = Acc::default();
    let mut tp_records: Vec<enum_check::TpRecord> = Vec::new();

    for (spec_idx, (spec, res)) in spectra.iter().zip(&results).enumerate() {
        let Some(truth_str) = &spec.ground_truth else { continue };
        let Some(truth) = residue_masses(truth_str, &truth_base) else { continue };
        if truth.is_empty() {
            continue;
        }
        // SEQ annotations carry explicit modification deltas. Use the same
        // physical masses for graph diagnostics and headline accuracy; parsing
        // SEQ with the statically modified prediction alphabet adds fixed mods
        // twice (for example C(+57.02)), corrupting the failure classification.
        a.total += 1;
        a.truth_len += truth.len();

        // Precursor isotope diagnostic: compare engine's total residue mass to
        // the true residue sum. A ~1 Da gap means a wrong (isotope) precursor.
        let our_total = cfg.model.total_residue_mass(spec.precursor_neutral_mass());
        let truth_sum: f64 = truth.iter().sum();
        let d = our_total - truth_sum;
        a.iso[iso_bucket(d)] += 1;

        if neutral_loss {
            let nl = neutral_loss_recovery(spec, cfg, &truth);
            a.nl_internal += nl.internal;
            a.nl_main += nl.main_present;
            a.nl_loss_only += nl.loss_only;
        }

        // Full-peptide candidates only.
        let fulls: Vec<Vec<f64>> = res
            .candidates
            .iter()
            .filter(|c| c.kind == ResultKind::FullPeptide)
            .filter_map(|c| residue_masses(&c.peptide, &pred_base))
            .collect();

        // Graph reconstructability ceiling + assembly-vs-recognition waterfall.
        // Expensive (rebuilds the graph), so only when requested. Classifies every
        // truth spectrum (including abstentions) into exactly one bucket, localizing
        // the peptide-accuracy gap to graph coverage vs search vs ranking.
        if reconstruct {
            let r = reconstructability(spec, cfg, &truth);
            a.recon_cov_sum += r.present as f64 / r.internal.max(1) as f64;
            a.recon_run[r.max_missing_run.min(5)] += 1;
            a.recon_total += 1;

            // Longest run of consecutive missing nodes an enabled edge can still
            // bridge: single=0, pair=1, triple=2. Reconstructable iff no run exceeds it.
            let edge_order = if cfg.scoring.allow_triple_edges {
                2
            } else if cfg.scoring.allow_pair_edges {
                1
            } else {
                0
            };
            let reconstructable = r.max_missing_run <= edge_order;
            let in_topk = fulls.iter().any(|p| is_exact(p, &truth));
            let is_top1 = fulls.first().is_some_and(|b| is_exact(b, &truth));
            let bucket = if is_top1 {
                0 // correct
            } else if in_topk {
                1 // rank loss: truth generated but not ranked #1
            } else if reconstructable {
                2 // beam loss: truth in the graph but search never surfaced it
            } else {
                3 // coverage loss: truth not reconstructable (missing fragment nodes)
            };
            a.waterfall[bucket] += 1;
            a.wf_total += 1;
            if bucket == 3 {
                // Would modelling neutral losses recover every missing node?
                let nl = neutral_loss_recovery(spec, cfg, &truth);
                let missing = nl.internal.saturating_sub(nl.main_present);
                if missing > 0 && nl.loss_only == missing {
                    a.wf_cov_nl_recoverable += 1;
                }
            }

            // Force-the-true-path: for beam-loss spectra, why did a reconstructable
            // truth miss the top-k — pruned early (evicted), outscored (ranking), or
            // unspellable (gap ambiguity)?
            if true_path && bucket == 2 {
                let d = dn_engine::true_path_diagnostic(spec, cfg, &truth);
                let slot = match d.class {
                    dn_engine::TruePathClass::Evicted => 0,
                    dn_engine::TruePathClass::Outranked => 1,
                    dn_engine::TruePathClass::NotFormable => 2,
                };
                a.tp[slot] += 1;
                a.tp_total += 1;
                if enum_check.is_some() {
                    tp_records.push(enum_check::TpRecord {
                        spectrum: spec_idx,
                        formable: slot != 2,
                        class: ["evicted", "outranked", "not_formable"][slot],
                        truth: truth.clone(),
                    });
                }
                if d.terminal_bridge {
                    a.tp_terminal_bridge += 1;
                }
                if d.interior_bridge {
                    a.tp_interior_bridge += 1;
                }
            }
            // Self-check: correct (top-1) spectra are formable by construction. If
            // the formation logic ever calls one NotFormable, the diagnostic is buggy.
            if true_path && bucket == 0 {
                a.tp_check_total += 1;
                if dn_engine::true_path_diagnostic(spec, cfg, &truth).class
                    == dn_engine::TruePathClass::NotFormable
                {
                    a.tp_check_notformable += 1;
                }
            }
        }

        let Some(best) = fulls.first() else { continue };

        a.predicted += 1;
        a.pred_len += best.len();
        let (m, truth_matched, pred_matched) = match_indices(best, &truth);
        a.aa_matches += m;

        // Amino-acid precision–coverage: pair each predicted residue's confidence
        // with whether it matched truth, so we can measure usable precision when
        // low-confidence (single-ladder / bridged) residues are filtered out.
        if let Some(c0) = res.candidates.iter().find(|c| c.kind == ResultKind::FullPeptide) {
            if c0.residue_confidence.len() == pred_matched.len() {
                for (conf, &ok) in c0.residue_confidence.iter().zip(&pred_matched) {
                    a.aa_scored.push((*conf as f64, ok));
                }
            }
        }

        // Consensus calibration: bucket each predicted residue by its two-ladder
        // support and tally accuracy, to fit the per-bucket confidence factors.
        if consensus {
            let support = dn_engine::residue_consensus_support(spec, cfg, best);
            if support.len() == pred_matched.len() {
                for (&(n_conf, c_conf), &ok) in support.iter().zip(&pred_matched) {
                    let bucket = match (n_conf, c_conf) {
                        (true, true) => 0,
                        (true, false) | (false, true) => 1,
                        (false, false) => 2,
                    };
                    a.cons_bucket[bucket].1 += 1;
                    if ok {
                        a.cons_bucket[bucket].0 += 1;
                    }
                }
            }
        }

        let correct = is_exact(best, &truth);
        if correct {
            a.peptide_correct += 1;
        }

        if provenance {
            if let Some((_, p)) = top1_provenance(spec, cfg) {
                let bucket = if correct { &mut a.prov_correct } else { &mut a.prov_wrong };
                bucket.spectra += 1;
                bucket.internal += p.internal;
                bucket.complementary += p.complementary;
                bucket.single += p.n_only + p.c_only;
                bucket.bridges += p.bridges;
            }
        }
        if fulls.iter().any(|p| is_exact(p, &truth)) {
            a.topk_correct += 1;
        }
        a.scored.push((res.candidates[0].confidence, correct));

        // Near-miss bucket + error location.
        let missed = truth.len() - m;
        a.offby[match missed {
            0 => 0,
            1 => 1,
            2 => 2,
            3..=4 => 3,
            _ => 4,
        }] += 1;
        for (idx, matched) in truth_matched.iter().enumerate() {
            if !matched {
                if idx == 0 || idx == truth.len() - 1 {
                    a.term_unmatched += 1;
                } else {
                    a.int_unmatched += 1;
                }
            }
        }
    }

    report(&a, reconstruct, provenance, neutral_loss, consensus, true_path);
    if let (true, Some(opts)) = (true_path, enum_check) {
        enum_check::run(spectra, cfg, &tp_records, opts);
    }
}

/// Oracle diagnostic: with ground-truth node scores, how often is the truth the
/// DP's top-1 / in its top-k? Isolates graph+DP capability from node scoring.
pub fn run_oracle(spectra: &[Spectrum], cfg: &EngineConfig) {
    let base_std = Alphabet::standard();
    let truth_base = |c: char| base_std.base_residue(c).map(|r| r.mass);
    let pred_base = |c: char| cfg.alphabet.base_residue(c).map(|r| r.mass);

    let (total, top1, topk): (usize, usize, usize) = spectra
        .par_iter()
        .filter_map(|spec| {
            let truth = residue_masses(spec.ground_truth.as_ref()?, &truth_base)?;
            if truth.len() < 2 {
                return None;
            }
            let cands: Vec<Vec<f64>> = oracle_candidates(spec, cfg, &truth)
                .iter()
                .filter_map(|p| residue_masses(p, &pred_base))
                .collect();
            let t1 = cands.first().map(|c| is_exact(c, &truth)).unwrap_or(false);
            let tk = cands.iter().any(|c| is_exact(c, &truth));
            Some((1usize, t1 as usize, tk as usize))
        })
        .reduce(|| (0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));

    let pct = |x: usize| if total > 0 { 100.0 * x as f64 / total as f64 } else { 0.0 };
    println!("\n=== ORACLE node scoring (graph+DP ceiling given perfect node scores) ===");
    println!("spectra            : {total}");
    println!("oracle top-1 exact : {:.2}%", pct(top1));
    println!("oracle top-k exact : {:.2}%", pct(topk));
    println!("(top-1 high => gap is node-scoring quality; low => structural graph/DP limit)");
}

/// Dump labelled node-scorer training data to a CSV: `label,<feature columns>`.
/// One row per internal graph node across all annotated spectra. Used to train
/// the trained node model (see `dn-train node`).
/// Which feature set `train-dump` emits.
#[derive(Clone, Copy, PartialEq)]
pub enum DumpKind {
    Node,
    Edge,
    Candidate,
    Intensity,
}

pub fn run_train_dump(
    spectra: &[Spectrum],
    cfg: &EngineConfig,
    out_path: &Path,
    kind: DumpKind,
    neg_frac: f64,
) -> std::io::Result<()> {
    let base_std = Alphabet::standard();
    let truth_base = |c: char| base_std.base_residue(c).map(|r| r.mass);

    let file = std::fs::File::create(out_path)?;
    let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
    let names = match kind {
        DumpKind::Node => node_feature_names(),
        DumpKind::Edge => edge_feature_names(),
        DumpKind::Candidate => {
            let mut n = cfg.rerank_feature_names();
            if cfg.groups.is_some() { n.extend(dn_engine::group_feature_names()); }
            n
        }
        DumpKind::Intensity => intensity_feature_names(),
    };
    // Candidate dumps carry a per-spectrum group id (qid) so a learning-to-rank
    // reranker can rank candidates within each spectrum.
    let qid_col = kind == DumpKind::Candidate;
    if qid_col {
        writeln!(w, "qid,label,{}", names.join(","))?;
    } else {
        writeln!(w, "label,{}", names.join(","))?;
    }
    let mut qid = 0u32;

    // Negative subsampling (keep all positives) to bound CSV size on large
    // training sets. Deterministic by row position so runs are reproducible.
    let subsample = neg_frac < 1.0;
    let mut seq: u64 = 0x9E3779B97F4A7C15;
    let mut keep_neg = || {
        seq = seq.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seq >> 33) as f64 / (1u64 << 31) as f64) < neg_frac
    };

    // Process spectra in chunks: extract rows in parallel within a chunk, then
    // stream them to disk and drop them. Bounds peak memory to one chunk's rows
    // (the previous all-in-memory collect OOM'd on the 499k-spectrum train set).
    const CHUNK: usize = 8192;
    let (mut rows, mut possum, mut dropped) = (0usize, 0.0f64, 0usize);
    let mut line = String::with_capacity(512);
    for chunk in spectra.chunks(CHUNK) {
        let per_spec: Vec<Vec<(Vec<f32>, f32)>> = chunk
            .par_iter()
            .filter_map(|spec| {
                let truth_str = spec.ground_truth.as_ref()?;
                let truth = residue_masses(truth_str, &truth_base)?;
                if truth.is_empty() {
                    return None;
                }
                Some(match kind {
                    DumpKind::Node => node_training_rows(spec, cfg, &truth),
                    DumpKind::Edge => edge_training_rows(spec, cfg, &truth),
                    DumpKind::Candidate => candidate_training_rows(spec, cfg, &truth),
                    DumpKind::Intensity => intensity_training_rows(spec, cfg, &truth),
                })
            })
            .collect();
        for spec_rows in &per_spec {
            if qid_col && !spec_rows.is_empty() {
                qid += 1;
            }
            for (feats, label) in spec_rows {
                if subsample && *label <= 0.0 && !keep_neg() {
                    dropped += 1;
                    continue;
                }
                use std::fmt::Write as _;
                line.clear();
                if qid_col {
                    let _ = write!(line, "{qid},");
                }
                let _ = write!(line, "{label:.5}");
                for f in feats {
                    line.push(',');
                    let _ = write!(line, "{f:.5}");
                }
                writeln!(w, "{line}")?;
                rows += 1;
                possum += *label as f64;
            }
        }
    }
    w.flush()?;
    eprintln!(
        "Wrote {rows} rows (mean target {:.4}, dropped {dropped} negatives) to {}",
        possum / rows.max(1) as f64,
        out_path.display()
    );
    Ok(())
}
