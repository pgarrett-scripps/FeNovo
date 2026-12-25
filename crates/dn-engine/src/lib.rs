//! `dn-engine` — orchestration. Wires preprocessing → graph → search → scoring
//! into a single per-spectrum call, and parallelizes across spectra with rayon.

use dn_core::aa::Alphabet;
use dn_core::{Candidate, IonModel, ResultKind, ScoringConfig, SequencingResult, Spectrum};
use dn_graph::{build_graph, build_graph_scored, intensity_features, EdgeLabel, GbdtModel, KmerSet};
use dn_prep::{preprocess, PrepConfig};
use dn_score::{confidence, per_residue_confidence, Path, PathEdge};
use dn_search::{search_peptides_diverse, search_tags};

use rayon::prelude::*;
use std::sync::Arc;

pub mod crf;
pub mod drift;
pub mod fragments;
pub mod exchange;
pub mod group;
pub mod monoisotope;
pub mod related;
mod config;
mod refine;
mod rerank;
mod confidence;
mod peaks;
mod training;
mod diagnostics;

use peaks::*;
use refine::*;

pub use config::*;
pub use confidence::*;
pub use diagnostics::*;
pub use rerank::*;
pub use training::*;

/// Lightweight stage profiler (atomic ns accumulators). Gated on `DN_PROFILE`:
/// when unset, `start`/`stop` take no clock reads and touch no atomics, so the
/// default hot path is unaffected. Dumped by the CLI when DN_PROFILE is set.
pub mod prof {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;
    use std::time::Instant;
    pub static PREP: AtomicU64 = AtomicU64::new(0);
    pub static GRAPH: AtomicU64 = AtomicU64::new(0);
    pub static DP: AtomicU64 = AtomicU64::new(0);
    pub static CRF_GRAPH: AtomicU64 = AtomicU64::new(0);
    pub static CRF_NET: AtomicU64 = AtomicU64::new(0);
    pub static RERANK: AtomicU64 = AtomicU64::new(0);
    pub static REFINE: AtomicU64 = AtomicU64::new(0);
    /// Whether profiling is on. Read from `DN_PROFILE` once and cached, so the hot
    /// path pays a single relaxed load rather than an env lookup per spectrum.
    #[inline]
    pub fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("DN_PROFILE").is_some())
    }
    /// Start a stage timer — `None` (no clock read) when profiling is off.
    #[inline]
    pub fn start() -> Option<Instant> {
        enabled().then(Instant::now)
    }
    /// Accumulate a stage timer's elapsed nanos (no-op when profiling is off).
    #[inline]
    pub fn stop(c: &AtomicU64, t: Option<Instant>) {
        if let Some(t) = t {
            c.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
    pub fn dump() {
        let g = |c: &AtomicU64| c.load(Ordering::Relaxed) as f64 / 1e9;
        eprintln!(
            "[prof] prep={:.2}s graph={:.2}s dp={:.2}s (crf graph={:.2}s net={:.2}s) rerank={:.2}s refine={:.2}s",
            g(&PREP), g(&GRAPH), g(&DP), g(&CRF_GRAPH), g(&CRF_NET), g(&RERANK), g(&REFINE)
        );
    }
}

/// Sum of unigram log-priors over a path's residues (a sequence prior).
fn log_prior_sum(p: &Path) -> f64 {
    p.edges
        .iter()
        .flat_map(|e| e.residues.iter())
        .map(|r| dn_core::aa::background_log_prob(r.symbol.chars().next().unwrap_or('X')))
        .sum()
}

/// Sequence a single spectrum.
pub fn sequence_one(spec: &Spectrum, cfg: &EngineConfig) -> SequencingResult {
    let _t = prof::start();
    let clean = preprocess(spec, &cfg.alphabet, &cfg.prep);
    prof::stop(&prof::PREP, _t);
    let _t = prof::start();
    // The whole-path scorer builds its own graph, so this one is then only needed by the fallbacks.
    let scored_graph = |sc: &dn_core::ScoringConfig| {
        build_graph_scored(&clean, &cfg.alphabet, &cfg.model, sc, cfg.node_model.as_deref(), cfg.edge_model.as_deref())
    };
    let mut graph = cfg.crf.is_none().then(|| scored_graph(&cfg.scoring));
    prof::stop(&prof::GRAPH, _t);

    let _t = prof::start();
    let mut peptides = match cfg.crf.as_deref() {
        Some(c) => c.paths(&clean, cfg, None),
        None => search_peptides_diverse(graph.as_ref().unwrap(), cfg.k, cfg.diversity_cap),
    };
    prof::stop(&prof::DP, _t);

    // Coverage fallback: if no full source->sink path formed (a >2-residue gap of
    // missing nodes), rebuild allowing 3-residue bridge edges and retry. Only the
    // otherwise-abstained spectra pay this cost, so it lifts coverage without
    // adding triple-edge decoys to the spectra that already sequence.
    if peptides.is_empty() && !cfg.scoring.allow_triple_edges {
        let mut sc = cfg.scoring.clone();
        sc.allow_triple_edges = true;
        if sc.triple_penalty <= 0.0 {
            sc.triple_penalty = 2.0;
        }
        let g = scored_graph(&sc);
        peptides = search_peptides_diverse(&g, cfg.k, cfg.diversity_cap);
        graph = Some(g);
    }
    let total = cfg.model.total_residue_mass(clean.precursor_neutral_mass);

    // Rerank candidates by a spectral-match score: regenerate each candidate's
    // theoretical fragments and score them against the observed (decharged)
    // peaks. Stronger than the additive DP path score because it uses the full
    // ion model over the whole spectrum. Also yields ion-series coverage for a
    // calibrated confidence.
    // Each entry: (ranking score, spectral score, matched, total, path). Ranking
    // uses spectral + bridge penalty + AA prior; *confidence* is calibrated from
    // the spectral score only, so prior/penalty terms don't distort it.
    let best_dp = peptides.first().map(|p| p.score).unwrap_or(0.0);
    let mut candidate_cache = CandidateCache::default();
    if cfg.rerank_model.is_some() {
        candidate_cache.prepare_fragments(cfg, spec, &peptides);
    }
    let _t = prof::start();
    let mut scored: Vec<(f64, f64, usize, usize, &Path)> = if let Some(m) = cfg.rerank_model.as_deref() {
        // Two-stage rerank. Stage 1: cheap spectral_match for ALL candidates.
        let stage1: Vec<(MatchStats, Vec<f64>)> = peptides
            .iter()
            .map(|p| {
                let res: Vec<f64> = p.edges.iter().flat_map(|e| e.residues.iter().map(|r| r.mass)).collect();
                let st = spectral_match(&clean.peaks, &res, &cfg.model, total, cfg.scoring.tolerance, cfg.scoring.fragment_accuracy_ppm);
                (st, res)
            })
            .collect();
        // Keep the top-M by spectral score for the expensive full reranker.
        let topm = if cfg.rerank_topm == 0 { peptides.len() } else { cfg.rerank_topm.min(peptides.len()) };
        let mut order: Vec<usize> = (0..peptides.len()).collect();
        order.sort_by(|&a, &b| {
            stage1[b].0.linear().partial_cmp(&stage1[a].0.linear()).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut keep = vec![false; peptides.len()];
        for &i in order.iter().take(topm) {
            keep[i] = true;
        }
        // Stage 2: full reranker (incl. intensity model) only on kept candidates;
        // the rest rank below them by spectral score. Intensity predictions are
        // memoized across candidates within this spectrum.
        peptides
            .iter()
            .enumerate()
            .map(|(dp_rank, p)| {
                let (st, res) = &stage1[dp_rank];
                let rank = if keep[dp_rank] {
                    let feats = candidate_feature_vec(
                        &clean.peaks, &spec.peaks, st, p, dp_rank, p.score, best_dp, res, cfg, total,
                        spec.precursor_charge, &mut candidate_cache,
                    );
                    m.predict_raw(&feats)
                } else {
                    st.linear() - 1.0e6
                };
                (rank, st.linear(), st.matched, st.considered, p)
            })
            .collect()
    } else {
        peptides
            .iter()
            .map(|p| {
                if cfg.rerank {
                    let (rank, st) = rerank_score(&clean.peaks, spec, p, cfg, total);
                    (rank, st.linear(), st.matched, st.considered, p)
                } else {
                    (p.score, p.score, 0, 0, p)
                }
            })
            .collect()
    };
    // Opt-in organism-aware penalty: down-weight candidates whose k-mers are
    // absent from the supplied reference proteome (works best with branched gap
    // orderings, so the correct ordering is among the candidates to promote).
    if let Some(ks) = cfg.proteome_kmers.as_deref().filter(|_| cfg.proteome_weight != 0.0) {
        for entry in scored.iter_mut() {
            let unseen = ks.unseen_count(&path_bases(entry.4)) as f64;
            entry.0 -= cfg.proteome_weight * unseen;
        }
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    prof::stop(&prof::RERANK, _t);

    let best_spec = scored.first().map(|x| x.1);
    let second_spec = scored.get(1).map(|x| x.1);

    // Residue masses of the reported top-1 backbone, tracked through refinement so
    // bidirectional consensus can be computed on the final call.
    let mut top_residues: Vec<f64> = scored
        .first()
        .map(|x| x.4.edges.iter().flat_map(|e| e.residues.iter().map(|r| r.mass)).collect())
        .unwrap_or_default();

    let mut candidates: Vec<Candidate> = Vec::new();
    for (i, (rank, spec, matched, tot, p)) in scored.iter().enumerate() {
        let runner_up = if i == 0 { second_spec } else { best_spec };
        let conf = if cfg.rerank {
            rerank_confidence(*spec, runner_up, *matched, *tot)
        } else {
            confidence(*spec, runner_up, p.residue_len())
        };
        let mut c = make_candidate(p, conf, Vec::new(), ResultKind::FullPeptide);
        c.score = *rank;
        // Per-residue confidence from bidirectional (b/y) consensus. The top-1's
        // value is always recomputed from `top_residues` after refinement, so
        // skip the (expensive, two-ladder) scan here for i==0 — a flat placeholder
        // is enough and the final block overwrites it.
        if i == 0 {
            c.residue_confidence = vec![conf as f32; p.residue_len()];
        } else {
            let res: Vec<f64> = p.edges.iter().flat_map(|e| e.residues.iter().map(|r| r.mass)).collect();
            c.residue_confidence =
                bidirectional_residue_confidence(&clean.peaks, &res, &cfg.model, total, cfg.scoring.tolerance, conf);
        }
        candidates.push(c);
    }

    // Refinement: re-spell the reranker's top peptide's ambiguous mass segments
    // by local fragment evidence (the local re-spell fixes near-misses the global
    // reranker cannot separate). Selecting *across* candidates by spectral score
    // was measured worse — refinement makes wrong backbones fit locally too, so
    // only the trained reranker can choose between them; we refine its #1.
    let _t = prof::start();
    if cfg.refine && !candidates.is_empty() {
        let ctx = RefineCtx {
            peaks: &clean.peaks,
            model: &cfg.model,
            total,
            tol: cfg.scoring.tolerance,
            alphabet: &cfg.alphabet,
            max_seg_res: REFINE_MAX_SEG_RES,
            max_seg_mass: REFINE_MAX_SEG_MASS,
            arr_cache: std::cell::RefCell::new(std::collections::HashMap::new()),
            sums: SumTable::of(&cfg.alphabet),
        };
        // Refine the top-M backbones and re-rank the refined sequences. The
        // default is M=10.
        // Refinement breadth and gate come from the config (refine_m / refine_gate);
        // env vars override for ad-hoc experiments.
        let m = std::env::var("DN_REFINE_M").ok().and_then(|v| v.parse().ok()).unwrap_or(cfg.refine_m).clamp(1, scored.len());
        // Gated refinement: the expensive multi-candidate competition only helps
        // when the reranker is *unsure* which backbone wins. When the top-1/top-2
        // margin is large, the answer is already decided — refine only the top-1
        // (cheap segment re-spell) and skip the other M-1 refine+rerank passes.
        let gate = std::env::var("DN_REFINE_GATE").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(cfg.refine_gate);
        let m = if scored.len() >= 2 && (scored[0].0 - scored[1].0) >= gate { 1 } else { m };
        // Refine each of the top-M backbones, then re-rank the refined sequences
        // with the TRAINED reranker (the only thing that can choose between
        // candidates) — refinement can snap a mis-ranked backbone onto the truth.
        let mut best: Option<(f64, Vec<dn_core::ResidueLabel>)> = None;
        // Seed with the UN-refined #1 (its score already carries the proteome
        // penalty), so refine can only win if it doesn't worsen the proteome fit —
        // refine must not re-spell a bridged gap away from the proteome's choice.
        // `refine_keep_margin` seeds it too, handicapped by that margin.
        let proteome_on = cfg.proteome_kmers.is_some() && cfg.proteome_weight != 0.0;
        let keep_margin =
            if proteome_on { Some(0.0) } else { cfg.refine_keep_margin.filter(|_| cfg.rerank_model.is_some()) };
        if let Some(margin) = keep_margin {
            let seq0: Vec<dn_core::ResidueLabel> =
                scored[0].4.edges.iter().flat_map(|e| e.residues.iter().cloned()).collect();
            best = Some((scored[0].0 - margin, seq0));
        }
        for (dp_rank, (_, _, _, _, p)) in scored.iter().take(m).enumerate() {
            let start: Vec<dn_core::ResidueLabel> =
                p.edges.iter().flat_map(|e| e.residues.iter().cloned()).collect();
            let (seq, lin) = refine_to_fixpoint(start, &ctx, &cfg.model, total, cfg.scoring.tolerance, cfg.scoring.fragment_accuracy_ppm);
            let res: Vec<f64> = seq.iter().map(|r| r.mass).collect();
            let score = if let Some(rm) = cfg.rerank_model.as_deref() {
                let st = spectral_match(&clean.peaks, &res, &cfg.model, total, cfg.scoring.tolerance, cfg.scoring.fragment_accuracy_ppm);
                let path = path_from_residues(&seq, p.score);
                let feats = candidate_feature_vec(
                    &clean.peaks, &spec.peaks, &st, &path, dp_rank, p.score, best_dp, &res,
                    cfg, total, spec.precursor_charge, &mut candidate_cache,
                );
                rm.predict_raw(&feats)
            } else {
                lin
            };
            // Keep refine consistent with the organism-aware penalty, so it can't
            // re-spell a bridged gap to a proteome-absent ordering.
            let score = if let Some(ks) = cfg.proteome_kmers.as_deref().filter(|_| cfg.proteome_weight != 0.0) {
                let bases: Vec<char> = seq.iter().map(|r| r.symbol.chars().next().unwrap_or('X')).collect();
                score - cfg.proteome_weight * ks.unseen_count(&bases) as f64
            } else {
                score
            };
            if best.as_ref().map(|(bs, _)| score > *bs).unwrap_or(true) {
                best = Some((score, seq));
            }
        }
        if let Some((_, seq)) = best {
            let c0 = &mut candidates[0];
            c0.residue_confidence = vec![c0.confidence as f32; seq.len()];
            c0.peptide = seq.iter().map(|r| r.symbol.clone()).collect();
            top_residues = seq.iter().map(|r| r.mass).collect();
        }
    }
    prof::stop(&prof::REFINE, _t);

    // Confidence from the trained reranker. The hand-built spectral confidence is
    // a weak correctness signal; the reranker's own score (how strongly it judged
    // the winner to be the true peptide) plus its margin to the runner-up
    // calibrate far better — at 10% coverage, peptide precision rises 68%→83%.
    // Only the rank order matters for precision–coverage, so a logistic squash of
    // (½·score + ½·margin) suffices. Applied to the reported top-1 when a reranker
    // is active; the hand-built confidence remains the fallback.
    if !candidates.is_empty() && cfg.rerank_model.is_some() {
        let s0 = scored.first().map(|x| x.0).unwrap_or(0.0);
        let margin = scored.get(1).map(|x| s0 - x.0).unwrap_or(8.0);
        let z = 0.5 * s0 + 0.5 * margin;
        candidates[0].confidence = 1.0 / (1.0 + (-z).exp());
    }

    // Bidirectional consensus: re-derive the top-1's per-residue confidence from
    // two-ladder cleavage agreement. Flags interior residues localized by only one
    // ion series (or none) without changing the call — refinement otherwise
    // flattens residue confidence to the scalar peptide confidence.
    if let Some(c0) = candidates.first_mut() {
        if c0.kind == ResultKind::FullPeptide && !top_residues.is_empty() {
            c0.residue_confidence = bidirectional_residue_confidence(
                &clean.peaks,
                &top_residues,
                &cfg.model,
                total,
                cfg.scoring.tolerance,
                c0.confidence,
            );
        }
    }

    // Full peptides are already in rerank order. Tags (different score scale)
    // are appended after, sorted among themselves.
    let best_conf = candidates.first().map(|c| c.confidence).unwrap_or(0.0);
    let need_tags = cfg.emit_tags && (candidates.is_empty() || best_conf < cfg.min_peptide_confidence);
    if need_tags {
        let graph = graph.unwrap_or_else(|| scored_graph(&cfg.scoring));
        let mut tags: Vec<Candidate> = search_tags(&graph, cfg.k, cfg.tag_min_len)
            .iter()
            .map(|p| {
                let conf = confidence(p.score, None, p.residue_len());
                let n_term_gap = graph.nodes[*p.nodes.first().unwrap()].mass;
                let c_term_gap = graph.total_residue_mass - graph.nodes[*p.nodes.last().unwrap()].mass;
                make_candidate(p, conf, per_residue_confidence(&graph, p), ResultKind::Tag { n_term_gap, c_term_gap })
            })
            .collect();
        tags.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        candidates.extend(tags);
    }

    SequencingResult {
        spectrum_id: spec.id.clone(),
        precursor_mz: spec.precursor_mz,
        precursor_charge: spec.precursor_charge,
        candidates,
    }
}

fn make_candidate(p: &Path, conf: f64, residue_confidence: Vec<f32>, kind: ResultKind) -> Candidate {
    Candidate {
        peptide: p.peptide(),
        score: p.score,
        confidence: conf,
        residue_confidence,
        kind,
    }
}

/// Sequence many spectra in parallel (rayon). Order of input is preserved.
///
/// Spectra are dispatched heaviest-first (by peak count, a cheap cost proxy) so
/// the expensive ones start early and rayon's work-stealing balances the cheap
/// remainder around them — this shrinks the load-imbalance tail where a few
/// cores idle waiting on one long-running spectrum. Output order matches input.
pub fn sequence_all(spectra: &[Spectrum], cfg: &EngineConfig) -> Vec<SequencingResult> {
    let mut order: Vec<usize> = (0..spectra.len()).collect();
    order.sort_unstable_by_key(|&i| std::cmp::Reverse(spectra[i].peaks.len()));

    let mut out: Vec<(usize, SequencingResult)> = order
        .par_iter()
        .map(|&i| (i, sequence_one(&spectra[i], cfg)))
        .collect();
    out.sort_unstable_by_key(|&(i, _)| i);
    out.into_iter().map(|(_, r)| r).collect()
}
