//! feature-row dumps consumed by the offline model trainers

use super::*;

/// Oracle diagnostic: score nodes by GROUND TRUTH (real cleavage = +5, else -5),
/// then run the normal graph search. Returns the candidate peptides (DP order).
/// This isolates whether the graph + DP + edges can recover the truth GIVEN a
/// perfect node scorer — i.e. whether the remaining accuracy gap is scoring
/// quality (oracle high) or a structural limit (oracle low). No model/binning.
pub fn oracle_candidates(spec: &Spectrum, cfg: &EngineConfig, truth_masses: &[f64]) -> Vec<String> {
    let clean = preprocess(spec, &cfg.alphabet, &cfg.prep);
    let mut graph = build_graph(&clean, &cfg.alphabet, &cfg.model, &cfg.scoring);
    // True internal prefix masses.
    let mut acc = 0.0;
    let mut truth_prefix: Vec<f64> = Vec::new();
    for &m in truth_masses.iter().take(truth_masses.len().saturating_sub(1)) {
        acc += m;
        truth_prefix.push(acc);
    }
    // Truth-marking uses a FIXED tight window (independent of the edge tolerance,
    // which drives match_single during graph build) so loosening edge tolerance
    // doesn't spuriously mark noise nodes as true.
    let (src, sink) = (graph.source, graph.sink);
    for (i, nd) in graph.nodes.iter_mut().enumerate() {
        if i == src || i == sink {
            nd.score = 0.0;
            continue;
        }
        let is_true = truth_prefix.iter().any(|&p| (p - nd.mass).abs() <= 0.02);
        nd.score = if is_true { 5.0 } else { -5.0 };
    }
    search_peptides_diverse(&graph, cfg.k, cfg.diversity_cap).iter().map(|p| p.peptide()).collect()
}

/// Cumulative-mass exact match (I/L-insensitive, since I/L share a mass), mirror
/// of the benchmark criterion. Used to label reranker training candidates.
pub(crate) fn is_exact_masses(pred: &[f64], truth: &[f64]) -> bool {
    pub(crate) const AA_TOL: f64 = 0.1;
    pub(crate) const PREFIX_TOL: f64 = 0.5;
    if pred.len() != truth.len() {
        return false;
    }
    let (mut ap, mut tp) = (0.0, 0.0);
    for (a, b) in pred.iter().zip(truth) {
        ap += a;
        tp += b;
        if (a - b).abs() >= AA_TOL || (ap - tp).abs() >= PREFIX_TOL {
            return false;
        }
    }
    true
}

/// Labelled reranker training rows for one spectrum: one row per k-best candidate
/// (generated with the same node/edge scorers as inference), labelled `1` iff the
/// candidate is the exact peptide.
pub fn candidate_training_rows(spec: &Spectrum, cfg: &EngineConfig, truth_masses: &[f64]) -> Vec<(Vec<f32>, f32)> {
    let clean = preprocess(spec, &cfg.alphabet, &cfg.prep);
    let group = cfg.groups.as_deref().and_then(|d| d.group(&spec.id, cfg.model.total_residue_mass(spec.precursor_neutral_mass()), spec.precursor_charge));
    let graph = build_graph_scored(
        &clean,
        &cfg.alphabet,
        &cfg.model,
        &cfg.scoring,
        cfg.node_model.as_deref(),
        cfg.edge_model.as_deref(),
    );
    let peptides = match cfg.crf.as_deref() {
        Some(c) => c.paths(&clean, cfg, group.as_ref()),
        None => search_peptides_diverse(&graph, cfg.k, cfg.diversity_cap),
    };
    let total = graph.total_residue_mass;
    let best_dp = peptides.first().map(|p| p.score).unwrap_or(0.0);
    let mut candidate_cache = CandidateCache { group, ..Default::default() };
    candidate_cache.prepare_fragments(cfg, spec, &peptides);
    let mut out = Vec::with_capacity(peptides.len());
    for (dp_rank, p) in peptides.iter().enumerate() {
        let res: Vec<f64> = p.edges.iter().flat_map(|e| e.residues.iter().map(|r| r.mass)).collect();
        let st = spectral_match(&clean.peaks, &res, &cfg.model, total, cfg.scoring.tolerance, cfg.scoring.fragment_accuracy_ppm);
        let feats = candidate_feature_vec(
            &clean.peaks, &spec.peaks, &st, p, dp_rank, p.score, best_dp, &res, cfg, total,
            spec.precursor_charge, &mut candidate_cache,
        );
        let label = f32::from(u8::from(is_exact_masses(&res, truth_masses)));
        out.push((feats, label));
    }
    out
}

/// Labelled node-scorer training rows for one spectrum (preprocess + graph +
/// per-node features/labels). See [`dn_graph::dump_node_training`].
pub fn node_training_rows(spec: &Spectrum, cfg: &EngineConfig, truth_masses: &[f64]) -> Vec<(Vec<f32>, f32)> {
    let clean = preprocess(spec, &cfg.alphabet, &cfg.prep);
    dn_graph::dump_node_training(&clean, &cfg.alphabet, &cfg.model, &cfg.scoring, truth_masses)
        .into_iter()
        .map(|(f, l)| (f, l as f32))
        .collect()
}

/// Stable feature names for the node scorer, aligned to [`node_training_rows`].
pub fn node_feature_names() -> Vec<String> {
    dn_graph::features::feature_names()
}

/// Labelled edge-scorer training rows for one spectrum. See
/// [`dn_graph::dump_edge_training`].
pub fn edge_training_rows(spec: &Spectrum, cfg: &EngineConfig, truth_masses: &[f64]) -> Vec<(Vec<f32>, f32)> {
    let clean = preprocess(spec, &cfg.alphabet, &cfg.prep);
    dn_graph::dump_edge_training(&clean, &cfg.alphabet, &cfg.model, &cfg.scoring, truth_masses)
        .into_iter()
        .map(|(f, l)| (f, l as f32))
        .collect()
}

/// Stable feature names for the edge scorer, aligned to [`edge_training_rows`].
pub fn edge_feature_names() -> Vec<String> {
    dn_graph::features::edge_feature_names()
}

/// Feature names for the fragment-intensity model.
pub fn intensity_feature_names() -> Vec<String> {
    dn_graph::features::intensity_feature_names()
}

/// Training rows for the fragment-intensity model: one row per (true cleavage,
/// ion type) with local-sequence features and the observed normalized intensity
/// as the regression target. Trained only on ground-truth peptides so it learns
/// the correct sequence → intensity mapping.
pub fn intensity_training_rows(spec: &Spectrum, cfg: &EngineConfig, truth_masses: &[f64]) -> Vec<(Vec<f32>, f32)> {
    use dn_core::mass::WATER;
    let clean = preprocess(spec, &cfg.alphabet, &cfg.prep);
    let l = truth_masses.len();
    if l < 2 {
        return Vec::new();
    }
    // Base residue chars of the truth peptide (parse from its annotation).
    let bases: Vec<char> = match &spec.ground_truth {
        Some(s) => truth_bases(s),
        None => return Vec::new(),
    };
    if bases.len() != l {
        return Vec::new();
    }
    let total = cfg.model.total_residue_mass(spec.precursor_neutral_mass());
    let max_int = clean.peaks.iter().map(|p| p.intensity).fold(0.0f32, f32::max).max(1.0) as f64;
    let z = spec.precursor_charge;
    let mut buf = vec![0.0f32; dn_graph::INTENSITY_N_FEATURES];
    let mut out = Vec::new();
    let mut prefix = 0.0;
    for k in 1..l {
        prefix += truth_masses[k - 1];
        let suffix = total - prefix;
        for is_y in [false, true] {
            intensity_features(&bases, k, is_y, z, &mut buf);
            let neutral = if is_y { suffix + WATER + cfg.model.cterm_mod } else { prefix + cfg.model.nterm_mod };
            let target = best_match(&clean.peaks, neutral, cfg.scoring.tolerance)
                .map(|i| i as f64 / max_int)
                .unwrap_or(0.0) as f32;
            out.push((buf.clone(), target));
        }
    }
    out
}

/// Parse the base residue characters from a ground-truth peptide annotation,
/// ignoring modification brackets (`M[+15.99]` → `M`).
pub(crate) fn truth_bases(pep: &str) -> Vec<char> {
    let mut out = Vec::new();
    let mut chars = pep.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_ascii_alphabetic() {
            out.push(c);
        } else if c == '[' || c == '(' {
            let close = if c == '[' { ']' } else { ')' };
            for d in chars.by_ref() {
                if d == close {
                    break;
                }
            }
        }
    }
    out
}
