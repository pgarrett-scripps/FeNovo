//! reconstructability / provenance / true-path analyses

use super::*;

/// Top full-length peptide for a spectrum: (rerank score, confidence, sequence).
/// Used by the decoy-spectrum FDR. NOTE: the confidence is cross-spectrum
/// comparable (coverage-calibrated, [0,1]); the raw score is NOT (it scales with
/// absolute intensity), so FDR competition must use the confidence.
pub fn top_peptide_score(spec: &Spectrum, cfg: &EngineConfig) -> Option<(f64, f64, String)> {
    let res = sequence_one(spec, cfg);
    res.candidates
        .into_iter()
        .find(|c| c.kind == ResultKind::FullPeptide)
        .map(|c| (c.score, c.confidence, c.peptide))
}

/// Diagnostic: can the ground-truth peptide even be reconstructed from the graph?
/// Builds the same graph the search uses and checks how many of the truth's
/// internal prefix masses are present as nodes — distinguishing "scoring picked
/// wrong" (path present) from "path not in graph" (coverage problem).
#[derive(Debug, Clone, Copy)]
pub struct Reconstructability {
    /// Internal prefix masses required (peptide length − 1).
    pub internal: usize,
    /// How many are present as graph nodes.
    pub present: usize,
    /// Longest run of consecutive missing internal nodes (0 = single-edge path
    /// exists; ≤1 = reconstructable with pair/bridge edges).
    pub max_missing_run: usize,
}

/// Node provenance of the top-1 path — for diagnosing whether decoy paths lean
/// on "single-hypothesis" (b-only or y-only) nodes that the b/y duplication
/// injects, vs "complementary" nodes (both b and y agree, almost certainly real).
#[derive(Debug, Clone, Copy, Default)]
pub struct PathProvenance {
    /// Internal path nodes (excludes source/sink).
    pub internal: usize,
    /// Supported by both an N- and a C-terminal ion (complementary).
    pub complementary: usize,
    /// Supported by an N-terminal ion only.
    pub n_only: usize,
    /// Supported by a C-terminal ion only.
    pub c_only: usize,
    /// Pair (gap-bridge) edges on the path.
    pub bridges: usize,
}

/// Compute the top-1 (reranked) peptide and its node provenance for one spectrum.
pub fn top1_provenance(spec: &Spectrum, cfg: &EngineConfig) -> Option<(String, PathProvenance)> {
    let clean = preprocess(spec, &cfg.alphabet, &cfg.prep);
    let graph = build_graph_scored(&clean, &cfg.alphabet, &cfg.model, &cfg.scoring, cfg.node_model.as_deref(), cfg.edge_model.as_deref());
    let peptides = search_peptides_diverse(&graph, cfg.k, cfg.diversity_cap);
    if peptides.is_empty() {
        return None;
    }
    let total = graph.total_residue_mass;
    let mut scored: Vec<(f64, &Path)> = peptides
        .iter()
        .map(|p| {
            let s = if cfg.rerank { rerank_score(&clean.peaks, spec, p, cfg, total).0 } else { p.score };
            (s, p)
        })
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let best = scored[0].1;

    let mut prov = PathProvenance::default();
    let nodes = &best.nodes;
    if nodes.len() > 2 {
        for &idx in &nodes[1..nodes.len() - 1] {
            let nd = &graph.nodes[idx];
            prov.internal += 1;
            if nd.from_n && nd.from_c {
                prov.complementary += 1;
            } else if nd.from_n {
                prov.n_only += 1;
            } else {
                prov.c_only += 1;
            }
        }
    }
    prov.bridges = best.edges.iter().filter(|e| e.bridged).count();
    Some((best.peptide(), prov))
}

/// Diagnostic: of the truth cleavages whose main b/y ion is absent, how many
/// have a neutral-loss peak (−H2O / −NH3 off b or y) present? Quantifies whether
/// modelling neutral losses would recover missing nodes (raise the ceiling).
#[derive(Debug, Clone, Copy, Default)]
pub struct NeutralLossRecovery {
    pub internal: usize,
    /// Cleavages whose main b or y ion is present.
    pub main_present: usize,
    /// Cleavages with no main ion but a neutral-loss satellite present.
    pub loss_only: usize,
}

pub fn neutral_loss_recovery(spec: &Spectrum, cfg: &EngineConfig, truth_masses: &[f64]) -> NeutralLossRecovery {
    use dn_core::mass::WATER;
    pub(crate) const NH3: f64 = 17.026_549;
    let clean = preprocess(spec, &cfg.alphabet, &cfg.prep);
    let total = cfg.model.total_residue_mass(spec.precursor_neutral_mass());
    let peaks: Vec<f64> = clean.peaks.iter().map(|p| p.neutral_mass).collect(); // ascending
    let tol = cfg.scoring.tolerance;
    let present = |m: f64| -> bool {
        if m <= 0.0 {
            return false;
        }
        let w = tol.window(m);
        let lo = peaks.partition_point(|&x| x < m - w);
        lo < peaks.len() && peaks[lo] <= m + w
    };

    let losses = [WATER, NH3];
    let n = truth_masses.len();
    let mut acc = 0.0;
    let mut out = NeutralLossRecovery::default();
    for &r in truth_masses.iter().take(n.saturating_sub(1)) {
        acc += r;
        out.internal += 1;
        let b = acc + cfg.model.nterm_mod; // b neutral fragment mass
        let y = (total - acc) + WATER + cfg.model.cterm_mod; // y neutral fragment mass
        if present(b) || present(y) {
            out.main_present += 1;
        } else if losses.iter().any(|&l| present(b - l) || present(y - l)) {
            out.loss_only += 1;
        }
    }
    out
}

/// Check truth reconstructability for one spectrum given its truth residue masses.
pub fn reconstructability(spec: &Spectrum, cfg: &EngineConfig, truth_masses: &[f64]) -> Reconstructability {
    let clean = preprocess(spec, &cfg.alphabet, &cfg.prep);
    let graph = build_graph(&clean, &cfg.alphabet, &cfg.model, &cfg.scoring);
    let nodes: Vec<f64> = graph.nodes.iter().map(|n| n.mass).collect(); // ascending

    // Use the *fragment* tolerance (how edges actually match), not the strict
    // node-merge tolerance, so this reflects real path formability.
    let tol = cfg.scoring.tolerance;
    let node_present = |mass: f64| -> bool {
        let w = tol.window(mass);
        let lo = nodes.partition_point(|&m| m < mass - w);
        lo < nodes.len() && nodes[lo] <= mass + w
    };

    let n = truth_masses.len();
    let mut acc = 0.0;
    let (mut present, mut internal, mut run, mut max_run) = (0usize, 0usize, 0usize, 0usize);
    for &m in truth_masses.iter().take(n.saturating_sub(1)) {
        acc += m; // prefix after this residue
        internal += 1;
        if node_present(acc) {
            present += 1;
            run = 0;
        } else {
            run += 1;
            max_run = max_run.max(run);
        }
    }
    Reconstructability { internal, present, max_missing_run: max_run }
}

/// Why a reconstructable-but-missed (beam-loss) truth failed to reach the top-k,
/// separating the two additive-beam failure modes from a spelling failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruePathClass {
    /// The truth's node path scores in the top-k but was pruned before completing
    /// (greedy per-node beam dropped it early) — an A*/lookahead/anchoring fix.
    Evicted,
    /// The truth's node path completes but ≥k decoy full paths outscore it — the
    /// additive objective ranks it out (a scoring-objective / normalization fix).
    Outranked,
    /// No node path spells the true residues (missing node or a gap the graph's
    /// edges spell isobarically differently) — coverage / gap-spelling, not search.
    NotFormable,
}

#[derive(Debug, Clone, Copy)]
pub struct TruePathDiag {
    pub class: TruePathClass,
    /// The true path needs a bridged (missing-node) gap at the N- or C-terminus.
    pub terminal_bridge: bool,
    /// ... or in the interior.
    pub interior_bridge: bool,
    /// Cumulative additive score of the true path (comparable to `Path::score`);
    /// `NEG_INFINITY` when not formable.
    pub true_score: f64,
    /// How many returned k-best full paths outscore the true path.
    pub outscored_by: usize,
}

/// The scored spectrum graph the force-the-true-path diagnostic classifies
/// against (and the search walks). Exposed so an independent check can
/// enumerate paths over exactly the same graph.
pub fn diagnostic_graph(spec: &Spectrum, cfg: &EngineConfig) -> dn_graph::SpectrumGraph {
    let clean = preprocess(spec, &cfg.alphabet, &cfg.prep);
    build_graph_scored(
        &clean, &cfg.alphabet, &cfg.model, &cfg.scoring, cfg.node_model.as_deref(), cfg.edge_model.as_deref(),
    )
}

/// Force-the-true-path diagnostic. Rebuilds the SAME scored graph the search uses,
/// spells the truth as an explicit node path, scores it with the identical additive
/// rule (`Σ edge.weight + dest.score`, seeded at the source), and classifies why a
/// reconstructable truth was missed. Assumes the truth is reconstructable (caller
/// gates on that); returns `NotFormable` when the true residues can't be spelled.
pub fn true_path_diagnostic(spec: &Spectrum, cfg: &EngineConfig, truth_masses: &[f64]) -> TruePathDiag {
    let not_formable = |terminal: bool, interior: bool| TruePathDiag {
        class: TruePathClass::NotFormable,
        terminal_bridge: terminal,
        interior_bridge: interior,
        true_score: f64::NEG_INFINITY,
        outscored_by: 0,
    };
    let graph = diagnostic_graph(spec, cfg);
    let n = truth_masses.len();

    // Does an edge label spell exactly these residue masses in order? Compares
    // against the graph's residue table (which carries static + variable mods), so
    // `truth_masses` must be in the same modded space.
    // Per-residue tolerance matches the benchmark's AA_TOL (0.1 Da), so "formable"
    // aligns with what the accuracy metric counts as spelling the truth.
    let label_matches = |label: EdgeLabel, seg: &[f64]| -> bool {
        let idxs = label.indices();
        idxs.len() == seg.len()
            && idxs.iter().zip(seg).all(|(&idx, &m)| (graph.residues[idx as usize].mass - m).abs() < 0.1)
    };

    // Truth-guided forward DP over states (node, truth_position): the best-scoring
    // way to reach `node` having spelled the first `p` true residues. Robust to
    // node-mass ambiguity (tries every edge that spells the true residues) and to
    // bridged gaps (pair/triple edges advance `p` by 2/3). `best[p]` maps node ->
    // (score, needed a terminal/interior bridge to get here).
    use std::collections::HashMap;
    let mut best: Vec<HashMap<usize, (f64, bool, bool)>> = vec![HashMap::new(); n + 1];
    best[0].insert(graph.source, (graph.nodes[graph.source].score, false, false));
    for p in 0..n {
        if best[p].is_empty() {
            continue;
        }
        let frontier: Vec<(usize, (f64, bool, bool))> = best[p].iter().map(|(&k, &v)| (k, v)).collect();
        for (node, (sc, term, intr)) in frontier {
            for edge in &graph.adj[node] {
                let len = edge.label.indices().len();
                if p + len > n || !label_matches(edge.label, &truth_masses[p..p + len]) {
                    continue;
                }
                // A bridge (len>1) skips missing nodes; flag whether it sits at a
                // terminus (spells the first or last residues) or the interior.
                let (mut t, mut ii) = (term, intr);
                if len > 1 {
                    if p == 0 || p + len == n {
                        t = true;
                    } else {
                        ii = true;
                    }
                }
                let ns = sc + edge.weight + graph.nodes[edge.to].score;
                let slot = best[p + len].entry(edge.to).or_insert((f64::NEG_INFINITY, t, ii));
                if ns > slot.0 {
                    *slot = (ns, t, ii);
                }
            }
        }
    }

    // Formable iff we reached the sink having spelled all n residues.
    let Some(&(true_score, terminal_bridge, interior_bridge)) = best[n].get(&graph.sink) else {
        return not_formable(false, false);
    };

    // Rank its score against the real k-best output (no DP prior: the ML config's
    // search uses none, so scores are directly comparable to Path::score).
    let paths = search_peptides_diverse(&graph, cfg.k, cfg.diversity_cap);
    let outscored_by = paths.iter().filter(|p| p.score > true_score).count();
    // ≥k survivors beat it => ranks past k regardless of pruning => outranked.
    // Fewer than k beat it yet it's absent from the output => pruned => evicted.
    let class = if outscored_by >= cfg.k {
        TruePathClass::Outranked
    } else {
        TruePathClass::Evicted
    };
    TruePathDiag { class, terminal_bridge, interior_bridge, true_score, outscored_by }
}
