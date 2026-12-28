//! `dn-graph` — spectrum-graph construction.
//!
//! Every observed peak is converted, under each configured ion series and
//! charge, into the *prefix residue mass* it would imply (C-terminal series are
//! folded into N-terminal coordinates). Nearby implied masses are merged into
//! nodes whose score is the accumulated peak evidence. Directed edges connect
//! nodes whose mass gap equals a residue mass — or, optionally, a residue pair
//! to bridge a single missing peak. Edges reference residues *by index* into the
//! graph's residue table, so modified residues (e.g. `M[+15.9949]`) are spelled
//! naturally. The result is a DAG ordered by mass; a highest-scoring source→sink
//! path spells the peptide.

use dn_core::aa::Alphabet;
use dn_core::{IonModel, ProcessedSpectrum, ResidueLabel, ScoringConfig, Terminus, Tolerance};

pub mod features;
pub mod model;

pub use features::{
    edge_features, intensity_features, FeatureCtx, EDGE_N_FEATURES, INTENSITY_N_FEATURES, N_FEATURES,
};
pub use model::{aa_class, GbdtModel, IntMap, KmerSet};

/// What an edge spells: indices into [`SpectrumGraph::residues`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EdgeLabel {
    Single(u32),
    Pair(u32, u32),
    Triple(u32, u32, u32),
}

impl EdgeLabel {
    /// Residue-table indices spelled by this edge, N->C order.
    pub fn indices(&self) -> Vec<u32> {
        match *self {
            EdgeLabel::Single(a) => vec![a],
            EdgeLabel::Pair(a, b) => vec![a, b],
            EdgeLabel::Triple(a, b, c) => vec![a, b, c],
        }
    }
    /// True if this edge bridges more than one residue (pair or triple) — a
    /// "gap-bridge" that skips one or more missing cleavage nodes.
    pub fn is_bridge(&self) -> bool {
        !matches!(self, EdgeLabel::Single(_))
    }
}

/// A directed edge to `to`, spelling `label`, contributing `weight` to a path.
#[derive(Debug, Clone, Copy)]
pub struct Edge {
    pub to: usize,
    pub label: EdgeLabel,
    pub weight: f64,
}

/// A node = a candidate prefix residue mass with accumulated evidence.
#[derive(Debug, Clone)]
pub struct Node {
    pub mass: f64,
    pub score: f64,
    pub from_n: bool,
    pub from_c: bool,
    /// A peakless anchor node (e.g. a tryptic C-terminal K/R cleavage) inserted
    /// by digest priors rather than spectral evidence. Scored by a fixed digest
    /// score, not the peak-based node scorer.
    pub is_virtual: bool,
}

/// The spectrum graph: nodes sorted ascending by mass (index order is a valid
/// topological order), outgoing adjacency per node, and the residue table edges
/// index into.
#[derive(Debug, Clone)]
pub struct SpectrumGraph {
    pub nodes: Vec<Node>,
    pub adj: Vec<Vec<Edge>>,
    pub residues: Vec<ResidueLabel>,
    pub source: usize,
    pub sink: usize,
    pub total_residue_mass: f64,
}

impl SpectrumGraph {
    /// Resolve a residue-table index to its label.
    pub fn residue(&self, idx: u32) -> &ResidueLabel {
        &self.residues[idx as usize]
    }
}

struct RawNode {
    mass: f64,
    score: f64,
    from_n: bool,
    from_c: bool,
}

/// Build a spectrum graph from a preprocessed (decharged, neutral-space)
/// spectrum, using the hand-tuned additive node score.
pub fn build_graph(
    spec: &ProcessedSpectrum,
    alphabet: &Alphabet,
    model: &IonModel,
    cfg: &ScoringConfig,
) -> SpectrumGraph {
    build_graph_scored(spec, alphabet, model, cfg, None, None)
}

/// Build a spectrum graph, optionally replacing the hand-tuned node score with a
/// trained `P(real cleavage site)` from `node_scorer`, and/or the edge weight
/// with a trained `P(correct residue)` from `edge_scorer` (both log-odds). When
/// a node scorer is supplied the per-node intensity sum, `peak_bonus`,
/// `complementary_bonus`, and ladder support are bypassed — the tree subsumes
/// them. When an edge scorer is supplied, single-residue edge weights become its
/// log-odds; pair (bridge) edges keep the `pair_penalty`.
pub fn build_graph_scored(
    spec: &ProcessedSpectrum,
    alphabet: &Alphabet,
    model: &IonModel,
    cfg: &ScoringConfig,
    node_scorer: Option<&GbdtModel>,
    edge_scorer: Option<&GbdtModel>,
) -> SpectrumGraph {
    build(spec, alphabet, model, cfg, node_scorer, edge_scorer, true)
}

/// Total residue mass and ascending node masses of the graph [`build_graph`] would
/// return, without scoring nodes or building edges.
pub fn node_masses(spec: &ProcessedSpectrum, alphabet: &Alphabet, model: &IonModel, cfg: &ScoringConfig) -> (f64, Vec<f64>) {
    let g = build(spec, alphabet, model, cfg, None, None, false);
    (g.total_residue_mass, g.nodes.iter().map(|n| n.mass).collect())
}

fn build(
    spec: &ProcessedSpectrum,
    alphabet: &Alphabet,
    model: &IonModel,
    cfg: &ScoringConfig,
    node_scorer: Option<&GbdtModel>,
    edge_scorer: Option<&GbdtModel>,
    with_edges: bool,
) -> SpectrumGraph {
    let total = model.total_residue_mass(spec.precursor_neutral_mass);
    let max_intensity = spec.max_intensity() as f64;

    // 1. Project every (already decharged) peak into prefix-mass space. Each peak
    //    is interpreted under each ion series ("is it a b? a y?"); charge was
    //    already resolved in dn-prep. The prefix per (peak, series):
    let series_prefix: Vec<Vec<f64>> = spec
        .peaks
        .iter()
        .map(|peak| model.series.iter().map(|s| model.neutral_to_prefix(s, peak.neutral_mass, total)).collect())
        .collect();

    // Optionally keep only the single best-connected series per peak (the
    // ion-type analogue of charge resolution); otherwise keep all series.
    let chosen: Vec<Vec<bool>> = if cfg.prune_ion_type {
        choose_best_series(&series_prefix, alphabet, cfg.tolerance)
    } else {
        series_prefix.iter().map(|v| vec![true; v.len()]).collect()
    };

    // Tier-1 per-peak features: local density (count within ±window) and local
    // intensity rank (1/(1+rank) within window).
    let density = local_counts(&spec.peaks, 50.0);
    let rankw = local_rank_weight(&spec.peaks, 56.0);

    let mut raw: Vec<RawNode> = Vec::with_capacity(spec.peaks.len() * model.series.len() + 2);
    for (pi, peak) in spec.peaks.iter().enumerate() {
        let intensity_term = if cfg.rank_intensity {
            rankw[pi]
        } else {
            (peak.intensity as f64 / max_intensity).clamp(0.0, 1.0)
        };
        let density_factor = 1.0 / (1.0 + cfg.density_weight * density[pi]);
        let peak_weight = cfg.intensity_weight * intensity_term * density_factor;
        for (si, series) in model.series.iter().enumerate() {
            if !chosen[pi][si] {
                continue;
            }
            let prefix = series_prefix[pi][si];
            if prefix <= alphabet.min_mass * 0.5 || prefix >= total - alphabet.min_mass * 0.5 {
                continue;
            }
            let contribution = peak_weight * series.weight;
            raw.push(RawNode {
                mass: prefix,
                score: contribution,
                from_n: series.terminus == Terminus::N,
                from_c: series.terminus == Terminus::C,
            });
        }
    }

    // 2. Merge nearby raw nodes into final nodes (intensity-weighted mass).
    raw.sort_by(|a, b| a.mass.partial_cmp(&b.mass).unwrap_or(std::cmp::Ordering::Equal));
    let mut nodes: Vec<Node> = Vec::with_capacity(raw.len() + 2);
    nodes.push(Node { mass: 0.0, score: 0.0, from_n: true, from_c: false, is_virtual: false });

    let mut i = 0;
    while i < raw.len() {
        let mut j = i + 1;
        let mut sum_w = raw[i].score.max(1e-9);
        let mut sum_mw = raw[i].mass * sum_w;
        let mut score = raw[i].score;
        let mut from_n = raw[i].from_n;
        let mut from_c = raw[i].from_c;
        while j < raw.len() && cfg.node_merge_tolerance.matches(raw[i].mass, raw[j].mass) {
            let w = raw[j].score.max(1e-9);
            sum_w += w;
            sum_mw += raw[j].mass * w;
            score += raw[j].score;
            from_n |= raw[j].from_n;
            from_c |= raw[j].from_c;
            j += 1;
        }
        let mut node_score = score + cfg.peak_bonus;
        if from_n && from_c {
            node_score += cfg.complementary_bonus;
        }
        nodes.push(Node { mass: sum_mw / sum_w, score: node_score, from_n, from_c, is_virtual: false });
        i = j;
    }

    nodes.push(Node { mass: total, score: 0.0, from_n: false, from_c: true, is_virtual: false });

    // Digest prior: insert peakless terminal anchor nodes at the prefix mass of a
    // peptide whose produced terminus is a cleavage residue, so the DP can spell
    // the (highly predictable) terminal site even when its y1/b_{n-1} ions are
    // absent. For a C-side enzyme (trypsin) the anchor sits at `total − site
    // mass`; for an N-side enzyme (Asp-N) at the site mass itself. Skipped if a
    // real node already sits there. Scored by a fixed digest score (set later),
    // not the peak scorer. Generalizes the old hard-wired K/R logic.
    if cfg.cterm_digest_score > 0.0 {
        for &base in &cfg.enzyme.sites {
            if let Some(r) = alphabet.base_residue(base) {
                let m = match cfg.enzyme.side {
                    dn_core::CleavageSide::C => total - r.mass,
                    dn_core::CleavageSide::N => r.mass,
                };
                if m > alphabet.min_mass * 0.5
                    && !nodes.iter().any(|n| cfg.node_merge_tolerance.matches(n.mass, m))
                {
                    nodes.push(Node {
                        mass: m,
                        score: cfg.cterm_digest_score,
                        from_n: true,
                        from_c: true,
                        is_virtual: true,
                    });
                }
            }
        }
    }

    nodes.sort_by(|a, b| a.mass.partial_cmp(&b.mass).unwrap_or(std::cmp::Ordering::Equal));

    let source = 0;
    let sink = nodes.len() - 1;

    // Precompute per-node feature vectors once if any trained scorer is active;
    // they feed both the node scorer and the edge scorer's endpoint summaries.
    let node_feats: Option<Vec<Vec<f32>>> = if node_scorer.is_some() || edge_scorer.is_some() {
        let ctx = FeatureCtx::new(&spec.peaks, total, model, spec.precursor_charge, cfg.tolerance);
        Some(nodes.iter().map(|nd| ctx.features(nd.mass)).collect())
    } else {
        None
    };

    // Trained node scorer: overwrite each internal node's evidence score with the
    // model's log-odds that this prefix mass is a real cleavage site. Source and
    // sink stay at 0. The hand-tuned terms above are ignored in this mode.
    if let (Some(m), Some(feats)) = (node_scorer, &node_feats) {
        for (i, nd) in nodes.iter_mut().enumerate() {
            nd.score = if i == source || i == sink {
                0.0
            } else if nd.is_virtual {
                cfg.cterm_digest_score
            } else {
                m.predict_raw(&feats[i]) + cfg.node_score_offset
            };
        }
    }

    let adj = match (edge_scorer, &node_feats) {
        _ if !with_edges => Vec::new(),
        (Some(em), Some(feats)) => {
            build_edges_scored(&nodes, alphabet, cfg, em, feats, total, spec.precursor_charge)
        }
        _ => build_edges(&nodes, alphabet, cfg),
    };

    // Structural (ladder-support) scoring: boost nodes that sit in a consecutive
    // amino-acid ladder. A real cleavage node has neighbours one residue away on
    // both sides; isolated noise does not. Propagate intensity-weighted base
    // scores along single-residue edges for `ladder_hops` hops (decayed).
    if with_edges && node_scorer.is_none() && cfg.ladder_weight != 0.0 {
        apply_ladder_support(&mut nodes, &adj, cfg);
    }

    let residues = alphabet.residues.iter().map(ResidueLabel::from).collect();

    SpectrumGraph { nodes, adj, residues, source, sink, total_residue_mass: total }
}

/// Emit labelled training examples for the node scorer: one row per internal
/// graph node, as `(feature vector, label)` where `label = 1` iff the node's
/// mass coincides (within `node_merge_tolerance`) with a true internal cleavage
/// prefix mass. The graph is built exactly as at inference time, so the training
/// distribution matches what the scorer will see.
pub fn dump_node_training(
    spec: &ProcessedSpectrum,
    alphabet: &Alphabet,
    model: &IonModel,
    cfg: &ScoringConfig,
    truth_masses: &[f64],
) -> Vec<(Vec<f32>, u8)> {
    let graph = build_graph(spec, alphabet, model, cfg);
    let total = graph.total_residue_mass;

    // True internal prefix masses (exclude the full-peptide sum = sink).
    let mut acc = 0.0;
    let mut truth_prefix: Vec<f64> = Vec::new();
    for &m in truth_masses.iter().take(truth_masses.len().saturating_sub(1)) {
        acc += m;
        truth_prefix.push(acc);
    }
    // Label against the *fragment* tolerance, not the (strict) node-merge
    // tolerance: a real cleavage's node sits at the observed fragment's implied
    // prefix, which carries the fragment's 5-20 ppm mass error. Labelling at the
    // merge tolerance (a few ppm) would mark most true cleavages negative.
    let tol = cfg.tolerance;
    let is_true = |mass: f64| truth_prefix.iter().any(|&p| (p - mass).abs() <= tol.window(mass));

    let ctx = FeatureCtx::new(&spec.peaks, total, model, spec.precursor_charge, cfg.tolerance);
    let mut out = Vec::with_capacity(graph.nodes.len());
    for (i, nd) in graph.nodes.iter().enumerate() {
        if i == graph.source || i == graph.sink {
            continue;
        }
        let label = u8::from(is_true(nd.mass));
        out.push((ctx.features(nd.mass), label));
    }
    out
}

/// Emit labelled training examples for the edge (residue) scorer: one row per
/// single-residue graph edge, labelled `1` iff the edge connects two
/// *consecutive* true cleavage sites (so the spelled residue is the true one).
/// Source (mass 0) and sink (full residue mass) bound the true ladder.
pub fn dump_edge_training(
    spec: &ProcessedSpectrum,
    alphabet: &Alphabet,
    model: &IonModel,
    cfg: &ScoringConfig,
    truth_masses: &[f64],
) -> Vec<(Vec<f32>, u8)> {
    let graph = build_graph(spec, alphabet, model, cfg);
    let total = graph.total_residue_mass;

    // Augmented true ladder: 0 (source), each internal prefix, total (sink).
    let mut aug: Vec<f64> = vec![0.0];
    let mut acc = 0.0;
    for &m in truth_masses.iter().take(truth_masses.len().saturating_sub(1)) {
        acc += m;
        aug.push(acc);
    }
    aug.push(total);
    // Fragment tolerance for labelling (see `dump_node_training`).
    let tol = cfg.tolerance;
    // True edge: node i and node j hit consecutive ladder rungs k and k+1.
    let edge_true = |mi: f64, mj: f64| -> bool {
        for k in 0..aug.len() - 1 {
            if (aug[k] - mi).abs() <= tol.window(mi.max(1.0)) && (aug[k + 1] - mj).abs() <= tol.window(mj.max(1.0))
            {
                return true;
            }
        }
        false
    };

    let ctx = FeatureCtx::new(&spec.peaks, total, model, spec.precursor_charge, cfg.tolerance);
    let node_feats: Vec<Vec<f32>> = graph.nodes.iter().map(|nd| ctx.features(nd.mass)).collect();
    let z = spec.precursor_charge as f32;
    let mut buf = vec![0.0f32; EDGE_N_FEATURES];

    let mut out = Vec::new();
    for (i, edges) in graph.adj.iter().enumerate() {
        let mi = graph.nodes[i].mass;
        let fracpos_l = (mi / total.max(1e-9)) as f32;
        for e in edges {
            let EdgeLabel::Single(idx) = e.label else { continue };
            let gap = graph.nodes[e.to].mass - mi;
            let window = cfg.tolerance.window(gap).max(1e-9);
            let err = (alphabet.residues[idx as usize].mass - gap).abs();
            let gap_err = (1.0 - err / window).max(0.0) as f32;
            let base = alphabet.residues[idx as usize].base;
            edge_features(gap_err, false, fracpos_l, z, base, &node_feats[i], &node_feats[e.to], &mut buf);
            let label = u8::from(edge_true(mi, graph.nodes[e.to].mass));
            out.push((buf.clone(), label));
        }
    }
    out
}

/// Add ladder-support to each node score (see [`build_graph`]).
fn apply_ladder_support(nodes: &mut [Node], adj: &[Vec<Edge>], cfg: &ScoringConfig) {
    let n = nodes.len();
    let base: Vec<f64> = nodes.iter().map(|nd| nd.score).collect();

    // Undirected single-residue adjacency.
    let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, edges) in adj.iter().enumerate() {
        for e in edges {
            if !e.label.is_bridge() {
                nbrs[i].push(e.to);
                nbrs[e.to].push(i);
            }
        }
    }

    // Decayed multi-hop propagation (Katz-style).
    let mut support = vec![0.0; n];
    let mut frontier = base.clone();
    let mut weight = 1.0;
    for _ in 0..cfg.ladder_hops.max(1) {
        let mut next = vec![0.0; n];
        for i in 0..n {
            for &j in &nbrs[i] {
                next[i] += frontier[j];
            }
        }
        for i in 0..n {
            support[i] += weight * next[i];
        }
        frontier = next;
        weight *= 0.5;
    }

    for (nd, s) in nodes.iter_mut().zip(support) {
        nd.score += cfg.ladder_weight * s;
    }
}

/// Sorted, de-duplicated single-residue masses (for connectivity tests).
fn aa_masses(alphabet: &Alphabet) -> Vec<f64> {
    let mut v: Vec<f64> = alphabet.residues.iter().map(|r| r.mass).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
    v
}

/// For each peak, pick the single ion-series interpretation whose prefix is best
/// "connected" — i.e. sits an amino-acid mass away from the most other peaks'
/// candidate prefixes. The correct ion type lands on a true cleavage site and so
/// chains with neighbouring fragments; wrong interpretations scatter. Returns a
/// boolean mask (one `true` per peak).
fn choose_best_series(series_prefix: &[Vec<f64>], alphabet: &Alphabet, tol: Tolerance) -> Vec<Vec<bool>> {
    let aa = aa_masses(alphabet);
    let (lo, hi) = (alphabet.min_mass, alphabet.max_mass);
    // Flatten all candidate prefixes with their owning peak.
    let refs: Vec<(usize, f64)> = series_prefix
        .iter()
        .enumerate()
        .flat_map(|(pi, v)| v.iter().map(move |&p| (pi, p)))
        .collect();

    let connectivity = |pi: usize, p: f64| -> i64 {
        let mut score = 0i64;
        for &(owner, q) in &refs {
            if owner == pi {
                continue;
            }
            let d = (p - q).abs();
            if d < lo - tol.window(lo) || d > hi + tol.window(hi) {
                continue;
            }
            if aa.iter().any(|&a| (d - a).abs() <= tol.window(a)) {
                score += 1;
            }
        }
        score
    };

    series_prefix
        .iter()
        .enumerate()
        .map(|(pi, prefixes)| {
            let mut best_si = 0;
            let mut best = -1i64;
            for (si, &p) in prefixes.iter().enumerate() {
                let s = connectivity(pi, p);
                if s > best {
                    best = s;
                    best_si = si;
                }
            }
            let mut row = vec![false; prefixes.len()];
            if !row.is_empty() {
                row[best_si] = true;
            }
            row
        })
        .collect()
}

/// Precomputed residue-pair masses (sorted) for gap-bridging edges, carrying the
/// two alphabet indices.
fn pair_masses(alphabet: &Alphabet) -> Vec<(f64, u32, u32)> {
    let mut v = Vec::new();
    for (i, a) in alphabet.residues.iter().enumerate() {
        for (j, b) in alphabet.residues.iter().enumerate() {
            if i <= j {
                v.push((a.mass + b.mass, i as u32, j as u32));
            }
        }
    }
    v.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
    v
}

/// Tables depend only on ordered residue masses and the enabled bridge types.
/// One entry per worker bounds memory and avoids a shared lock in graph builds.
/// Compare mass bits rather than an alphabet pointer: callers may mutate/reuse
/// a configuration, and even a same-length modification list can change masses.
struct BridgeTables {
    mass_bits: Vec<u64>,
    allow_pairs: bool,
    allow_triples: bool,
    pairs: Vec<(f64, u32, u32)>,
    triples: Vec<(f64, u32, u32, u32)>,
}

thread_local! {
    static BRIDGE_TABLES: std::cell::RefCell<Option<std::sync::Arc<BridgeTables>>> =
        const { std::cell::RefCell::new(None) };
}

fn bridge_tables(alphabet: &Alphabet, cfg: &ScoringConfig) -> std::sync::Arc<BridgeTables> {
    BRIDGE_TABLES.with(|slot| {
        let mut cached = slot.borrow_mut();
        if let Some(tables) = cached.as_ref() {
            if tables.allow_pairs == cfg.allow_pair_edges
                && tables.allow_triples == cfg.allow_triple_edges
                && tables.mass_bits.len() == alphabet.residues.len()
                && tables.mass_bits.iter().zip(&alphabet.residues).all(|(bits, r)| *bits == r.mass.to_bits())
            {
                return std::sync::Arc::clone(tables);
            }
        }
        let tables = std::sync::Arc::new(BridgeTables {
            mass_bits: alphabet.residues.iter().map(|r| r.mass.to_bits()).collect(),
            allow_pairs: cfg.allow_pair_edges,
            allow_triples: cfg.allow_triple_edges,
            pairs: if cfg.allow_pair_edges { pair_masses(alphabet) } else { Vec::new() },
            triples: if cfg.allow_triple_edges { triple_masses(alphabet) } else { Vec::new() },
        });
        *cached = Some(std::sync::Arc::clone(&tables));
        tables
    })
}

fn build_edges(nodes: &[Node], alphabet: &Alphabet, cfg: &ScoringConfig) -> Vec<Vec<Edge>> {
    let mut adj: Vec<Vec<Edge>> = vec![Vec::new(); nodes.len()];
    let tables = bridge_tables(alphabet, cfg);
    let max_gap = max_gap(alphabet, cfg);

    for i in 0..nodes.len() {
        let mi = nodes[i].mass;
        for (j, nj) in nodes.iter().enumerate().skip(i + 1) {
            let gap = nj.mass - mi;
            if gap > max_gap + cfg.tolerance.window(max_gap) {
                break;
            }
            let window = cfg.tolerance.window(gap).max(1e-9);
            let keep_all = cfg.keep_all_bridge_candidates;
            if let Some((idx, err)) = match_single(gap, alphabet, cfg.tolerance) {
                let w = cfg.mass_error_weight * (1.0 - err / window).max(0.0);
                adj[i].push(Edge { to: j, label: EdgeLabel::Single(idx), weight: w });
                // A single match normally suppresses bridges for this gap, which
                // is what makes GG (114.043) and GA (128.059) unspellable.
                if !keep_all {
                    continue;
                }
            }
            if cfg.allow_pair_edges {
                if keep_all {
                    for (a, b, err) in match_pair_all(gap, &tables.pairs, cfg.tolerance) {
                        let w = -cfg.pair_penalty + cfg.mass_error_weight * (1.0 - err / window).max(0.0);
                        adj[i].push(Edge { to: j, label: EdgeLabel::Pair(a, b), weight: w });
                        if a != b {
                            adj[i].push(Edge { to: j, label: EdgeLabel::Pair(b, a), weight: w });
                        }
                    }
                } else if let Some((a, b, err)) = match_pair(gap, &tables.pairs, cfg.tolerance) {
                    let w = -cfg.pair_penalty + cfg.mass_error_weight * (1.0 - err / window).max(0.0);
                    adj[i].push(Edge { to: j, label: EdgeLabel::Pair(a, b), weight: w });
                    // The order within a bridged pair is spectrally unobservable;
                    // emit the reverse too so the reranker can pick.
                    if cfg.branch_gap_orderings && a != b {
                        adj[i].push(Edge { to: j, label: EdgeLabel::Pair(b, a), weight: w });
                    }
                    continue;
                }
            }
            // Triple bridge as a last resort: only when neither a single nor a
            // pair matched this gap (we reach here without `continue`), so two
            // consecutive missing cleavages can still be spanned. Gated this tight
            // to keep the beam from flooding with the ~1500 candidate triples.
            if cfg.allow_triple_edges {
                if keep_all {
                    for (a, b, c, err) in match_triple_all(gap, &tables.triples, cfg.tolerance) {
                        let w = -cfg.triple_penalty + cfg.mass_error_weight * (1.0 - err / window).max(0.0);
                        for (x, y, z) in distinct_perms3(a, b, c) {
                            adj[i].push(Edge { to: j, label: EdgeLabel::Triple(x, y, z), weight: w });
                        }
                    }
                } else if let Some((a, b, c, err)) = match_triple(gap, &tables.triples, cfg.tolerance) {
                    let w = -cfg.triple_penalty + cfg.mass_error_weight * (1.0 - err / window).max(0.0);
                    if cfg.branch_gap_orderings {
                        for (x, y, z) in distinct_perms3(a, b, c) {
                            adj[i].push(Edge { to: j, label: EdgeLabel::Triple(x, y, z), weight: w });
                        }
                    } else {
                        adj[i].push(Edge { to: j, label: EdgeLabel::Triple(a, b, c), weight: w });
                    }
                }
            }
        }
    }
    adj
}

/// Largest residue-gap (Da) an edge may span, given which bridge edges are on.
fn max_gap(alphabet: &Alphabet, cfg: &ScoringConfig) -> f64 {
    let m = alphabet.max_mass;
    if cfg.allow_triple_edges {
        3.0 * m
    } else if cfg.allow_pair_edges {
        2.0 * m
    } else {
        m
    }
}

/// Distinct orderings of three residue indices (≤6; fewer when some repeat).
fn distinct_perms3(a: u32, b: u32, c: u32) -> Vec<(u32, u32, u32)> {
    let all = [(a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)];
    let mut out: Vec<(u32, u32, u32)> = Vec::with_capacity(6);
    for p in all {
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// Precomputed residue-triple masses (sorted) for 3-residue bridges, carrying the
/// three alphabet indices (i<=j<=k to avoid permutation duplicates).
fn triple_masses(alphabet: &Alphabet) -> Vec<(f64, u32, u32, u32)> {
    let n = alphabet.residues.len();
    let mut v = Vec::with_capacity(n * n * n / 6 + n);
    for i in 0..n {
        for j in i..n {
            for k in j..n {
                let m = alphabet.residues[i].mass + alphabet.residues[j].mass + alphabet.residues[k].mass;
                v.push((m, i as u32, j as u32, k as u32));
            }
        }
    }
    v.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
    v
}

fn match_triple(gap: f64, triples: &[(f64, u32, u32, u32)], tol: Tolerance) -> Option<(u32, u32, u32, f64)> {
    // `triples` is sorted by mass: binary-search the window instead of scanning
    // all ~1500 triples per candidate gap.
    let w = tol.window(gap);
    let lo = triples.partition_point(|t| t.0 < gap - w);
    let mut best: Option<(f64, u32, u32, u32)> = None;
    let mut i = lo;
    while i < triples.len() && triples[i].0 <= gap + w {
        let (m, a, b, c) = triples[i];
        let d = (m - gap).abs();
        if best.is_none_or(|(bd, _, _, _)| d < bd) {
            best = Some((d, a, b, c));
        }
        i += 1;
    }
    best.map(|(d, a, b, c)| (a, b, c, d))
}

/// Every pair inside the tolerance window, closest first, not just the best.
/// Only called under `keep_all_bridge_candidates` (see its doc comment).
fn match_pair_all(gap: f64, pairs: &[(f64, u32, u32)], tol: Tolerance) -> Vec<(u32, u32, f64)> {
    let w = tol.window(gap);
    let lo = pairs.partition_point(|p| p.0 < gap - w);
    let mut out: Vec<(u32, u32, f64)> = Vec::new();
    let mut i = lo;
    while i < pairs.len() && pairs[i].0 <= gap + w {
        let (m, a, b) = pairs[i];
        out.push((a, b, (m - gap).abs()));
        i += 1;
    }
    out.sort_by(|x, y| x.2.total_cmp(&y.2));
    out
}

/// Every triple inside the tolerance window, closest first, not just the best.
fn match_triple_all(gap: f64, triples: &[(f64, u32, u32, u32)], tol: Tolerance) -> Vec<(u32, u32, u32, f64)> {
    let w = tol.window(gap);
    let lo = triples.partition_point(|t| t.0 < gap - w);
    let mut out: Vec<(u32, u32, u32, f64)> = Vec::new();
    let mut i = lo;
    while i < triples.len() && triples[i].0 <= gap + w {
        let (m, a, b, c) = triples[i];
        out.push((a, b, c, (m - gap).abs()));
        i += 1;
    }
    out.sort_by(|x, y| x.3.total_cmp(&y.3));
    out
}

/// Like [`build_edges`] but single-residue edge weights are the trained edge
/// scorer's log-odds of a correct residue assignment. Pair (bridge) edges keep
/// the `pair_penalty` (their residue identity is ambiguous to one-hot).
fn build_edges_scored(
    nodes: &[Node],
    alphabet: &Alphabet,
    cfg: &ScoringConfig,
    edge_model: &GbdtModel,
    node_feats: &[Vec<f32>],
    total: f64,
    precursor_charge: u8,
) -> Vec<Vec<Edge>> {
    let mut adj: Vec<Vec<Edge>> = vec![Vec::new(); nodes.len()];
    let tables = bridge_tables(alphabet, cfg);
    let max_gap = max_gap(alphabet, cfg);
    let z = precursor_charge as f32;
    let mut buf = [0.0f32; EDGE_N_FEATURES];

    for i in 0..nodes.len() {
        let mi = nodes[i].mass;
        let fracpos_l = (mi / total.max(1e-9)) as f32;
        for (j, nj) in nodes.iter().enumerate().skip(i + 1) {
            let gap = nj.mass - mi;
            if gap > max_gap + cfg.tolerance.window(max_gap) {
                break;
            }
            let window = cfg.tolerance.window(gap).max(1e-9);
            let keep_all = cfg.keep_all_bridge_candidates;
            if let Some((idx, err)) = match_single(gap, alphabet, cfg.tolerance) {
                let gap_err = (1.0 - err / window).max(0.0) as f32;
                let base = alphabet.residues[idx as usize].base;
                edge_features(gap_err, false, fracpos_l, z, base, &node_feats[i], &node_feats[j], &mut buf);
                let w = edge_model.predict_raw(&buf);
                adj[i].push(Edge { to: j, label: EdgeLabel::Single(idx), weight: w });
                // See `keep_all_bridge_candidates`: normally a single match
                // suppresses every bridge across the same gap.
                if !keep_all {
                    continue;
                }
            }
            if cfg.allow_pair_edges {
                if keep_all {
                    for (a, b, _err) in match_pair_all(gap, &tables.pairs, cfg.tolerance) {
                        adj[i].push(Edge { to: j, label: EdgeLabel::Pair(a, b), weight: -cfg.pair_penalty });
                        if a != b {
                            adj[i].push(Edge { to: j, label: EdgeLabel::Pair(b, a), weight: -cfg.pair_penalty });
                        }
                    }
                } else if let Some((a, b, _err)) = match_pair(gap, &tables.pairs, cfg.tolerance) {
                    adj[i].push(Edge { to: j, label: EdgeLabel::Pair(a, b), weight: -cfg.pair_penalty });
                    // The order within a bridged pair is spectrally unobservable;
                    // emit the reverse too so the reranker can pick (mirrors
                    // the unscored `build_edges` path).
                    if cfg.branch_gap_orderings && a != b {
                        adj[i].push(Edge { to: j, label: EdgeLabel::Pair(b, a), weight: -cfg.pair_penalty });
                    }
                    continue;
                }
            }
            // Triple bridge as a last resort (single and pair both failed above).
            if cfg.allow_triple_edges {
                if keep_all {
                    for (a, b, c, _err) in match_triple_all(gap, &tables.triples, cfg.tolerance) {
                        for (r0, r1, r2) in distinct_perms3(a, b, c) {
                            adj[i].push(Edge { to: j, label: EdgeLabel::Triple(r0, r1, r2), weight: -cfg.triple_penalty });
                        }
                    }
                } else if let Some((a, b, c, _err)) = match_triple(gap, &tables.triples, cfg.tolerance) {
                    if cfg.branch_gap_orderings {
                        for (r0, r1, r2) in distinct_perms3(a, b, c) {
                            adj[i].push(Edge { to: j, label: EdgeLabel::Triple(r0, r1, r2), weight: -cfg.triple_penalty });
                        }
                    } else {
                        adj[i].push(Edge { to: j, label: EdgeLabel::Triple(a, b, c), weight: -cfg.triple_penalty });
                    }
                }
            }
        }
    }
    adj
}

/// Closest single-residue match to `gap`: (alphabet index, absolute mass error).
fn match_single(gap: f64, alphabet: &Alphabet, tol: Tolerance) -> Option<(u32, f64)> {
    let mut best: Option<(f64, u32)> = None;
    for (idx, r) in alphabet.residues.iter().enumerate() {
        let d = (r.mass - gap).abs();
        if d <= tol.window(gap) && best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, idx as u32));
        }
    }
    best.map(|(d, i)| (i, d))
}

fn match_pair(gap: f64, pairs: &[(f64, u32, u32)], tol: Tolerance) -> Option<(u32, u32, f64)> {
    // `pairs` is sorted by mass: binary-search to the [gap-w, gap+w] window and
    // scan only that tiny slice instead of all ~210 pairs (the hot path in edge
    // construction — called once per candidate node-gap).
    let w = tol.window(gap);
    let lo = pairs.partition_point(|p| p.0 < gap - w);
    let mut best: Option<(f64, u32, u32)> = None;
    let mut i = lo;
    while i < pairs.len() && pairs[i].0 <= gap + w {
        let (m, a, b) = pairs[i];
        let d = (m - gap).abs();
        if best.is_none_or(|(bd, _, _)| d < bd) {
            best = Some((d, a, b));
        }
        i += 1;
    }
    best.map(|(d, a, b)| (a, b, d))
}

/// Number of peaks within ±`window` Da of each peak (local density). Peaks are
/// sorted ascending by neutral mass.
fn local_counts(peaks: &[dn_core::NeutralPeak], window: f64) -> Vec<f64> {
    let n = peaks.len();
    let mut out = vec![0.0; n];
    let (mut lo, mut hi) = (0usize, 0usize);
    for i in 0..n {
        while lo < n && peaks[lo].neutral_mass < peaks[i].neutral_mass - window {
            lo += 1;
        }
        if hi < i + 1 {
            hi = i + 1;
        }
        while hi < n && peaks[hi].neutral_mass <= peaks[i].neutral_mass + window {
            hi += 1;
        }
        out[i] = (hi - lo).saturating_sub(1) as f64; // exclude self
    }
    out
}

/// Local intensity rank weight: 1/(1+rank) where rank = peaks within ±`window`
/// that are more intense. Most-intense-in-window → 1.0.
fn local_rank_weight(peaks: &[dn_core::NeutralPeak], window: f64) -> Vec<f64> {
    let n = peaks.len();
    let mut out = vec![1.0; n];
    for i in 0..n {
        let mut rank = 0usize;
        let mut j = i;
        while j > 0 && peaks[j - 1].neutral_mass >= peaks[i].neutral_mass - window {
            j -= 1;
            if peaks[j].intensity > peaks[i].intensity {
                rank += 1;
            }
        }
        let mut k = i + 1;
        while k < n && peaks[k].neutral_mass <= peaks[i].neutral_mass + window {
            if peaks[k].intensity > peaks[i].intensity {
                rank += 1;
            }
            k += 1;
        }
        out[i] = 1.0 / (1.0 + rank as f64);
    }
    out
}

#[cfg(test)]
mod bridge_cache_tests {
    use super::*;

    #[test]
    fn changed_masses_and_bridge_flags_do_not_reuse_stale_tables() {
        let mut alphabet = Alphabet::standard();
        let mut cfg = ScoringConfig { allow_pair_edges: true, allow_triple_edges: true, ..Default::default() };
        let first = bridge_tables(&alphabet, &cfg);
        assert!(std::sync::Arc::ptr_eq(&first, &bridge_tables(&alphabet, &cfg)));

        // Same object and residue count, but a different modification mass.
        alphabet.residues[0].mass += 0.125;
        let changed = bridge_tables(&alphabet, &cfg);
        assert_eq!(changed.pairs, pair_masses(&alphabet));
        assert_eq!(changed.triples, triple_masses(&alphabet));
        assert_ne!(changed.pairs, first.pairs);

        cfg.allow_pair_edges = false;
        cfg.allow_triple_edges = false;
        let disabled = bridge_tables(&alphabet, &cfg);
        assert!(disabled.pairs.is_empty() && disabled.triples.is_empty());
        cfg.allow_pair_edges = true;
        cfg.allow_triple_edges = true;
        let restored = bridge_tables(&alphabet, &cfg);
        assert_eq!(restored.pairs, changed.pairs);
        assert_eq!(restored.triples, changed.triples);
    }
}
