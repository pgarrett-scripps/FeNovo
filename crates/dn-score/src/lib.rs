//! `dn-score` — path-level scoring and confidence.
//!
//! Graph node/edge weights are assigned in `dn-graph`; this crate turns a chosen
//! path (and the runner-up score) into a combined score, a normalized
//! confidence, and per-residue local confidences — the MaxNovo-style "score
//! normalization + delta to second-best" idea.

use dn_core::ResidueLabel;
use dn_graph::SpectrumGraph;

/// One edge of a path, expanded into the residue(s) it spells (one for a single
/// edge, two for a gap-bridging pair edge).
#[derive(Debug, Clone)]
pub struct PathEdge {
    pub residues: Vec<ResidueLabel>,
    pub bridged: bool,
}

/// A path through the graph: node indices (source..=end) and the residues spelled
/// between them.
#[derive(Debug, Clone)]
pub struct Path {
    pub nodes: Vec<usize>,
    pub edges: Vec<PathEdge>,
    pub score: f64,
}

impl Path {
    /// The peptide spelled N->C (modified residues use their symbol).
    pub fn peptide(&self) -> String {
        let mut s = String::new();
        for e in &self.edges {
            for r in &e.residues {
                s.push_str(&r.symbol);
            }
        }
        s
    }

    /// Number of residues spelled (pair edges count as two).
    pub fn residue_len(&self) -> usize {
        self.edges.iter().map(|e| e.residues.len()).sum()
    }
}

/// Normalized confidence in [0, 1] from the best score, the runner-up, and the
/// number of residues.
pub fn confidence(best: f64, second: Option<f64>, residue_len: usize) -> f64 {
    if residue_len == 0 {
        return 0.0;
    }
    let per_res = best / residue_len as f64;
    let absolute = 1.0 - (-per_res.max(0.0)).exp();
    let margin = match second {
        Some(s) => {
            let delta = (best - s).max(0.0);
            1.0 - (-(delta / 2.0)).exp()
        }
        None => 1.0,
    };
    (0.5 * absolute + 0.5 * margin).clamp(0.0, 1.0)
}

/// Per-residue local confidence, aligned to the spelled peptide. A residue's
/// confidence reflects the destination node's evidence relative to the strongest
/// node on the path; residues from a bridged (pair) edge are down-weighted and
/// share the edge's confidence.
pub fn per_residue_confidence(graph: &SpectrumGraph, path: &Path) -> Vec<f32> {
    let max_node = path
        .nodes
        .iter()
        .map(|&i| graph.nodes[i].score)
        .fold(0.0f64, f64::max)
        .max(1e-9);

    let mut out = Vec::with_capacity(path.residue_len());
    for (k, edge) in path.edges.iter().enumerate() {
        let dest = path.nodes[k + 1];
        let base = (graph.nodes[dest].score / max_node).clamp(0.0, 1.0) as f32;
        if edge.bridged {
            let c = base * 0.5;
            for _ in &edge.residues {
                out.push(c);
            }
        } else {
            for _ in &edge.residues {
                out.push(base);
            }
        }
    }
    out
}
