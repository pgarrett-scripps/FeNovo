//! Score supplied sequences on a spectrum exactly as the search would have
//! scored them (candidate exchange between related spectra).

use super::*;
use crate::crf::{connect, ends, mlp, own_nodes, potentials, Graph, OwnNodes, Pot, Tables};
use dn_core::ProcessedSpectrum;

/// One candidate with every score the search gives it.
#[derive(Debug, Clone)]
pub struct ScoredCandidate {
    pub peptide: String,
    /// Whole-path model score; for an unspellable sequence the worst listed one.
    pub path_score: f64,
    /// Rank by path score within the searched list (list length if below it).
    pub path_rank: usize,
    /// Trained reranker score.
    pub score: f64,
    /// True when the spectrum graph has a path spelling the sequence.
    pub spelled: bool,
    pub source: Source,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source { Search, Refined, Supplied }

/// Residue indices of a peptide string in the mass-distinct alphabet, or None
/// for an unknown residue. I, N(+.98) and Q(+.98) map to L, D and E.
pub(crate) fn parse(pep: &str, tb: &Tables, full: &Alphabet) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut rest = pep;
    while !rest.is_empty() {
        let first = rest.chars().next()?.len_utf8();
        let n = if rest[first..].starts_with('[') { rest.find(']')? + 1 } else { first };
        let mass = full.residues.iter().find(|r| r.symbol == rest[..n])?.mass;
        out.push(tb.mass.iter().position(|m| (m - mass).abs() < 1e-3)? as u8);
        rest = &rest[n..];
    }
    Some(out)
}

/// Best-scoring path that spells `seq`, as (score, edges); None if there is none.
fn spell_path(tb: &Tables, g: &Graph, pot: &Pot, first: &[usize], seq: &[u8]) -> Option<(f64, Vec<(u16, u16)>)> {
    let (n, l) = (g.n, seq.len());
    // best[p][node] = (score, edge used, source node); few nodes are reachable per position
    let mut best: Vec<std::collections::BTreeMap<u16, (f64, u32)>> = vec![Default::default(); l + 1];
    best[0].insert(0, (0.0, u32::MAX));
    for p in 0..l {
        let (done, todo) = best.split_at_mut(p + 1);
        for (&i, &(s, _)) in &done[p] {
            for ei in first[i as usize]..first[i as usize + 1] {
                let e = g.edges[ei];
                let lb = &tb.labels[e.lab as usize];
                let m = lb.n as usize;
                if p + m > l || lb.ids[..m] != seq[p..p + m] { continue; }
                let (f, la) = ends(lb);
                let w = pot.ne[e.j as usize * crf::R + la] + pot.ng[i as usize * crf::R + f] + pot.lab[e.lab as usize]
                    + pot.err[m - 1][e.t as usize];
                let slot = todo[m - 1].entry(e.j).or_insert((f64::NEG_INFINITY, 0));
                if s + w > slot.0 { *slot = (s + w, ei as u32); }
            }
        }
    }
    let (mut at, mut p) = (n as u16 - 1, l);
    let score = best[l].get(&at)?.0;
    let mut path = Vec::new();
    while p > 0 {
        let e = g.edges[best[p][&at].1 as usize];
        path.push((e.j, e.lab));
        p -= tb.labels[e.lab as usize].n as usize;
        at = e.i;
    }
    path.reverse();
    Some((score, path))
}

/// The searched list, the refined answers and the `supplied` sequences, each with
/// its reranker score. Needs the whole-path model and a trained reranker.
/// Supplied sequences that do not fit the precursor (20 ppm) are left out.
pub fn score_candidates(spec: &Spectrum, cfg: &EngineConfig, supplied: &[&str]) -> Vec<ScoredCandidate> {
    let group = cfg.groups.as_deref().and_then(|d| d.group(&spec.id, cfg.model.total_residue_mass(spec.precursor_neutral_mass()), spec.precursor_charge));
    score_with(spec, cfg, group, supplied, true)
}

/// [`score_candidates`] with the relatives given directly. `own` false scores the
/// supplied sequences only, with the same scores and less work.
pub(crate) fn score_with(spec: &Spectrum, cfg: &EngineConfig, group: Option<group::Group>, supplied: &[&str], own: bool) -> Vec<ScoredCandidate> {
    prepare(spec, cfg, group, None).map_or_else(Vec::new, |mut p| p.score(spec, cfg, supplied, own))
}

/// A spectrum's graph and decoded paths, kept so that later sequences can be scored
/// without building them again.
pub(crate) struct Prepared<'a> { clean: ProcessedSpectrum, total: f64, g: Graph, pot: Pot, paths: Vec<Path>, cache: CandidateCache<'a> }

/// Build the graph and decode it; None if no path spans the precursor. `begun`: the
/// cleaned spectrum and its own nodes, if already known.
pub(crate) fn prepare<'a>(spec: &Spectrum, cfg: &EngineConfig, group: Option<group::Group<'a>>, begun: Option<(ProcessedSpectrum, OwnNodes)>) -> Option<Prepared<'a>> {
    let crf = cfg.crf.as_deref().expect("scoring candidates needs a whole-path model");
    let tb = &crf.tables;
    let (clean, own) = begun.unwrap_or_else(|| {
        let c = preprocess(spec, &cfg.alphabet, &cfg.prep);
        let o = own_nodes(&c, cfg, &cfg.model, tb);
        (c, o)
    });
    let total = cfg.model.total_residue_mass(clean.precursor_neutral_mass);
    let mut g = connect(&clean, own, cfg, &cfg.model, tb, 3, group.as_ref());
    let pot = potentials(&crf.params, tb, &g, mlp(&crf.params, &g).last().unwrap(), None);
    let paths: Vec<Path> = crf::decode_lazy(tb, &g, &pot, cfg.k).into_iter().map(|(s, e)| crf::to_path(tb, s, e)).collect();
    if paths.is_empty() { return None; }
    (g.feats, g.gf) = (Vec::new(), Vec::new()); // only the network reads them
    let mut cache = CandidateCache { group, ..Default::default() };
    cache.prepare_fragments(cfg, spec, &paths);
    Some(Prepared { clean, total, g, pot, paths, cache })
}

impl Prepared<'_> {
    /// Rough memory use in bytes.
    pub(crate) fn size(&self) -> usize {
        self.g.edges.capacity() * std::mem::size_of::<crf::Edge>() + self.g.n * crf::R * 16 + self.pot.lab.len() * 8 + self.paths.len() * 2000 + 20_000
    }

    /// The searched candidates (if `own`), the refined ones and the `supplied` ones.
    pub(crate) fn score(&mut self, spec: &Spectrum, cfg: &EngineConfig, supplied: &[&str], own: bool) -> Vec<ScoredCandidate> {
        let (Some(crf), Some(rm)) = (cfg.crf.as_deref(), cfg.rerank_model.as_deref()) else {
            panic!("score_candidates needs a whole-path model and a reranker");
        };
        let (tb, tol, acc) = (&crf.tables, cfg.scoring.tolerance, cfg.scoring.fragment_accuracy_ppm);
        let Prepared { clean, total, g, pot, paths, cache } = self;
        let total = *total;
        let best_dp = paths[0].score;
        let mut feat = |p: &Path, rank: usize| {
            let res: Vec<f64> = p.edges.iter().flat_map(|e| e.residues.iter().map(|r| r.mass)).collect();
            let st = spectral_match(&clean.peaks, &res, &cfg.model, total, tol, acc);
            rm.predict_raw(&candidate_feature_vec(
                &clean.peaks, &spec.peaks, &st, p, rank, p.score, best_dp, &res, cfg, total, spec.precursor_charge, cache,
            ))
        };
        let mut out: Vec<ScoredCandidate> = paths.iter().take(if own { paths.len() } else { 0 }).enumerate().map(|(i, p)| ScoredCandidate {
            peptide: p.peptide(), path_score: p.score, path_rank: i, score: feat(p, i), spelled: true, source: Source::Search,
        }).collect();

        if cfg.refine && own {
            let mut order: Vec<usize> = (0..out.len()).collect();
            order.sort_by(|&a, &b| out[b].score.partial_cmp(&out[a].score).unwrap_or(std::cmp::Ordering::Equal));
            let sure = order.len() >= 2 && out[order[0]].score - out[order[1]].score >= cfg.refine_gate;
            let m = if sure { 1 } else { cfg.refine_m.clamp(1, order.len()) };
            let ctx = RefineCtx {
                peaks: &clean.peaks, model: &cfg.model, total, tol, alphabet: &cfg.alphabet,
                max_seg_res: REFINE_MAX_SEG_RES, max_seg_mass: REFINE_MAX_SEG_MASS, arr_cache: Default::default(), sums: SumTable::of(&cfg.alphabet),
            };
            for (r, &i) in order.iter().take(m).enumerate() {
                let p = &paths[i];
                let start = p.edges.iter().flat_map(|e| e.residues.iter().cloned()).collect();
                let (seq, _) = refine_to_fixpoint(start, &ctx, &cfg.model, total, tol, acc);
                let q = path_from_residues(&seq, p.score);
                // the engine passes the rerank position here, not the path rank
                out.push(ScoredCandidate {
                    peptide: q.peptide(), path_score: p.score, path_rank: r, score: feat(&q, r), spelled: false, source: Source::Refined,
                });
            }
        }

        if !supplied.is_empty() {
            let mut first = vec![0usize; g.n + 1];
            for e in &g.edges { first[e.i as usize + 1] += 1; }
            for i in 0..g.n { first[i + 1] += first[i]; }
            let worst = paths.last().unwrap().score;
            for pep in supplied {
                let Some(ids) = parse(pep, tb, &cfg.alphabet) else { continue };
                let mass: f64 = ids.iter().map(|&r| tb.mass[r as usize]).sum();
                if (mass - total).abs() > 20e-6 * total { continue; }
                let (path, spelled) = match spell_path(tb, g, pot, &first, &ids) {
                    Some((s, e)) => (crf::to_path(tb, s, e), true),
                    None => {
                        let r: Vec<_> = ids.iter().map(|&r| dn_core::ResidueLabel { symbol: tb.sym[r as usize].clone(), mass: tb.mass[r as usize] }).collect();
                        (path_from_residues(&r, worst), false)
                    }
                };
                let rank = if spelled { paths.iter().take_while(|p| p.score > path.score).count() } else { paths.len() };
                out.push(ScoredCandidate {
                    peptide: path.peptide(), path_score: path.score, path_rank: rank, score: feat(&path, rank), spelled, source: Source::Supplied,
                });
            }
        }
        out
    }
}
