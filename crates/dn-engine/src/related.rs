//! Sequence a run with evidence from related spectra, found without labels.
//!
//! Relatives have the same neutral precursor mass and similar peaks. They help twice:
//! 1. Shared fragments: each spectrum's scored nodes are evidence (and extra nodes) in
//!    its relatives' graphs. Spectra are not merged.
//! 2. Voting (optional): relatives offer their best candidates, every spectrum scores
//!    the offers on its own peaks, and the scores are fused.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::path::Path as FsPath;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use super::*;
use crate::crf::{first_look, node_list, Crf};
use crate::exchange::{parse, prepare, Prepared, ScoredCandidate, Source};
use crate::group::{Group, NodeList, MAX_REL};

const PPM: f64 = 10.0;
/// Least cosine for the same and for another precursor charge.
const COS: (f32, f32) = (0.2, 0.15);
/// Whole-path share of the node log-odds in the second round of sharing.
const POST: f32 = 0.5;
/// Own candidates kept per spectrum; nearest relatives that offer; candidates each offers.
const OWN: usize = 40;
const OFFER_FROM: usize = 12;
const OFFER_TOP: usize = 5;
/// Softmax sharpness of the reranker score, and the least support of one relative.
const BETA: f64 = 0.7;
const FLOOR: f64 = 3.0;

/// Relatives of one spectrum as (index, cosine), most similar first.
pub type Relatives = Vec<Vec<(u32, f32)>>;

/// The models that use relatives, beside the single-spectrum ones in [`EngineConfig`].
pub struct RelatedModels {
    group: EngineConfig,
    /// Path model of the second round of sharing; None = one round.
    share: Option<Crf>,
    confidence: Confidence,
}

impl RelatedModels {
    /// Load `crf.txt`, `rerank.json`, `confidence.txt` and, if present, `share.txt`.
    pub fn load(dir: &FsPath, cfg: &EngineConfig) -> Result<Self, String> {
        let file = |f: &str| dir.join(f).to_string_lossy().into_owned();
        for f in ["crf.txt", "rerank.json", "confidence.txt"] {
            if !dir.join(f).is_file() { return Err(format!("{} is missing", file(f))); }
        }
        if cfg.crf.is_none() || cfg.rerank_model.is_none() {
            return Err("related spectra also need the single-spectrum --crf-model and --rerank-model".into());
        }
        let rerank = GbdtModel::load(file("rerank.json")).map_err(|e| e.to_string())?;
        let mut group = cfg.clone();
        group.crf = Some(Arc::new(Crf::load(&file("crf.txt"), cfg)));
        group.fragment_features = rerank.feature_names.iter().filter(|n| fragments::NAMES.contains(&n.as_str())).count();
        group.rerank_model = Some(Arc::new(rerank));
        group.groups = Some(Arc::default());
        group.borrow_min = 0.05;
        group.borrow_max = 120;
        group.validate_rerank_features()?;
        let share = dir.join("share.txt").is_file().then(|| Crf::load(&file("share.txt"), cfg));
        Ok(Self { group, share, confidence: Confidence::load(&file("confidence.txt"))? })
    }
}

/// The strongest peaks as a unit vector over 0.05 m/z bins, each peak split linearly
/// between its two nearest bins.
fn bins(s: &Spectrum) -> Vec<(u32, f32)> {
    let strongest = |v: &mut Vec<(f64, f32)>, n: usize| { v.sort_by(|a, b| b.1.total_cmp(&a.1)); v.truncate(n); };
    let mut p: Vec<(f64, f32)> = s.peaks.iter().map(|p| (p.mz, p.intensity)).collect();
    strongest(&mut p, 300);
    p.retain(|x| (x.0 - s.precursor_mz).abs() > 1.5 && x.0 > 115.0 && x.0 < 1e5 && x.1 > 0.0);
    strongest(&mut p, 100);
    if p.is_empty() { p.push((200.0, 1.0)); }
    let mut v: Vec<(u32, f32)> = p.iter().flat_map(|&(mz, i)| {
        let b = mz / 0.05;
        let (f, w) = (b.floor(), f64::from(i).sqrt());
        [(f as u32, (w * (1.0 - (b - f))) as f32), (f as u32 + 1, (w * (b - f)) as f32)]
    }).collect();
    v.sort_unstable_by_key(|x| x.0);
    v.dedup_by(|a, b| a.0 == b.0 && { b.1 += a.1; true });
    let n = v.iter().map(|x| x.1 * x.1).sum::<f32>().sqrt();
    for x in &mut v { x.1 /= n; }
    v
}

/// All pairs within 10 ppm of neutral precursor mass and above the cosine limit.
pub fn find_relatives(spectra: &[Spectrum]) -> Relatives {
    let v: Vec<Vec<(u32, f32)>> = spectra.par_iter().map(bins).collect();
    let dim = v.iter().filter_map(|x| x.last()).map(|x| x.0 as usize + 1).max().unwrap_or(0);
    let mass: Vec<f64> = spectra.iter().map(|s| s.precursor_neutral_mass()).collect();
    let mut order: Vec<usize> = (0..spectra.len()).collect();
    order.sort_by(|&a, &b| mass[a].total_cmp(&mass[b]));
    let pairs: Vec<(u32, u32, f32)> = (0..order.len()).into_par_iter().map_init(|| vec![0f32; dim], |dense, k| {
        let i = order[k];
        let hi = mass[i] * (1.0 + PPM * 1e-6);
        for &(b, w) in &v[i] { dense[b as usize] = w; }
        let out: Vec<_> = order[k + 1..].iter().take_while(|&&j| mass[j] <= hi).filter_map(|&j| {
            let q: f32 = v[j].iter().map(|&(b, w)| w * dense[b as usize]).sum();
            let least = if spectra[i].precursor_charge == spectra[j].precursor_charge { COS.0 } else { COS.1 };
            (q >= least).then_some((i as u32, j as u32, q))
        }).collect();
        for &(b, _) in &v[i] { dense[b as usize] = 0.0; }
        out
    }).flatten().collect();
    let mut rel: Relatives = vec![Vec::new(); spectra.len()];
    for (i, j, q) in pairs {
        rel[i as usize].push((j, q));
        rel[j as usize].push((i, q));
    }
    rel.par_iter_mut().for_each(|r| r.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))));
    rel
}

/// The relatives' node lists as seen by spectrum `i`.
fn group_of<'a>(i: usize, spectra: &[Spectrum], rel: &Relatives, lists: &'a [OnceLock<NodeList>], cfg: &EngineConfig) -> Option<Group<'a>> {
    let (s, r) = (&spectra[i], &rel[i]);
    (!r.is_empty()).then(|| Group {
        total: cfg.model.total_residue_mass(s.precursor_neutral_mass()),
        z: s.precursor_charge,
        n: r.len(),
        rel: r.iter().take(MAX_REL).map(|&(j, q)| (q, lists[j as usize].get().expect("listed in an earlier step"))).collect(),
    })
}

/// Run `f` on every index, costly spectra first, and return the results in input order.
fn each<T: Send>(spectra: &[Spectrum], f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut order: Vec<usize> = (0..spectra.len()).collect();
    order.sort_unstable_by_key(|&i| std::cmp::Reverse(spectra[i].peaks.len()));
    let mut out: Vec<(usize, T)> = order.par_iter().with_max_len(1).map(|&i| (i, f(i))).collect();
    out.sort_unstable_by_key(|x| x.0);
    out.into_iter().map(|x| x.1).collect()
}

/// Mass-distinct spelling: I, deamidated N and deamidated Q become L, D and E.
fn canon(p: &str) -> String {
    let (mut out, mut rest) = (String::with_capacity(p.len()), p);
    while let Some(c) = rest.chars().next() {
        let n = if rest[1..].starts_with('[') { rest.find(']').map_or(rest.len(), |k| k + 1) } else { 1 };
        match (c, &rest[1..n]) {
            ('I', m) => { out.push('L'); out.push_str(m); }
            ('N', m) if m.starts_with("[+0.98") => out.push('D'),
            ('Q', m) if m.starts_with("[+0.98") => out.push('E'),
            _ => out.push_str(&rest[..n]),
        }
        rest = &rest[n..];
    }
    out
}

/// One spectrum's candidates (distinct spellings, first seen first) with their scores.
#[derive(Default)]
struct Own { list: Vec<(String, f64)>, own: usize, top: Option<String>, conf: f64 }

impl Own {
    fn new(mut c: Vec<ScoredCandidate>) -> Self {
        c.sort_by(|a, b| b.score.total_cmp(&a.score));
        c.truncate(OWN);
        let mut o = Own { top: c.first().map(|x| canon(&x.peptide)), ..Default::default() };
        // the engine's own confidence: best searched score and its margin
        let mut s = c.iter().filter(|x| x.source == Source::Search).map(|x| x.score);
        if let Some(a) = s.next() { o.conf = 1.0 / (1.0 + (-0.5 * a - 0.5 * s.next().map_or(8.0, |b| a - b)).exp()); }
        for x in &c { o.add(canon(&x.peptide), x.score); }
        o.own = o.list.len();
        o
    }
    fn add(&mut self, p: String, s: f64) {
        match self.list.iter_mut().find(|x| x.0 == p) { Some(x) => x.1 = x.1.max(s), None => self.list.push((p, s)) }
    }
    fn best(&self) -> f64 { self.list.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max) }
}

/// Fused score of every candidate of spectrum `i`, best first.
fn fuse(i: usize, all: &[Own], best: &[f64], maps: &[HashMap<&str, f64>], rel: &Relatives) -> Vec<(String, f64)> {
    let nb: Vec<usize> = rel[i].iter().take(1000).map(|x| x.0 as usize).filter(|&j| !all[j].list.is_empty()).collect();
    let mut f: Vec<(String, f64)> = if all[i].list.is_empty() {
        // nothing of its own: the relatives decide
        let mut v: Vec<(String, f64)> = Vec::new();
        for &j in &nb {
            let b = all[j].list.iter().fold(None::<&(String, f64)>, |a, x| if a.is_none_or(|a| x.1 > a.1) { Some(x) } else { a }).unwrap();
            if !v.iter().any(|x| x.0 == b.0) { v.push((b.0.clone(), 0.0)); }
        }
        let z = (v.len() as f64).ln();
        for x in &mut v { x.1 = -z; }
        v
    } else {
        let z = all[i].list.iter().map(|x| (BETA * (x.1 - best[i])).exp()).sum::<f64>().ln();
        all[i].list.iter().map(|x| (x.0.clone(), BETA * (x.1 - best[i]) - z)).collect()
    };
    for &j in &nb {
        for x in &mut f { x.1 += maps[j].get(x.0.as_str()).map_or(-FLOOR, |s| (BETA * (s - best[j])).max(-FLOOR)); }
    }
    f.sort_by(|a, b| b.1.total_cmp(&a.1));
    f
}

/// Logistic confidence over label-free features, fitted on development data.
struct Confidence { none: [Vec<f64>; 3], fuse: [Vec<f64>; 3] }
const N_CONF: usize = 14;
/// Features that also enter as products.
const MAIN: [usize; 9] = [0, 1, 2, 3, 4, 5, 8, 12, 13];

impl Confidence {
    /// Lines `none|fuse mu|sd|b value value ...`.
    fn load(f: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?;
        let get = |arm: &str, part: &str, n: usize| -> Result<Vec<f64>, String> {
            let l = text.lines().find_map(|l| l.strip_prefix(arm)?.trim_start().strip_prefix(part)).ok_or(format!("{f}: no {arm} {part}"))?;
            let v: Vec<f64> = l.split_whitespace().map(|x| x.parse().map_err(|_| format!("{f}: bad number {x}"))).collect::<Result<_, _>>()?;
            if v.len() == n { Ok(v) } else { Err(format!("{f}: {arm} {part} has {} values, expected {n}", v.len())) }
        };
        let n = N_CONF + MAIN.len() * (MAIN.len() + 1) / 2;
        let arm = |a: &str| Ok::<_, String>([get(a, "mu", n)?, get(a, "sd", n)?, get(a, "b", n + 1)?]);
        Ok(Self { none: arm("none")?, fuse: arm("fuse")? })
    }
    fn apply(m: &[Vec<f64>; 3], f: &[f64; N_CONF]) -> f64 {
        let mut x = f.to_vec();
        for (k, &a) in MAIN.iter().enumerate() { for &b in &MAIN[k..] { x.push(f[a] * f[b] / 10.0); } }
        let z = m[2][0] + x.iter().enumerate().map(|(k, v)| (v - m[0][k]) / m[1][k] * m[2][k + 1]).sum::<f64>();
        1.0 / (1.0 + (-z).exp())
    }
}

/// Features of answer `a` of spectrum `i`; `gap` is the fused margin (0 without voting).
fn features(i: usize, a: &str, gap: f64, len: usize, z: u8, all: &[Own], rel: &Relatives) -> [f64; N_CONF] {
    let o = &all[i];
    let lo = o.list.iter().map(|x| x.1).reduce(f64::min).unwrap_or(-20.0) - 1.0;
    let own = o.list.iter().find(|x| x.0 == a).map(|x| x.1);
    let s = own.unwrap_or(lo);
    let rest = o.list.iter().filter(|x| x.0 != a).map(|x| x.1).reduce(f64::max).unwrap_or(s - 8.0);
    let nb = &rel[i];
    let ag: Vec<(usize, f64)> = nb.iter().map(|x| (x.0 as usize, f64::from(x.1))).filter(|x| all[x.0].top.as_deref() == Some(a)).collect();
    let n = nb.len() as f64;
    [
        s.max(-20.0),
        if own.is_some() { (s - rest).clamp(-10.0, 10.0) } else { -10.0 },
        o.list[..o.own].iter().map(|x| x.1).reduce(f64::max).unwrap_or(-20.0),
        n.ln_1p(),
        (ag.len() as f64).ln_1p(),
        ag.len() as f64 / (n + 1.0),
        ag.iter().map(|x| x.1 * all[x.0].conf).sum::<f64>().ln_1p(),
        ag.iter().map(|x| all[x.0].conf).fold(0.0, f64::max),
        o.conf,
        f64::from(u8::from(o.top.as_deref() != Some(a))),
        len as f64,
        f64::from(u8::from(z >= 3)),
        gap.max(0.0).ln_1p(),
        gap / (n + 1.0),
    ]
}

/// Spectra per step of [`search`], in order of precursor mass.
const BLOCK: usize = 1024;
/// Most memory for graphs kept between a spectrum's own search and its voting (bytes).
/// Beyond it graphs are built again, with the same result.
const KEEP_BYTES: usize = 1 << 30;

/// What a spectrum still has to do.
#[derive(Clone, Copy)]
enum Task { List(usize), Own(usize), Vote(usize) }

/// Search every spectrum and, with `voting`, score the candidates its relatives offer.
///
/// Relatives have nearly the same mass, so working through the spectra by mass lets each
/// one go from its node list to its search to its voting within a few steps. Its graph
/// is then kept in memory for that short time instead of being built three times.
fn search(spectra: &[Spectrum], rel: &Relatives, cfg: &EngineConfig, m: &RelatedModels, voting: bool) -> Vec<Own> {
    let n = spectra.len();
    let crf = cfg.crf.as_deref().expect("checked when the models were loaded");
    let mut lists: Vec<OnceLock<NodeList>> = (0..n).map(|_| OnceLock::new()).collect();
    if let Some(c) = &m.share {
        let first = each(spectra, |i| if rel[i].is_empty() { NodeList::default() } else { node_list(&spectra[i], cfg, &crf.params, &crf.tables, None, 0.0) });
        let first: Vec<OnceLock<NodeList>> = first.into_iter().map(OnceLock::from).collect();
        lists = each(spectra, |i| if rel[i].is_empty() { NodeList::default() } else {
            node_list(&spectra[i], &m.group, &c.params, &c.tables, group_of(i, spectra, rel, &first, cfg).as_ref(), POST)
        }).into_iter().map(OnceLock::from).collect();
    }

    // the step of every task: after all the tasks whose results it reads
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| spectra[a].precursor_neutral_mass().total_cmp(&spectra[b].precursor_neutral_mass()));
    let mut list_at = vec![0; n];
    for (k, &i) in order.iter().enumerate() { list_at[i] = k / BLOCK; }
    let last = |of: &[usize], i: usize, most: usize| rel[i].iter().take(most).map(|x| of[x.0 as usize]).max().unwrap_or(0).max(of[i]);
    let own_at: Vec<usize> = (0..n).map(|i| if rel[i].is_empty() || m.share.is_some() { list_at[i] } else { last(&list_at, i, MAX_REL) + 1 }).collect();
    let mut steps: Vec<Vec<Task>> = Vec::new();
    let mut plan = |at: usize, t: Task| { if steps.len() <= at { steps.resize_with(at + 1, Vec::new); } steps[at].push(t); };
    for i in 0..n {
        if !rel[i].is_empty() && m.share.is_none() { plan(list_at[i], Task::List(i)); }
        plan(own_at[i], Task::Own(i));
        if voting && !rel[i].is_empty() { plan(last(&own_at, i, OFFER_FROM) + 1, Task::Vote(i)); }
    }

    // a spectrum without relatives keeps the single-spectrum models
    let begun: Vec<Mutex<Option<_>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let ready: Vec<Mutex<Option<Prepared>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let kept = AtomicUsize::new(0);
    let own: Vec<OnceLock<(Own, Vec<usize>)>> = (0..n).map(|_| OnceLock::new()).collect();
    let offered: Vec<OnceLock<Vec<(String, f64)>>> = (0..n).map(|_| OnceLock::new()).collect();
    let config = |i: usize| if rel[i].is_empty() { cfg } else { &m.group };
    let build = |i: usize, begun| prepare(&spectra[i], config(i), group_of(i, spectra, rel, &lists, cfg), begun);
    let run = |t: Task| match t {
        Task::List(i) => {
            let clean = preprocess(&spectra[i], &cfg.alphabet, &cfg.prep);
            let (list, nodes) = first_look(&clean, cfg, crf);
            let _ = lists[i].set(list);
            *begun[i].lock().unwrap() = Some((clean, nodes));
        }
        Task::Own(i) => {
            let mut p = build(i, begun[i].lock().unwrap().take());
            let o = Own::new(p.as_mut().map_or_else(Vec::new, |p| p.score(&spectra[i], config(i), &[], true)));
            let mut top: Vec<usize> = (0..o.list.len()).collect();
            top.sort_by(|&a, &b| o.list[b].1.total_cmp(&o.list[a].1));
            top.truncate(OFFER_TOP);
            let _ = own[i].set((o, top));
            if let (true, Some(p)) = (voting && !rel[i].is_empty(), p) {
                let size = p.size();
                if kept.fetch_add(size, Relaxed) + size <= KEEP_BYTES { *ready[i].lock().unwrap() = Some(p); } else { kept.fetch_sub(size, Relaxed); }
            }
        }
        Task::Vote(i) => {
            let held = ready[i].lock().unwrap().take();
            if let Some(p) = &held { kept.fetch_sub(p.size(), Relaxed); }
            let mine = &own[i].get().expect("searched in an earlier step").0;
            if mine.list.is_empty() { return; }
            let mut o: Vec<&str> = rel[i].iter().take(OFFER_FROM).flat_map(|x| {
                let (o, top) = own[x.0 as usize].get().expect("searched in an earlier step");
                top.iter().map(|&k| o.list[k].0.as_str())
            }).filter(|p| !mine.list.iter().any(|x| x.0 == *p)).collect();
            o.sort_unstable();
            o.dedup();
            if o.is_empty() { return; }
            let Some(mut p) = held.or_else(|| build(i, None)) else { return };
            let mut c = p.score(&spectra[i], config(i), &o, false);
            c.sort_by(|a, b| b.score.total_cmp(&a.score));
            let _ = offered[i].set(c.into_iter().map(|x| (canon(&x.peptide), x.score)).collect());
        }
    };
    for mut s in steps {
        // costly spectra first, so that no thread ends a step with a long task
        s.sort_by_key(|t| { let (Task::List(i) | Task::Own(i) | Task::Vote(i)) = *t; std::cmp::Reverse(spectra[i].peaks.len()) });
        s.par_iter().with_max_len(1).for_each(|&t| run(t));
    }
    own.into_iter().zip(offered).map(|(o, new)| {
        let mut o = o.into_inner().expect("every spectrum is searched").0;
        for (p, s) in new.into_inner().unwrap_or_default() { o.add(p, s); }
        o
    }).collect()
}

/// Sequence all spectra of one run (or several pooled ones) with evidence from relatives.
/// `voting` false keeps the shared fragments but lets every spectrum answer for itself.
///
/// Candidate scores are fused log-scores with voting and reranker scores without. Only the
/// first candidate's confidence is calibrated; the others are scaled down from it by score.
pub fn sequence_related(spectra: &[Spectrum], cfg: &EngineConfig, m: &RelatedModels, voting: bool) -> Vec<SequencingResult> {
    let rel = find_relatives(spectra);
    let crf = cfg.crf.as_deref().expect("checked when the models were loaded");
    let all = search(spectra, &rel, cfg, m, voting);
    let best: Vec<f64> = all.iter().map(Own::best).collect();
    let maps: Vec<HashMap<&str, f64>> = all.par_iter().map(|o| o.list.iter().map(|x| (x.0.as_str(), x.1)).collect()).collect();
    each(spectra, |i| {
        let s = &spectra[i];
        let mut ranked = if voting { fuse(i, &all, &best, &maps, &rel) } else {
            let mut l = all[i].list.clone();
            l.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
            l
        };
        ranked.truncate(cfg.k);
        let mut candidates = Vec::new();
        if let Some(first) = ranked.first() {
            let clean = preprocess(s, &cfg.alphabet, &cfg.prep);
            let total = cfg.model.total_residue_mass(clean.precursor_neutral_mass);
            let masses = |p: &str| -> Vec<f64> { parse(p, &crf.tables, &cfg.alphabet).unwrap_or_default().iter().map(|&r| crf.tables.mass[r as usize]).collect() };
            let gap = if !voting { 0.0 } else { ranked.get(1).map_or(10.0, |x| first.1 - x.1) };
            let model = if voting { &m.confidence.fuse } else { &m.confidence.none };
            let top = Confidence::apply(model, &features(i, &first.0, gap, masses(&first.0).len(), s.precursor_charge, &all, &rel));
            let unit = if voting { 1.0 } else { BETA };
            for (p, x) in &ranked {
                let conf = top * (unit * (x - first.1)).exp();
                let residue_confidence = bidirectional_residue_confidence(&clean.peaks, &masses(p), &cfg.model, total, cfg.scoring.tolerance, conf);
                candidates.push(Candidate { peptide: p.clone(), score: *x, confidence: conf, residue_confidence, kind: ResultKind::FullPeptide });
            }
        }
        SequencingResult { spectrum_id: s.id.clone(), precursor_mz: s.precursor_mz, precursor_charge: s.precursor_charge, candidates }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dn_core::Peak;

    fn spec(mz: f64, z: u8, at: &[f64]) -> Spectrum {
        Spectrum::new("s", mz, z, at.iter().map(|&m| Peak { mz: m, intensity: 10.0 }).collect())
    }

    #[test]
    fn relatives_need_the_same_mass_and_similar_peaks() {
        let (a, b) = ([200.0, 300.0, 410.0, 520.0], [210.0, 333.0, 444.0, 555.0]);
        let s = [spec(500.0, 2, &a), spec(500.004, 2, &a), spec(500.001, 2, &b), spec(500.02, 2, &a), spec(333.67091, 3, &a)];
        let r = find_relatives(&s);
        let ids = |i: usize| { let mut v: Vec<u32> = r[i].iter().map(|x| x.0).collect(); v.sort(); v };
        assert_eq!(ids(0), [1, 4]); // the same neutral mass at another charge counts
        assert_eq!(ids(1), [0, 4]);
        assert!(ids(2).is_empty()); // same mass, other peaks
        assert!(ids(3).is_empty()); // 40 ppm away
        assert!(find_relatives(&[]).is_empty());
    }

    #[test]
    fn canonical_spelling_joins_equal_masses() {
        assert_eq!(canon("PEPTIDE"), "PEPTLDE");
        assert_eq!(canon("AN[+0.98402]Q[+0.98402]M[+15.9949]K"), "ADEM[+15.9949]K");
    }

    #[test]
    fn relatives_can_overrule_a_close_call_but_not_a_clear_one() {
        let own = |l: &[(&str, f64)]| Own { list: l.iter().map(|x| (x.0.to_string(), x.1)).collect(), own: l.len(), top: l.first().map(|x| x.0.into()), conf: 0.5 };
        let run = |first: f64| {
            let all = [own(&[("AAK", first), ("GGK", 0.0)]), own(&[("GGK", 3.0), ("AAK", 0.0)]), own(&[])];
            let best: Vec<f64> = all.iter().map(Own::best).collect();
            let maps: Vec<HashMap<&str, f64>> = all.iter().map(|o| o.list.iter().map(|x| (x.0.as_str(), x.1)).collect()).collect();
            let rel: Relatives = vec![vec![(1, 0.5)], vec![(0, 0.5)], vec![(1, 0.5)]];
            (fuse(0, &all, &best, &maps, &rel)[0].0.clone(), fuse(2, &all, &best, &maps, &rel)[0].0.clone())
        };
        assert_eq!(run(1.0), ("GGK".into(), "GGK".into()));
        assert_eq!(run(9.0).0, "AAK");
    }
}
