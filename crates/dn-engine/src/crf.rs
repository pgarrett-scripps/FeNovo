//! Whole-path (CRF) scorer over the spectrum graph.
//!
//! Path score = sum over edges i->j with label (r1..rm), m = 1..3:
//!   s(j) + <e[rm], v(j)> + <g[r1], v(i)> + sum gamma[r] + pen[m] + err[m] * (1 - mass error/window)
//! where (s, v) come from a small MLP on the node features (or s from the GBDT).
//! Training loss = log Z(graph) - log Z(paths that spell the truth).

use crate::{prof, EngineConfig};
use crate::group::{Group, NodeList, GF, KEEP};
use dn_core::aa::Alphabet;
use dn_core::{IonModel, ProcessedSpectrum, ResidueLabel, Spectrum};
use dn_graph::{node_masses, FeatureCtx, GbdtModel, N_FEATURES};
use dn_prep::preprocess;
use dn_score::{Path, PathEdge};
use std::collections::HashMap;
use std::io::Write;

/// A trained CRF scorer ready for inference inside the engine.
pub struct Crf { pub params: Params, pub tables: Tables }

impl Crf {
    pub fn load(f: &str, cfg: &EngineConfig) -> Self { Crf { params: Params::load(f), tables: tables(cfg) } }
    /// k-best full-length candidates in CRF score order.
    pub fn paths(&self, clean: &ProcessedSpectrum, cfg: &EngineConfig, group: Option<&Group>) -> Vec<Path> {
        let t = prof::start();
        let g = featurise_clean(clean, cfg, &cfg.model, &self.tables, 3, group);
        prof::stop(&prof::CRF_GRAPH, t);
        let t = prof::start();
        let act = mlp(&self.params, &g);
        let pot = potentials(&self.params, &self.tables, &g, act.last().unwrap(), None);
        prof::stop(&prof::CRF_NET, t);
        decode_lazy(&self.tables, &g, &pot, cfg.k)
            .into_iter()
            .map(|(score, es)| to_path(&self.tables, score, es))
            .collect()
    }
}

/// A decoded path with its residues spelled out.
pub fn to_path(tb: &Tables, score: f64, es: Vec<(u16, u16)>) -> Path {
    let mut nodes = vec![0];
    let mut edges = Vec::new();
    for (j, lab) in es {
        let l = &tb.labels[lab as usize];
        let residues = l.ids[..l.n as usize].iter().map(|&r| ResidueLabel {
            symbol: tb.sym[r as usize].clone(), mass: tb.mass[r as usize] }).collect();
        nodes.push(j as usize);
        edges.push(PathEdge { residues, bridged: l.n > 1 });
    }
    Path { nodes, edges, score }
}

pub const R: usize = 20;
pub const H: usize = 64;
const TQ: usize = 32; // quantisation levels of the mass-match term

pub struct Label { pub mass: f64, pub ids: [u8; 3], pub n: u8 }

pub struct Tables { pub labels: Vec<Label>, /** first label at or above each mass bin */ first: Vec<u32>, pub mass: Vec<f64>, pub sym: Vec<String>, pub alphabet: Alphabet }

/// Mass-distinct alphabet: I, N(+.98) and Q(+.98) duplicate L, D and E exactly.
pub fn tables(cfg: &EngineConfig) -> Tables {
    let mut res: Vec<_> = cfg.alphabet.residues.clone();
    res.retain(|r| !(r.base == 'I' || ((r.base == 'N' || r.base == 'Q') && r.modification.is_some())));
    assert_eq!(res.len(), R);
    let mass: Vec<f64> = res.iter().map(|r| r.mass).collect();
    let mut labels = Vec::new();
    for a in 0..R {
        labels.push(Label { mass: mass[a], ids: [a as u8, 255, 255], n: 1 });
        for b in 0..R {
            labels.push(Label { mass: mass[a] + mass[b], ids: [a as u8, b as u8, 255], n: 2 });
            for c in 0..R {
                labels.push(Label { mass: mass[a] + mass[b] + mass[c], ids: [a as u8, b as u8, c as u8], n: 3 });
            }
        }
    }
    labels.sort_by(|x, y| x.mass.total_cmp(&y.mass).then(x.ids.cmp(&y.ids)));
    let sym = res.iter().map(|r| r.symbol.clone()).collect();
    let alphabet = Alphabet { residues: res, min_mass: cfg.alphabet.min_mass, max_mass: cfg.alphabet.max_mass };
    Tables { first: label_index(&labels), labels, mass, sym, alphabet }
}

const LABEL_BIN: f64 = 0.02;
fn label_index(labels: &[Label]) -> Vec<u32> {
    let bins = labels.last().map_or(0, |l| (l.mass / LABEL_BIN) as usize + 1);
    (0..=bins).map(|b| labels.partition_point(|l| l.mass < b as f64 * LABEL_BIN) as u32).collect()
}

impl Tables {
    /// Index of the first label with at least mass `m`.
    fn first_at(&self, m: f64) -> usize {
        // one bin of margin keeps rounding from starting too late
        let b = ((m / LABEL_BIN) as usize).saturating_sub(1).min(self.first.len() - 1);
        let mut k = self.first[b] as usize;
        while k < self.labels.len() && self.labels[k].mass < m { k += 1; }
        k
    }
}

#[derive(Clone, Copy)]
pub struct Edge { pub i: u16, pub j: u16, pub lab: u16, pub t: u8 }

/// `gf`: evidence from relatives per node, empty without any.
pub struct Graph { pub n: usize, pub feats: Vec<f32>, pub gf: Vec<f32>, pub nodes: Vec<f64>, pub edges: Vec<Edge>, pub truth: Vec<f64> }

pub fn truth_masses(s: &str) -> Option<Vec<f64>> {
    let std = Alphabet::standard();
    let (mut out, mut last): (Vec<f64>, char) = (vec![], ' ');
    let fix = |out: &mut Vec<f64>, last: char| {
        // fixed carbamidomethyl: some label sources leave it implicit
        if last == 'C' { if let Some(m) = out.last_mut() { if *m < 110.0 { *m += 57.02146; } } }
    };
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c.is_ascii_alphabetic() {
            fix(&mut out, last);
            out.push(std.base_residue(c)?.mass);
            last = c;
        } else if c == '(' || c == '[' {
            let tok: String = it.by_ref().take_while(|&d| d != ')' && d != ']').collect();
            *out.last_mut()? += tok.trim_start_matches('+').parse::<f64>().ok()?;
        }
    }
    fix(&mut out, last);
    Some(out)
}

pub fn exact(p: &[f64], t: &[f64]) -> bool {
    let (mut a, mut b) = (0.0, 0.0);
    p.len() == t.len() && p.iter().zip(t).all(|(x, y)| { a += x; b += y; (x - y).abs() < 0.1 && (a - b).abs() < 0.5 })
}

pub fn featurise(spec: &Spectrum, cfg: &EngineConfig, model: &IonModel, tb: &Tables, bridges: u8, group: Option<&Group>) -> Graph {
    let mut g = featurise_clean(&preprocess(spec, &cfg.alphabet, &cfg.prep), cfg, model, tb, bridges, group);
    g.truth = spec.ground_truth.as_deref().and_then(truth_masses).unwrap_or_default();
    g
}

/// Nodes, node features and candidate edges of a preprocessed spectrum.
pub fn featurise_clean(clean: &ProcessedSpectrum, cfg: &EngineConfig, model: &IonModel, tb: &Tables, bridges: u8, group: Option<&Group>) -> Graph {
    let own = own_nodes(clean, cfg, model, tb);
    connect(clean, own, cfg, model, tb, bridges, group)
}

/// A spectrum's own nodes, the same whatever its relatives add.
pub(crate) struct OwnNodes { total: f64, nodes: Vec<f64>, feats: Vec<f32> }

pub(crate) fn own_nodes(clean: &ProcessedSpectrum, cfg: &EngineConfig, model: &IonModel, tb: &Tables) -> OwnNodes {
    let mut sc = cfg.scoring.clone();
    sc.allow_pair_edges = false; // nodes only; edges are enumerated here
    sc.allow_triple_edges = false;
    let (total, mut nodes) = node_masses(clean, &tb.alphabet, model, &sc);
    nodes.sort_by(f64::total_cmp);
    let feats = node_features(clean, total, &nodes, cfg, model);
    OwnNodes { total, nodes, feats }
}

fn node_features(clean: &ProcessedSpectrum, total: f64, nodes: &[f64], cfg: &EngineConfig, model: &IonModel) -> Vec<f32> {
    let ctx = FeatureCtx::new(&clean.peaks, total, model, clean.precursor_charge, cfg.scoring.tolerance);
    let mut feats = vec![0f32; nodes.len() * N_FEATURES];
    for (m, f) in nodes.iter().zip(feats.chunks_mut(N_FEATURES)) { ctx.write(*m, f); }
    feats
}

/// The graph over a spectrum's own nodes and those its relatives add.
pub(crate) fn connect(clean: &ProcessedSpectrum, own: OwnNodes, cfg: &EngineConfig, model: &IonModel, tb: &Tables, bridges: u8, group: Option<&Group>) -> Graph {
    let OwnNodes { total, mut nodes, mut feats } = own;
    let mut extra = group.map(|g| g.borrow(&nodes, cfg.borrow_min, cfg.borrow_max)).unwrap_or_default();
    if !extra.is_empty() {
        extra.sort_by(f64::total_cmp);
        let more = node_features(clean, total, &extra, cfg, model);
        let (own, own_feats) = (std::mem::take(&mut nodes), std::mem::take(&mut feats));
        let (mut a, mut b) = (0, 0);
        while a < own.len() || b < extra.len() {
            let (from, f, k) = if b == extra.len() || (a < own.len() && own[a] <= extra[b]) { a += 1; (&own, &own_feats, a - 1) } else { b += 1; (&extra, &more, b - 1) };
            nodes.push(from[k]);
            feats.extend_from_slice(&f[k * N_FEATURES..(k + 1) * N_FEATURES]);
        }
    }
    let gf = group.map(|g| nodes.iter().flat_map(|m| g.at(*m, extra.contains(m))).collect()).unwrap_or_default();
    let n = nodes.len();
    let lab = &tb.labels;
    let mut edges = Vec::new();
    for i in 0..if bridges > 0 { n } else { 0 } {
        for j in i + 1..n {
            let gap = nodes[j] - nodes[i];
            if gap > 560.0 { break; }
            if gap < 57.0 { continue; }
            let w = cfg.scoring.tolerance.window(gap);
            let mut k = tb.first_at(gap - w);
            while k < lab.len() && lab[k].mass <= gap + w {
                if lab[k].n <= bridges {
                    let t = 1.0 - (lab[k].mass - gap).abs() / w;
                    edges.push(Edge { i: i as u16, j: j as u16, lab: k as u16, t: ((t * TQ as f64) as usize).min(TQ - 1) as u8 });
                }
                k += 1;
            }
        }
    }
    Graph { n, feats, gf, nodes, edges, truth: Vec::new() }
}

// ---------------------------------------------------------------- parameters
#[derive(Clone)]
pub struct Params { pub d: usize, /** inputs from relatives (0 or GF) */ pub x: usize, pub p: Vec<f32>, pub mean: Vec<f32>, pub std: Vec<f32>, pub gbdt: bool }
pub struct Off { pub w: [usize; 4], pub b: [usize; 4], pub e: usize, pub g: usize, pub vs: usize, pub vt: usize, pub gam: usize, pub pen: usize, pub err: usize, pub scale: usize, pub gl: usize, pub end: usize }

fn dims(d: usize, x: usize) -> [usize; 5] { [N_FEATURES + x, H, H, H, 1 + d] }
pub fn off(d: usize, x: usize) -> Off {
    let dm = dims(d, x);
    let (mut w, mut b, mut o) = ([0; 4], [0; 4], 0);
    for l in 0..4 { w[l] = o; o += dm[l] * dm[l + 1]; b[l] = o; o += dm[l + 1]; }
    let e = o; let g = e + R * d; let vs = g + R * d; let vt = vs + d; let gam = vt + d;
    let pen = gam + R; let err = pen + 3; let scale = err + 3;
    Off { w, b, e, g, vs, vt, gam, pen, err, scale, gl: scale + 2, end: scale + 2 + x }
}

pub struct Rng(pub u64);
impl Rng {
    pub fn u(&mut self) -> f64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0 >> 11) as f64 / (1u64 << 53) as f64 }
    // Kept at ten digits: the shipped model was initialised with this exact value.
    #[allow(clippy::approx_constant)]
    pub fn n(&mut self) -> f64 { (-2.0 * (1.0 - self.u()).ln()).sqrt() * (6.283185307 * self.u()).cos() }
}

impl Params {
    pub fn new(d: usize, seed: u64) -> Self {
        let o = off(d, 0);
        let mut r = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
        for _ in 0..8 { r.u(); }
        let mut p = vec![0f32; o.end];
        let dm = dims(d, 0);
        for l in 0..4 {
            let sd = if l == 3 { 0.1 / (dm[l] as f64).sqrt() } else { (2.0 / dm[l] as f64).sqrt() };
            for x in &mut p[o.w[l]..o.w[l] + dm[l] * dm[l + 1]] { *x = (r.n() * sd) as f32; }
        }
        for x in &mut p[o.e..o.gam] { *x = (r.n() * 0.1) as f32; }
        p[o.pen + 1] = -1.0; p[o.pen + 2] = -2.0; // shipped bridge penalties
        p[o.scale] = 1.0; p[o.scale + 1] = 0.5; // shipped node offset
        Params { d, x: 0, p, mean: vec![0.0; N_FEATURES], std: vec![1.0; N_FEATURES], gbdt: false }
    }
    /// Add zero-weight inputs for the evidence from relatives.
    pub fn with_group(&self) -> Self {
        assert_eq!(self.x, 0);
        let (o, p) = (off(self.d, 0), off(self.d, GF));
        let mut n = self.clone();
        n.x = GF;
        n.p = vec![0f32; p.end];
        n.p[..o.b[0]].copy_from_slice(&self.p[..o.b[0]]);
        n.p[p.b[0]..p.gl].copy_from_slice(&self.p[o.b[0]..]);
        n
    }
    pub fn save(&self, f: &str) {
        let mut w = std::fs::File::create(f).unwrap();
        writeln!(w, "{} {} {}", self.d, self.gbdt as u8, self.x).unwrap();
        for v in [&self.mean, &self.std, &self.p] {
            writeln!(w, "{}", v.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(" ")).unwrap();
        }
    }
    pub fn load(f: &str) -> Self {
        let s = std::fs::read_to_string(f).unwrap();
        let l: Vec<&str> = s.lines().collect();
        let h: Vec<usize> = l[0].split(' ').map(|x| x.parse().unwrap()).collect();
        let v = |s: &str| s.split(' ').map(|x| x.parse().unwrap()).collect::<Vec<f32>>();
        Params { d: h[0], x: h.get(2).copied().unwrap_or(0), gbdt: h[1] == 1, mean: v(l[1]), std: v(l[2]), p: v(l[3]) }
    }
}

/// Activations per layer: act[0] = standardised input, act[4] = output.
pub fn mlp(pr: &Params, g: &Graph) -> Vec<Vec<f32>> {
    let (o, dm) = (off(pr.d, pr.x), dims(pr.d, pr.x));
    let mut x = g.feats.clone();
    for row in x.chunks_mut(N_FEATURES) { for ((x, m), s) in row.iter_mut().zip(&pr.mean).zip(&pr.std) { *x = (*x - m) / s; } }
    if pr.x > 0 {
        let blank = [0f32; GF];
        x = x.chunks(N_FEATURES).enumerate().flat_map(|(k, r)| {
            let e = if g.gf.is_empty() { &blank[..] } else { &g.gf[k * GF..(k + 1) * GF] };
            r.iter().chain(e).copied()
        }).collect();
    }
    let mut act = vec![x];
    for l in 0..4 {
        let (a, b) = (dm[l], dm[l + 1]);
        let mut y = vec![0f32; g.n * b];
        for (xi, yi) in act[l].chunks(a).zip(y.chunks_mut(b)) {
            yi.copy_from_slice(&pr.p[o.b[l]..o.b[l] + b]);
            // weights are stored [in][out] so the inner loop vectorises
            for (k, &v) in xi.iter().enumerate() {
                if v != 0.0 { let w = &pr.p[o.w[l] + k * b..o.w[l] + (k + 1) * b]; for q in 0..b { yi[q] += v * w[q]; } }
            }
            if l < 3 { for v in yi.iter_mut() { *v = v.max(0.0); } }
        }
        act.push(y);
    }
    act
}

fn mlp_back(pr: &Params, act: &[Vec<f32>], dout: Vec<f32>, gr: &mut [f32]) {
    let (o, dm) = (off(pr.d, pr.x), dims(pr.d, pr.x));
    let mut dy = dout;
    for l in (0..4).rev() {
        let (a, b) = (dm[l], dm[l + 1]);
        let mut dx = vec![0f32; dy.len() / b * a];
        for ((xi, yi), dxi) in act[l].chunks(a).zip(dy.chunks(b)).zip(dx.chunks_mut(a)) {
            for q in 0..b { gr[o.b[l] + q] += yi[q]; }
            for (k, &v) in xi.iter().enumerate() {
                if l > 0 && v == 0.0 { continue; } // dead ReLU: no weight or input gradient
                let gw = &mut gr[o.w[l] + k * b..o.w[l] + (k + 1) * b];
                for q in 0..b { gw[q] += v * yi[q]; }
                if l > 0 {
                    let w = &pr.p[o.w[l] + k * b..o.w[l] + (k + 1) * b];
                    let mut s = 0f32; for q in 0..b { s += w[q] * yi[q]; }
                    dxi[k] = s;
                }
            }
        }
        dy = dx;
    }
}

/// Per-node residue scores: ne[j][r] entering with last residue r, ng[i][r] leaving with first residue r.
pub struct Pot { pub ne: Vec<f64>, pub ng: Vec<f64>, pub lab: Vec<f64>, pub err: [[f64; TQ]; 3], pub raw: Vec<f64> }

fn node_vec<'a>(pr: &'a Params, o: &Off, out: &'a [f32], n: usize, k: usize) -> &'a [f32] {
    let d = pr.d;
    if k == 0 { &pr.p[o.vs..o.vs + d] } else if k == n - 1 { &pr.p[o.vt..o.vt + d] } else { &out[k * (d + 1) + 1..(k + 1) * (d + 1)] }
}

pub fn potentials(pr: &Params, tb: &Tables, g: &Graph, out: &[f32], gb: Option<&GbdtModel>) -> Pot {
    let (o, d, n) = (off(pr.d, pr.x), pr.d, g.n);
    let (mut ne, mut ng) = (vec![0f64; n * R], vec![0f64; n * R]);
    let mut raw = vec![0f64; n];
    // residue embeddings by dimension, so the sums below run over all residues at once
    let turn = |at: usize| -> Vec<[f32; R]> { (0..d).map(|q| std::array::from_fn(|r| pr.p[at + r * d + q])).collect() };
    let (enter, leave) = (turn(o.e), turn(o.g));
    for k in 0..n {
        let s = if k == 0 || k == n - 1 { 0.0 } else {
            raw[k] = match gb { Some(m) => m.predict_raw(&g.feats[k * N_FEATURES..(k + 1) * N_FEATURES]), None => out[k * (d + 1)] as f64 };
            raw[k] * pr.p[o.scale] as f64 + pr.p[o.scale + 1] as f64
                + if pr.x > 0 && !g.gf.is_empty() { (0..GF).map(|q| (pr.p[o.gl + q] * g.gf[k * GF + q]) as f64).sum() } else { 0.0 }
        };
        let v = node_vec(pr, &o, out, n, k);
        let (mut a, mut b) = ([0f32; R], [0f32; R]);
        for ((x, e), g) in v.iter().zip(&enter).zip(&leave) {
            for r in 0..R { a[r] += x * e[r]; b[r] += x * g[r]; }
        }
        for r in 0..R { ne[k * R + r] = s + a[r] as f64; ng[k * R + r] = b[r] as f64; }
    }
    let lab = tb.labels.iter().map(|l| pr.p[o.pen + l.n as usize - 1] as f64 + l.ids[..l.n as usize].iter().map(|&r| pr.p[o.gam + r as usize] as f64).sum::<f64>()).collect();
    let mut err = [[0f64; TQ]; 3];
    for (m, row) in err.iter_mut().enumerate() { for (t, e) in row.iter_mut().enumerate() { *e = pr.p[o.err + m] as f64 * (t as f64 + 0.5) / TQ as f64; } }
    Pot { ne, ng, lab, err, raw }
}

#[inline]
pub fn ends(l: &Label) -> (usize, usize) { (l.ids[0] as usize, l.ids[l.n as usize - 1] as usize) }

/// Edges that lie on a path spelling the truth, as (edge, truth position before it).
pub fn truth_edges(g: &Graph, tb: &Tables) -> Vec<(u32, u8)> {
    let l = g.truth.len();
    if l == 0 || l > 60 { return vec![]; }
    let mut act = vec![0u64; g.n]; // bit p set: node reachable having spelled p residues
    act[0] = 1;
    let mut tr: Vec<(u32, u8)> = vec![];
    for (ei, e) in g.edges.iter().enumerate() {
        let mut a = act[e.i as usize];
        if a == 0 { continue; }
        let lb = &tb.labels[e.lab as usize];
        let m = lb.n as usize;
        while a != 0 {
            let p = a.trailing_zeros() as usize; a &= a - 1;
            if p + m <= l && (0..m).all(|q| (tb.mass[lb.ids[q] as usize] - g.truth[p + q]).abs() < 0.1) {
                act[e.j as usize] |= 1 << (p + m); tr.push((ei as u32, p as u8));
            }
        }
    }
    if act[g.n - 1] >> l & 1 == 0 { return vec![]; }
    // keep only transitions that can still reach (sink, l)
    let mut back = vec![0u64; g.n];
    back[g.n - 1] = 1 << l;
    let mut keep: Vec<(u32, u8)> = vec![];
    for &(ei, p) in tr.iter().rev() {
        let e = g.edges[ei as usize];
        let m = tb.labels[e.lab as usize].n;
        if back[e.j as usize] >> (p + m) & 1 == 1 { back[e.i as usize] |= 1 << p; keep.push((ei, p)); }
    }
    keep.reverse();
    keep
}

/// The best [`group::KEEP`](crate::group::KEEP) nodes of a spectrum, to share with its relatives.
/// `post` 0..1 blends the whole-path log-odds into the single-node ones; with `group`
/// the spectrum first takes in the evidence of its own relatives.
pub fn node_list(spec: &Spectrum, cfg: &EngineConfig, pr: &Params, tb: &Tables, group: Option<&Group>, post: f32) -> NodeList {
    list_of(&featurise(spec, cfg, &cfg.model, tb, if post > 0.0 { 3 } else { 0 }, group), pr, tb, spec.precursor_charge, post)
}

/// The node list of a spectrum on its own, and its nodes for building the full graph later.
pub(crate) fn first_look(clean: &ProcessedSpectrum, cfg: &EngineConfig, crf: &Crf) -> (NodeList, OwnNodes) {
    let own = own_nodes(clean, cfg, &cfg.model, &crf.tables);
    let g = Graph { n: own.nodes.len(), feats: own.feats, gf: vec![], nodes: own.nodes, edges: vec![], truth: vec![] };
    let l = list_of(&g, &crf.params, &crf.tables, clean.precursor_charge, 0.0);
    (l, OwnNodes { total: own.total, nodes: g.nodes, feats: g.feats })
}

fn list_of(g: &Graph, pr: &Params, tb: &Tables, z: u8, post: f32) -> NodeList {
    let q = if post > 0.0 { node_posterior(pr, tb, g) } else { None };
    let (a, o) = (mlp(pr, g), off(pr.d, pr.x));
    let mut k: Vec<(f64, f32)> = (1..g.n - 1).map(|k| {
        let l = a[4][k * (pr.d + 1)] * pr.p[o.scale] + pr.p[o.scale + 1];
        (g.nodes[k], q.as_ref().map_or(l, |q| post * q[k] as f32 + (1.0 - post) * l))
    }).collect();
    k.sort_by(|a, b| b.1.total_cmp(&a.1));
    k.truncate(KEEP);
    k.sort_by(|a, b| a.0.total_cmp(&b.0));
    NodeList { total: *g.nodes.last().unwrap(), z, mass: k.iter().map(|x| x.0).collect(), logit: k.iter().map(|x| x.1).collect() }
}

/// Log-odds that each node lies on the peptide's path, over all complete peptides
/// (forward-backward). None if no path spans the precursor.
pub fn node_posterior(pr: &Params, tb: &Tables, g: &Graph) -> Option<Vec<f64>> {
    let pot = potentials(pr, tb, g, mlp(pr, g).last().unwrap(), None);
    let w: Vec<f64> = g.edges.iter().map(|e| {
        let l = &tb.labels[e.lab as usize];
        let (f, la) = ends(l);
        let c = |v: f64| v.clamp(-40.0, 40.0);
        (c(pot.ne[e.j as usize * R + la]) + c(pot.ng[e.i as usize * R + f]) + c(pot.lab[e.lab as usize]) + pot.err[l.n as usize - 1][e.t as usize]).exp()
    }).collect();
    let (mut a, mut b) = (vec![0f64; g.n], vec![0f64; g.n]);
    a[0] = 1.0; b[g.n - 1] = 1.0;
    for (e, w) in g.edges.iter().zip(&w) { a[e.j as usize] += a[e.i as usize] * w; }
    for (e, w) in g.edges.iter().zip(&w).rev() { b[e.i as usize] += b[e.j as usize] * w; }
    let z = a[g.n - 1];
    if !(z.is_finite() && z > 0.0) { return None; }
    Some((0..g.n).map(|k| { let p = (a[k] * b[k] / z).clamp(1e-6, 1.0 - 1e-6); (p / (1.0 - p)).ln() }).collect())
}

/// Loss and gradient for one spectrum; None if the truth cannot be spelled.
pub fn crf_grad(pr: &Params, tb: &Tables, g: &Graph, gb: Option<&GbdtModel>, train_mlp: bool, gr: &mut [f32]) -> Option<f64> {
    let tr = truth_edges(g, tb);
    if tr.is_empty() { return None; }
    let (o, d, n) = (off(pr.d, pr.x), pr.d, g.n);
    let act = if gb.is_some() { vec![vec![0f32; n * (d + 1)]; 5] } else { mlp(pr, g) };
    let pot = potentials(pr, tb, g, &act[4], gb);
    let x = |v: &[f64]| v.iter().map(|a| a.clamp(-40.0, 40.0).exp()).collect::<Vec<f64>>();
    let (ne, ng, lab) = (x(&pot.ne), x(&pot.ng), x(&pot.lab));
    let mut err = pot.err;
    for r in err.iter_mut() { for v in r.iter_mut() { *v = v.exp(); } }
    let wt: Vec<f64> = g.edges.iter().map(|e| {
        let l = &tb.labels[e.lab as usize];
        let (f, la) = ends(l);
        ne[e.j as usize * R + la] * ng[e.i as usize * R + f] * lab[e.lab as usize] * err[l.n as usize - 1][e.t as usize]
    }).collect();
    let (mut a, mut b) = (vec![0f64; n], vec![0f64; n]);
    a[0] = 1.0; b[n - 1] = 1.0;
    // edges are grouped by i ascending, so one forward and one reverse sweep suffice
    for (e, w) in g.edges.iter().zip(&wt) { a[e.j as usize] += a[e.i as usize] * w; }
    for (e, w) in g.edges.iter().zip(&wt).rev() { b[e.i as usize] += b[e.j as usize] * w; }
    let z = a[n - 1];
    // truth-restricted recursion
    let mut fa: HashMap<(u16, u8), f64> = HashMap::new();
    let mut fb: HashMap<(u16, u8), f64> = HashMap::new();
    let l = g.truth.len() as u8;
    fa.insert((0, 0), 1.0); fb.insert((n as u16 - 1, l), 1.0);
    for &(ei, p) in &tr {
        let e = g.edges[ei as usize]; let m = tb.labels[e.lab as usize].n;
        let v = fa[&(e.i, p)] * wt[ei as usize]; *fa.entry((e.j, p + m)).or_insert(0.0) += v;
    }
    for &(ei, p) in tr.iter().rev() {
        let e = g.edges[ei as usize]; let m = tb.labels[e.lab as usize].n;
        let v = fb[&(e.j, p + m)] * wt[ei as usize]; *fb.entry((e.i, p)).or_insert(0.0) += v;
    }
    let zt = fa[&(n as u16 - 1, l)];
    if !(z.is_finite() && z > 0.0 && zt > 0.0) { return None; }
    let (mut dne, mut dng, mut dlab) = (vec![0f64; n * R], vec![0f64; n * R], vec![0f64; tb.labels.len()]);
    let mut add = |e: &Edge, p: f64, gr: &mut [f32]| {
        let lb = &tb.labels[e.lab as usize]; let (f, la) = ends(lb);
        dne[e.j as usize * R + la] += p; dng[e.i as usize * R + f] += p; dlab[e.lab as usize] += p;
        gr[o.err + lb.n as usize - 1] += (p * (e.t as f64 + 0.5) / TQ as f64) as f32;
    };
    for (e, w) in g.edges.iter().zip(&wt) {
        let p = a[e.i as usize] * w * b[e.j as usize] / z;
        if p > 1e-9 { add(e, p, gr); }
    }
    for &(ei, p) in &tr {
        let e = &g.edges[ei as usize]; let m = tb.labels[e.lab as usize].n;
        add(e, -fa[&(e.i, p)] * wt[ei as usize] * fb[&(e.j, p + m)] / zt, gr);
    }
    for (l, &q) in tb.labels.iter().zip(&dlab) {
        if q != 0.0 { gr[o.pen + l.n as usize - 1] += q as f32; for &r in &l.ids[..l.n as usize] { gr[o.gam + r as usize] += q as f32; } }
    }
    let mut dout = vec![0f32; n * (d + 1)];
    for k in 0..n {
        let v = node_vec(pr, &o, &act[4], n, k).to_vec();
        let ds: f64 = dne[k * R..(k + 1) * R].iter().sum();
        let mut dv = vec![0f32; d];
        for r in 0..R {
            let (x, y) = (dne[k * R + r] as f32, dng[k * R + r] as f32);
            for q in 0..d {
                dv[q] += x * pr.p[o.e + r * d + q] + y * pr.p[o.g + r * d + q];
                gr[o.e + r * d + q] += x * v[q]; gr[o.g + r * d + q] += y * v[q];
            }
        }
        if k == 0 { for q in 0..d { gr[o.vs + q] += dv[q]; } }
        else if k == n - 1 { for q in 0..d { gr[o.vt + q] += dv[q]; } }
        else {
            gr[o.scale] += (ds * pot.raw[k]) as f32; gr[o.scale + 1] += ds as f32;
            if pr.x > 0 && !g.gf.is_empty() { for q in 0..GF { gr[o.gl + q] += ds as f32 * g.gf[k * GF + q]; } }
            dout[k * (d + 1)] = ds as f32 * pr.p[o.scale];
            dout[k * (d + 1) + 1..(k + 1) * (d + 1)].copy_from_slice(&dv);
        }
    }
    if train_mlp && gb.is_none() { mlp_back(pr, &act, dout, gr); }
    Some(z.ln() - zt.ln())
}

/// Per-node binary cross-entropy with the shipped node labels (fragment tolerance).
pub fn node_grad(pr: &Params, g: &Graph, tol: dn_core::Tolerance, gr: &mut [f32]) -> Option<f64> {
    if g.truth.len() < 2 { return None; }
    let act = mlp(pr, g);
    let mut pre = vec![]; let mut a = 0.0;
    for m in &g.truth[..g.truth.len() - 1] { a += m; pre.push(a); }
    let mut dout = vec![0f32; g.n * (pr.d + 1)];
    let mut loss = 0.0;
    for k in 1..g.n - 1 {
        let y = pre.iter().any(|p| (p - g.nodes[k]).abs() <= tol.window(g.nodes[k])) as u8 as f64;
        let s = act[4][k * (pr.d + 1)] as f64;
        let p = 1.0 / (1.0 + (-s).exp());
        loss += if y > 0.5 { -(p.max(1e-12)).ln() } else { -((1.0 - p).max(1e-12)).ln() };
        dout[k * (pr.d + 1)] = (p - y) as f32;
    }
    mlp_back(pr, &act, dout, gr);
    Some(loss)
}

// ------------------------------------------------------------------ decoding
#[derive(Clone, Copy)]
struct Ent { s: f64, h: u64, prev: u16, rank: u16, lab: u16 }

fn trim(b: &mut Vec<Ent>, k: usize) {
    // one entry per spelled prefix, best score kept; ties broken by hash
    b.sort_unstable_by(|x, y| x.h.cmp(&y.h).then(y.s.total_cmp(&x.s)));
    b.dedup_by_key(|e| e.h);
    b.sort_unstable_by(|x, y| y.s.total_cmp(&x.s).then(x.h.cmp(&y.h)));
    b.truncate(k);
}

/// k-best residue sequences.
pub fn decode(tb: &Tables, g: &Graph, pot: &Pot, k: usize) -> Vec<(f64, Vec<u8>)> {
    decode_edges(tb, g, pot, k).into_iter().map(|(s, e)| (s, e.iter().flat_map(|&(_, l)| {
        let l = &tb.labels[l as usize]; l.ids[..l.n as usize].iter().copied() }).collect())).collect()
}

/// k-best paths as (score, [(destination node, label index)]), unique by spelled sequence.
pub fn decode_edges(tb: &Tables, g: &Graph, pot: &Pot, k: usize) -> Vec<(f64, Vec<(u16, u16)>)> {
    let n = g.n;
    let mut buf: Vec<Vec<Ent>> = vec![vec![]; n];
    let mut th = vec![f64::NEG_INFINITY; n];
    buf[0].push(Ent { s: 0.0, h: 1, prev: 0, rank: 0, lab: u16::MAX });
    let mut ei = 0;
    for v in 0..n - 1 {
        if v > 0 { trim(&mut buf[v], k); }
        let (l, r) = buf.split_at_mut(v + 1);
        let src = &l[v];
        while ei < g.edges.len() && g.edges[ei].i as usize == v {
            let e = g.edges[ei]; ei += 1;
            if src.is_empty() { continue; }
            let j = e.j as usize;
            let lb = &tb.labels[e.lab as usize]; let (f, la) = ends(lb);
            let w = pot.ne[j * R + la] + pot.ng[v * R + f] + pot.lab[e.lab as usize] + pot.err[lb.n as usize - 1][e.t as usize];
            let dst = &mut r[j - v - 1];
            for (rank, x) in src.iter().enumerate() {
                let s = x.s + w;
                if s < th[j] { break; }
                let h = spell(x.h, lb);
                dst.push(Ent { s, h, prev: v as u16, rank: rank as u16, lab: e.lab });
            }
            if dst.len() >= 8 * k { trim(dst, k); if dst.len() == k { th[j] = dst[k - 1].s; } }
        }
    }
    trim(&mut buf[n - 1], k);
    buf[n - 1].iter().map(|e| {
        let mut seq = vec![]; let mut c = *e; let mut at = n as u16 - 1;
        while c.lab != u16::MAX {
            seq.push((at, c.lab)); at = c.prev;
            c = buf[c.prev as usize][c.rank as usize];
        }
        seq.reverse();
        (e.s, seq)
    }).collect()
}


/// Edge entering a node, with its whole weight.
struct In { w: f64, src: u16, lab: u16 }

/// Next unexplored extension of a source node's ranked list along one edge.
struct Cand { s: f64, e: u32, rank: u16 }
impl PartialEq for Cand { fn eq(&self, o: &Self) -> bool { self.cmp(o).is_eq() } }
impl Eq for Cand {}
impl PartialOrd for Cand { fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(o)) } }
impl Ord for Cand { fn cmp(&self, o: &Self) -> std::cmp::Ordering { self.s.total_cmp(&o.s).then(o.e.cmp(&self.e)) } }

#[derive(Default)]
struct Ranked { heap: std::collections::BinaryHeap<Cand>, out: Vec<Ent>, last: Option<(u32, u16)>, open: bool }

struct Lazy<'a> { tb: &'a Tables, k: usize, inc: Vec<In>, start: Vec<u32>, best: Vec<f64>, st: Vec<Ranked> }

impl Lazy<'_> {
    /// Extend node `v`'s ranked list of distinct prefixes until it holds rank `r`; false if it has none.
    fn ensure(&mut self, v: usize, r: usize) -> bool {
        if !self.st[v].open {
            self.st[v].open = true;
            let (a, b) = (self.start[v] as usize, self.start[v + 1] as usize);
            let c: Vec<Cand> = (a..b).filter_map(|e| {
                let s = self.best[self.inc[e].src as usize] + self.inc[e].w;
                (s > f64::NEG_INFINITY).then_some(Cand { s, e: e as u32, rank: 0 })
            }).collect();
            self.st[v].heap = c.into();
        }
        while self.st[v].out.len() <= r {
            if self.st[v].out.len() >= self.k { return false; }
            if let Some((e, rank)) = self.st[v].last.take() {
                let (src, w) = (self.inc[e as usize].src as usize, self.inc[e as usize].w);
                if self.ensure(src, rank as usize + 1) {
                    let s = self.st[src].out[rank as usize + 1].s + w;
                    self.st[v].heap.push(Cand { s, e, rank: rank + 1 });
                }
            }
            let Some(c) = self.st[v].heap.pop() else { return false };
            let (src, lab) = (self.inc[c.e as usize].src, self.inc[c.e as usize].lab);
            self.ensure(src as usize, c.rank as usize);
            let lb = &self.tb.labels[lab as usize];
            let h = spell(self.st[src as usize].out[c.rank as usize].h, lb);
            let node = &mut self.st[v];
            node.last = Some((c.e, c.rank));
            if !node.out.iter().any(|x| x.h == h) { node.out.push(Ent { s: c.s, h, prev: src, rank: c.rank, lab }); }
        }
        true
    }
}

/// Extend a prefix hash by a label's residues.
fn spell(mut h: u64, lb: &Label) -> u64 {
    for &q in &lb.ids[..lb.n as usize] { h = (h ^ (q as u64 + 1)).wrapping_mul(0x9E3779B97F4A7C15); h ^= h >> 29; }
    h
}

/// Same result as [`decode_edges`], but ranked lists are extended only as far as the
/// sink's `k` best paths need (lazy k-best; Huang & Chiang 2005, algorithm 3).
pub fn decode_lazy(tb: &Tables, g: &Graph, pot: &Pot, k: usize) -> Vec<(f64, Vec<(u16, u16)>)> {
    let n = g.n;
    if n == 0 || k == 0 { return Vec::new(); }
    let mut start = vec![0u32; n + 1];
    for e in &g.edges { start[e.j as usize + 1] += 1; }
    for j in 0..n { start[j + 1] += start[j]; }
    let mut at = start.clone();
    let mut inc: Vec<In> = Vec::with_capacity(g.edges.len());
    inc.resize_with(g.edges.len(), || In { w: 0.0, src: 0, lab: 0 });
    let mut best = vec![f64::NEG_INFINITY; n];
    best[0] = 0.0;
    // edges are ordered by source, and every source precedes its destinations
    for e in &g.edges {
        let (i, j) = (e.i as usize, e.j as usize);
        let lb = &tb.labels[e.lab as usize];
        let (f, la) = ends(lb);
        let w = pot.ne[j * R + la] + pot.ng[i * R + f] + pot.lab[e.lab as usize] + pot.err[lb.n as usize - 1][e.t as usize];
        inc[at[j] as usize] = In { w, src: e.i, lab: e.lab };
        at[j] += 1;
        best[j] = best[j].max(best[i] + w);
    }
    let mut z = Lazy { tb, k, inc, start, best, st: Vec::new() };
    z.st.resize_with(n, Ranked::default);
    z.st[0].open = true;
    z.st[0].out.push(Ent { s: 0.0, h: 1, prev: 0, rank: 0, lab: u16::MAX });
    z.ensure(n - 1, k - 1);
    z.st[n - 1].out.iter().map(|e| {
        let (mut seq, mut c, mut at) = (vec![], *e, n as u16 - 1);
        while c.lab != u16::MAX {
            seq.push((at, c.lab));
            at = c.prev;
            c = z.st[c.prev as usize].out[c.rank as usize];
        }
        seq.reverse();
        (e.s, seq)
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_index_finds_the_first_label_at_or_above_a_mass() {
        let mut r = Rng(3);
        let mut labels: Vec<Label> = (0..500).map(|_| Label { mass: 57.0 + r.u() * 500.0, ids: [0, 255, 255], n: 1 }).collect();
        labels.sort_by(|a, b| a.mass.total_cmp(&b.mass));
        let tb = Tables { first: label_index(&labels), labels, mass: vec![], sym: vec![], alphabet: Alphabet::standard() };
        let mut at: Vec<f64> = (0..2000).map(|_| r.u() * 600.0).collect();
        at.extend(tb.labels.iter().map(|l| l.mass));
        for m in at { assert_eq!(tb.first_at(m), tb.labels.partition_point(|l| l.mass < m)); }
        assert_eq!(tb.first_at(1e4), tb.labels.len());
    }

    #[test]
    fn lazy_and_eager_decoding_agree() {
        let mut r = Rng(7);
        let labels: Vec<Label> = (0..60).map(|x| {
            let n = 1 + x % 3;
            Label { mass: 0.0, ids: std::array::from_fn(|i| if i < n { (r.u() * 4.0) as u8 } else { 0 }), n: n as u8 }
        }).collect();
        let tb = Tables { first: vec![], labels, mass: vec![], sym: vec![], alphabet: Alphabet::standard() };
        for case in 0..200 {
            let n = 2 + case % 12;
            let mut edges = vec![];
            for i in 0..n { for j in i + 1..n { for lab in 0..60 {
                if r.u() < 0.08 { edges.push(Edge { i: i as u16, j: j as u16, lab, t: (r.u() * TQ as f64) as u8 }); }
            } } }
            let mut v = |m: usize| (0..m).map(|_| r.u() * 6.0 - 3.0).collect::<Vec<f64>>();
            let pot = Pot { ne: v(n * R), ng: v(n * R), lab: v(60), err: [[0.1; TQ]; 3], raw: vec![] };
            let g = Graph { n, feats: vec![], gf: vec![], nodes: vec![], edges, truth: vec![] };
            for k in [1, 5, 40] {
                assert_eq!(decode_edges(&tb, &g, &pot, k), decode_lazy(&tb, &g, &pot, k));
            }
        }
    }
}
