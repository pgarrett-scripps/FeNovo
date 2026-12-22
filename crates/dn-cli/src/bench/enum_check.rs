//! Permissive-direction check of the force-the-true-path formability test.
//!
//! `true_path_diagnostic` decides "formable" with a truth-guided dynamic program
//! over (node, residue-position) states. Its self-check (correctly sequenced
//! spectra must be formable) can only catch a test that is too strict on spectra
//! the engine already solved. This module checks the other direction on a seeded
//! sample of spectra the test calls NOT formable: it enumerates, by depth-first
//! search with no memoization, every source-to-sink path in the same scored graph
//! (every single, pair and triple edge the graph has), and accepts a path iff it
//! spells the truth under the benchmark's own exact-match metric (`is_exact`).
//! Any accepted path is a disagreement: the test called it unspellable, yet a
//! path spells it.
//!
//! Pruning is sound, not heuristic: `is_exact` on equal-length sequences requires
//! every position i to match truth position i (residue mass within `AA_TOL`,
//! cumulative prefix mass within `PREFIX_TOL`), so a path prefix that fails at
//! some position can never be completed into an exact match. Every surviving
//! full path is confirmed with `is_exact` itself.
//!
//! A positive control runs the same enumerator on an equally sized seeded sample
//! of spectra the test calls formable; an enumerator that never finds a path
//! would otherwise "agree" with every not-formable call trivially.

use super::*;
use std::path::PathBuf;

pub struct EnumCheckOpts {
    pub n: usize,
    pub seed: u64,
    pub out: PathBuf,
    pub keep_all_bridges: bool,
}

/// One beam-loss spectrum the force-the-true-path test classified.
pub(crate) struct TpRecord {
    pub(crate) spectrum: usize,
    pub(crate) formable: bool,
    pub(crate) class: &'static str,
    pub(crate) truth: Vec<f64>,
}

/// Hard cap on DFS edge expansions per spectrum. Hitting it marks the spectrum
/// inconclusive rather than silently counting it as agreement.
const MAX_EXPANSIONS: u64 = 200_000_000;

struct Dfs<'a> {
    g: &'a dn_graph::SpectrumGraph,
    truth: &'a [f64],
    tp: Vec<f64>,
    masses: Vec<f64>,
    expansions: u64,
    truncated: bool,
    found: bool,
}

impl Dfs<'_> {
    fn walk(&mut self, node: usize, p: usize, pp: f64) {
        if self.found || self.truncated {
            return;
        }
        if node == self.g.sink {
            if p == self.truth.len() && is_exact(&self.masses, self.truth) {
                self.found = true;
            }
            return;
        }
        let n = self.truth.len();
        for edge in &self.g.adj[node] {
            self.expansions += 1;
            if self.expansions > MAX_EXPANSIONS {
                self.truncated = true;
                return;
            }
            let idxs = edge.label.indices();
            if p + idxs.len() > n {
                continue;
            }
            let mut acc = pp;
            let mut ok = true;
            for (k, &idx) in idxs.iter().enumerate() {
                let m = self.g.residues[idx as usize].mass;
                acc += m;
                let q = p + k;
                if (m - self.truth[q]).abs() >= AA_TOL || (acc - self.tp[q]).abs() >= PREFIX_TOL {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            for &idx in &idxs {
                self.masses.push(self.g.residues[idx as usize].mass);
            }
            self.walk(edge.to, p + idxs.len(), acc);
            for _ in &idxs {
                self.masses.pop();
            }
            if self.found || self.truncated {
                return;
            }
        }
    }
}

struct Outcome {
    found: bool,
    truncated: bool,
    expansions: u64,
    nodes: usize,
    edges: usize,
}

fn enumerate(spec: &Spectrum, cfg: &EngineConfig, truth: &[f64]) -> Outcome {
    let g = dn_engine::diagnostic_graph(spec, cfg);
    let mut tp = Vec::with_capacity(truth.len());
    let mut acc = 0.0;
    for &m in truth {
        acc += m;
        tp.push(acc);
    }
    let mut d = Dfs {
        g: &g,
        truth,
        tp,
        masses: Vec::with_capacity(truth.len()),
        expansions: 0,
        truncated: false,
        found: false,
    };
    d.walk(g.source, 0, 0.0);
    Outcome {
        found: d.found,
        truncated: d.truncated,
        expansions: d.expansions,
        nodes: g.nodes.len(),
        edges: g.adj.iter().map(|a| a.len()).sum(),
    }
}

/// splitmix64: a fixed, dependency-free generator so the sample is reproducible
/// from the seed alone.
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Seeded partial Fisher-Yates over `pool` (kept in spectrum order first, so the
/// draw depends only on the seed and the classification).
fn sample(mut pool: Vec<&TpRecord>, n: usize, seed: u64) -> Vec<&TpRecord> {
    pool.sort_by_key(|r| r.spectrum);
    let mut st = seed;
    let k = n.min(pool.len());
    for i in 0..k {
        let j = i + (splitmix(&mut st) % (pool.len() - i) as u64) as usize;
        pool.swap(i, j);
    }
    pool.truncate(k);
    pool.sort_by_key(|r| r.spectrum);
    pool
}

fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

pub(crate) fn run(spectra: &[Spectrum], cfg: &EngineConfig, recs: &[TpRecord], opts: &EnumCheckOpts) {
    let nf: Vec<&TpRecord> = recs.iter().filter(|r| !r.formable).collect();
    let fm: Vec<&TpRecord> = recs.iter().filter(|r| r.formable).collect();
    let (nf_pop, fm_pop) = (nf.len(), fm.len());
    let nf_s = sample(nf, opts.n, opts.seed);
    let fm_s = sample(fm, opts.n, opts.seed ^ 0xC0FF_EE00);

    let go = |set: &[&TpRecord]| -> Vec<Outcome> {
        set.par_iter().map(|r| enumerate(&spectra[r.spectrum], cfg, &r.truth)).collect()
    };
    let nf_o = go(&nf_s);
    let fm_o = go(&fm_s);

    let disagree = nf_o.iter().filter(|o| o.found).count();
    let nf_trunc = nf_o.iter().filter(|o| o.truncated).count();
    let ctrl_found = fm_o.iter().filter(|o| o.found).count();
    let ctrl_trunc = fm_o.iter().filter(|o| o.truncated).count();

    println!("\nFormability enumeration check (seed {}, exhaustive DFS over graph paths):", opts.seed);
    println!(
        "  not-formable sample : {} of {}; enumeration found a spelling path in {} (disagreements), inconclusive {}",
        nf_s.len(), nf_pop, disagree, nf_trunc
    );
    println!(
        "  formable control    : {} of {}; enumeration found a spelling path in {}, inconclusive {}",
        fm_s.len(), fm_pop, ctrl_found, ctrl_trunc
    );

    let rows = |set: &[&TpRecord], out: &[Outcome]| -> String {
        set.iter()
            .zip(out)
            .map(|(r, o)| {
                let s = &spectra[r.spectrum];
                format!(
                    "    {{\"index\": {}, \"id\": {}, \"truth\": {}, \"class\": \"{}\", \"enum_found_path\": {}, \"inconclusive\": {}, \"expansions\": {}, \"graph_nodes\": {}, \"graph_edges\": {}}}",
                    r.spectrum,
                    json_str(&s.id),
                    json_str(s.ground_truth.as_deref().unwrap_or("")),
                    r.class,
                    o.found,
                    o.truncated,
                    o.expansions,
                    o.nodes,
                    o.edges
                )
            })
            .collect::<Vec<_>>()
            .join(",\n")
    };
    let max_exp = |out: &[Outcome]| out.iter().map(|o| o.expansions).max().unwrap_or(0);
    let body = format!(
        "{{\n  \"description\": \"Permissive-direction check of the force-the-true-path formability test: exhaustive DFS enumeration of every source-to-sink path in the same scored graph (all single/pair/triple edges it has), accepting a path iff it spells the truth under the benchmark exact-match metric (is_exact: residue mass within {aa} Da and cumulative prefix mass within {pre} Da at every position). A found path on a not-formable spectrum is a disagreement.\",\n  \"seed\": {seed},\n  \"keep_all_bridges\": {ka},\n  \"max_expansions_per_spectrum\": {cap},\n  \"not_formable\": {{\"population\": {nfp}, \"checked\": {nfc}, \"disagreements\": {dis}, \"inconclusive\": {nft}, \"max_expansions\": {nfm}}},\n  \"formable_control\": {{\"population\": {fmp}, \"checked\": {fmc}, \"enum_found_path\": {cf}, \"inconclusive\": {ct}, \"max_expansions\": {fmm}}},\n  \"not_formable_spectra\": [\n{nfr}\n  ],\n  \"formable_control_spectra\": [\n{fmr}\n  ]\n}}\n",
        aa = AA_TOL,
        pre = PREFIX_TOL,
        seed = opts.seed,
        ka = opts.keep_all_bridges,
        cap = MAX_EXPANSIONS,
        nfp = nf_pop,
        nfc = nf_s.len(),
        dis = disagree,
        nft = nf_trunc,
        nfm = max_exp(&nf_o),
        fmp = fm_pop,
        fmc = fm_s.len(),
        cf = ctrl_found,
        ct = ctrl_trunc,
        fmm = max_exp(&fm_o),
        nfr = rows(&nf_s, &nf_o),
        fmr = rows(&fm_s, &fm_o),
    );
    if let Err(e) = std::fs::write(&opts.out, body) {
        eprintln!("could not write {}: {e}", opts.out.display());
    } else {
        eprintln!("wrote {}", opts.out.display());
    }
}
