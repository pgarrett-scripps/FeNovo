//! Train and evaluate the CRF path scorer (see dn_engine::crf).
//!
//! crf train --train A.mgf --val B.mgf -c CFG -o M.txt --loss node|crf [--dim 8] ...
//! crf eval  --in X.mgf -c CFG -m M.txt [--tsv out.tsv] ...
use dn_core::Spectrum;
use dn_engine::crf::*;
use dn_engine::group::{write_lists, Group, GroupDb, NodeList};
use dn_graph::{GbdtModel, N_FEATURES};
use rayon::prelude::*;
use std::io::Write;

struct Out { rank: Option<usize>, spell: bool, nodes: bool, top: Option<(f64, String)>, len: usize }

fn eval_one(pr: &Params, tb: &Tables, g: &Graph, gb: Option<&GbdtModel>, k: usize) -> Out {
    let act = if gb.is_some() { vec![vec![0f32; g.n * (pr.d + 1)]] } else { mlp(pr, g) };
    let pot = potentials(pr, tb, g, act.last().unwrap(), gb);
    let c = decode(tb, g, &pot, k);
    let ms = |s: &[u8]| s.iter().map(|&r| tb.mass[r as usize]).collect::<Vec<f64>>();
    let rank = c.iter().position(|(_, s)| exact(&ms(s), &g.truth));
    let mut a = 0.0; let mut run = 0; let mut ok = true;
    for m in &g.truth[..g.truth.len().saturating_sub(1)] {
        a += m;
        if g.nodes.iter().any(|x| (x - a).abs() <= a * 45e-6) { run = 0 } else { run += 1; if run > 2 { ok = false } }
    }
    let top = c.first().map(|(s, q)| (*s, q.iter().map(|&r| tb.sym[r as usize].as_str()).collect()));
    Out { rank, spell: !truth_edges(g, tb).is_empty(), nodes: ok, top, len: g.truth.len() }
}

fn report(name: &str, o: &[Out]) {
    let n = o.len().max(1) as f64;
    let f = |c: usize| 100.0 * c as f64 / n;
    let top = |k: usize| f(o.iter().filter(|x| x.rank.is_some_and(|r| r < k)).count());
    println!("{name}: n={} nodes={:.1}% spell={:.1}% top1={:.2}% top5={:.2}% top20={:.2}% top100={:.2}% meanlen={:.1}", o.len(),
        f(o.iter().filter(|x| x.nodes).count()), f(o.iter().filter(|x| x.spell).count()), top(1), top(5), top(20), top(100),
        o.iter().map(|x| x.len).sum::<usize>() as f64 / n);
}

/// Node lists with single-spectrum log-odds for the spectra whose running index is in `need`.
/// `post` 0..1 blends in the whole-path log-odds; `dbs` (one per file) adds evidence from relatives first.
#[allow(clippy::too_many_arguments)]
fn nodes(files: &str, need: &str, pr: &Params, tb: &Tables, cfg: &dn_engine::EngineConfig, out: &str, post: f32, dbs: &[GroupDb]) {
    let need: std::collections::HashSet<u32> = std::fs::read_to_string(need).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
    let _ = std::fs::remove_file(out);
    let (mut at, mut buf) = (0u32, vec![]);
    let flush = |buf: &mut Vec<(u32, Spectrum)>, db: Option<&GroupDb>| {
        let l: Vec<(u32, NodeList)> = buf.par_iter().map(|(i, s)| {
            let gr = db.and_then(|d| d.group(&s.id, cfg.model.total_residue_mass(s.precursor_neutral_mass()), s.precursor_charge));
            (*i, node_list(s, cfg, pr, tb, gr.as_ref(), post))
        }).collect();
        write_lists(out, &l).unwrap();
        buf.clear();
    };
    for (fi, f) in files.split(',').enumerate() {
        for s in dn_io::mgf::MgfReader::open(f).unwrap() {
            let s = s.unwrap();
            if need.contains(&at) { buf.push((at, s)); }
            at += 1;
            if buf.len() == 8192 { flush(&mut buf, dbs.get(fi)); }
        }
        flush(&mut buf, dbs.get(fi));
    }
    println!("{at} spectra read, {} listed", need.len());
}

fn load(f: &str, limit: usize) -> Vec<Spectrum> {
    dn_io::mgf::MgfReader::open(f).unwrap().take(limit).map(|s| s.unwrap()).filter(|s| s.ground_truth.as_deref().and_then(truth_masses).is_some_and(|t| t.len() > 1)).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone());
    let num = |k: &str, d: f64| opt(k).map(|v| v.parse().unwrap()).unwrap_or(d);
    let mut cfg = dn_config::load(opt("-c").expect("-c config")).unwrap().engine;
    cfg.borrow_min = num("--borrow-min", cfg.borrow_min);
    cfg.borrow_max = num("--borrow-max", cfg.borrow_max as f64) as usize;
    let tb = tables(&cfg);
    let limit = num("--limit", 1e9) as usize;
    let bridges = num("--bridges", 3.0) as u8;
    let gbm = opt("--gbdt").map(|f| GbdtModel::load(f).unwrap());
    let gb = gbm.as_ref();
    if a[1] == "nodes" {
        let dbs: Vec<GroupDb> = opt("--lists").map(|l| opt("--rel").unwrap().split(',').map(|r| GroupDb::load(&l, r).unwrap()).collect()).unwrap_or_default();
        return nodes(&opt("--in").unwrap(), &opt("--need").unwrap(), &Params::load(&opt("-m").unwrap()), &tb, &cfg, &opt("-o").unwrap(), num("--post", 0.0) as f32, &dbs);
    }
    let db = opt("--lists").map(|l| GroupDb::load(&l, &opt("--rel").unwrap()).unwrap());
    let group = |s: &Spectrum| -> Option<Group> { db.as_ref()?.group(&s.id, cfg.model.total_residue_mass(s.precursor_neutral_mass()), s.precursor_charge) };
    let feat = |s: &Spectrum| featurise(s, &cfg, &cfg.model, &tb, bridges, group(s).as_ref());
    let evaluate = |pr: &Params, sp: &[Spectrum]| -> Vec<Out> { sp.par_iter().map(|s| eval_one(pr, &tb, &feat(s), gb, 100)).collect() };

    if a[1] == "eval" {
        let mut pr = match opt("-m") { Some(f) => Params::load(&f), None => Params::new(0, 1) };
        let o = off(pr.d, pr.x);
        for (k, i) in [("--offset", o.scale + 1), ("--pair", o.pen + 1), ("--triple", o.pen + 2)] { if let Some(v) = opt(k) { pr.p[i] = v.parse().unwrap(); } }
        let sp = load(&opt("--in").unwrap(), limit);
        let t = std::time::Instant::now();
        let r = evaluate(&pr, &sp);
        report(&opt("--name").unwrap_or_default(), &r);
        eprintln!("{:.1} spectra/s", sp.len() as f64 / t.elapsed().as_secs_f64());
        if let Some(f) = opt("--tsv") {
            let mut w = std::io::BufWriter::new(std::fs::File::create(f).unwrap());
            writeln!(w, "spectrum_id\tpeptide\tscore\ttruth_rank\tspell").unwrap();
            for (s, x) in sp.iter().zip(&r) {
                let (sc, p) = x.top.clone().unwrap_or((0.0, String::new()));
                writeln!(w, "{}\t{}\t{:.4}\t{}\t{}", s.id, p, sc, x.rank.map_or(-1, |v| v as i64 + 1), x.spell as u8).unwrap();
            }
        }
        return;
    }
    if a[1] == "check" { // finite-difference gradient check
        let sp = load(&opt("--in").unwrap(), 200);
        let mut pr = Params::new(num("--dim", 8.0) as usize, 3);
        pr.std.iter_mut().for_each(|v| *v = 3.0);
        for q in pr.p.iter_mut() { *q += 0.01; }
        let g = sp.iter().map(feat).find(|g| !truth_edges(g, &tb).is_empty()).unwrap();
        println!("nodes {} edges {}", g.n, g.edges.len());
        if a.iter().any(|x| x == "--group") { pr = pr.with_group(); for q in pr.p.iter_mut() { *q += 0.01; } }
        let o = off(pr.d, pr.x);
        let mut gr = vec![0f32; o.end];
        let l0 = crf_grad(&pr, &tb, &g, None, true, &mut gr).unwrap();
        println!("loss {l0}");
        let mut idx: Vec<usize> = vec![o.err, o.err + 2, o.pen + 1, o.pen + 2, o.gam + 7, o.gam + 11, o.scale, o.scale + 1];
        if pr.d > 0 { idx.extend([o.e + 7 * pr.d, o.g + 11 * pr.d + 1, o.vs, o.vt + 2]); }
        let mut big: Vec<usize> = (0..o.e).collect(); big.sort_by(|&x, &y| gr[y].abs().total_cmp(&gr[x].abs()));
        idx.extend(big.iter().step_by(1500).take(6));
        if pr.x > 0 { idx.extend([o.gl + 2, o.gl + 4, o.w[0] + (N_FEATURES + 2) * H, o.w[0] + (N_FEATURES + 4) * H + 5]); }
        for i in idx {
            let e = 3e-3; let keep = pr.p[i]; let mut dummy = vec![0f32; o.end];
            pr.p[i] = keep + e; let u = crf_grad(&pr, &tb, &g, None, true, &mut dummy).unwrap();
            pr.p[i] = keep - e; let v = crf_grad(&pr, &tb, &g, None, true, &mut dummy).unwrap();
            pr.p[i] = keep; println!("{i:6} analytic {:+.5} numeric {:+.5}", gr[i], (u - v) / (2.0 * e as f64));
        }
        return;
    }

    // ------------------------------------------------------------- training
    let sp = load(&opt("--train").unwrap(), limit);
    let val = load(&opt("--val").unwrap(), num("--val-limit", 1e9) as usize);
    let (d, epochs, bs, lr) = (num("--dim", 0.0) as usize, num("--epochs", 6.0), num("--batch", 64.0) as usize, num("--lr", 2e-3));
    let crf = opt("--loss").as_deref() != Some("node");
    let edge_only = a.iter().any(|x| x == "--edge-only");
    let seed = num("--seed", 1.0) as u64;
    let mut pr = match opt("--init") {
        Some(f) => {
            let q = Params::load(&f);
            if q.d == d { q } else {
                // widen: copy MLP, scalar output and edge scalars into a model with d > q.d
                let mut n = Params::new(d, seed); let (o, p) = (off(d, 0), off(q.d, 0));
                n.p[..o.w[3]].copy_from_slice(&q.p[..p.w[3]]);
                for k in 0..H { n.p[o.w[3] + k * (d + 1)] = q.p[p.w[3] + k * (q.d + 1)]; }
                n.p[o.b[3]] = q.p[p.b[3]];
                let l = o.end - o.gam; n.p[o.gam..].copy_from_slice(&q.p[p.gam..p.gam + l]);
                n.mean = q.mean; n.std = q.std; n
            }
        }
        None => {
            let mut p = Params::new(d, seed);
            let fs: Vec<Vec<f32>> = sp.par_iter().step_by((sp.len() / 1000).max(1)).map(|s| feat(s).feats).collect();
            let n = fs.iter().map(|f| f.len()).sum::<usize>() as f64 / N_FEATURES as f64;
            for k in 0..N_FEATURES {
                let (mut s, mut q) = (0f64, 0f64);
                for f in &fs { for r in f.chunks(N_FEATURES) { s += r[k] as f64; q += (r[k] as f64).powi(2); } }
                p.mean[k] = (s / n) as f32; p.std[k] = ((q / n - (s / n).powi(2)).max(0.0).sqrt() + 1e-3) as f32;
            }
            p
        }
    };
    pr.gbdt = gb.is_some();
    if a.iter().any(|x| x == "--group") && pr.x == 0 { pr = pr.with_group(); }
    let glin = a.iter().any(|x| x == "--group-linear");
    let drop = num("--drop", 0.0);
    let o = off(d, pr.x);
    // the node scale and offset are redundant with the MLP's last layer when that is trained
    let mask: Vec<bool> = (0..o.end).map(|i| if !crf { i < o.e } else if edge_only { i >= o.e } else if glin { i >= o.gl } else { i < o.scale || i >= o.gl }).collect();
    let (mut m1, mut m2) = (vec![0f32; o.end], vec![0f32; o.end]);
    let mut rng = Rng(seed * 7919 + 13);
    let mut order: Vec<usize> = (0..sp.len()).collect();
    let total = (epochs * (sp.len() / bs) as f64) as usize;
    let (mut step, t0) = (0usize, std::time::Instant::now());
    let out = opt("-o").unwrap();
    'o: loop {
        for i in (1..order.len()).rev() { order.swap(i, (rng.u() * (i + 1) as f64) as usize); }
        let (mut ls, mut cnt) = (0.0, 0usize);
        for b in order.chunks_exact(bs) {
            let u: Vec<(f64, f64)> = b.iter().map(|_| (rng.u(), rng.u())).collect();
            let (gr, l, c) = b.par_iter().zip(&u).fold(|| (vec![0f32; o.end], 0.0, 0usize), |mut acc, (&i, &(u, v))| {
                let mut r = group(&sp[i]);
                // some spectra see only part of their relatives
                if let Some(q) = r.as_mut().filter(|_| u < drop) {
                    let mut rr = Rng((v * 1e15) as u64 | 1);
                    let k = 1 + (rr.u() * q.rel.len() as f64) as usize;
                    while q.rel.len() > k { let x = (rr.u() * q.rel.len() as f64) as usize; q.rel.remove(x); }
                    q.n = k;
                }
                let g = featurise(&sp[i], &cfg, &cfg.model, &tb, bridges, r.as_ref());
                let r = if crf { crf_grad(&pr, &tb, &g, gb, !edge_only, &mut acc.0) } else { node_grad(&pr, &g, cfg.scoring.tolerance, &mut acc.0) };
                if let Some(l) = r { acc.1 += l; acc.2 += 1; }
                acc
            }).reduce(|| (vec![0f32; o.end], 0.0, 0), |mut x, y| { for (p, q) in x.0.iter_mut().zip(&y.0) { *p += q; } (x.0, x.1 + y.1, x.2 + y.2) });
            ls += l; cnt += c; step += 1;
            let f = step as f64 / total as f64;
            let lrt = lr * (f / 0.05).min(1.0) * 0.5 * (1.0 + (std::f64::consts::PI * f.min(1.0)).cos());
            let norm = (gr.iter().zip(&mask).filter(|x| *x.1).map(|(g, _)| (*g as f64 / c.max(1) as f64).powi(2)).sum::<f64>()).sqrt();
            let k = (if norm > 5.0 { 5.0 / norm } else { 1.0 } / c.max(1) as f64) as f32;
            let (c1, c2) = (1.0 - 0.9f64.powi(step as i32), 1.0 - 0.999f64.powi(step as i32));
            for i in 0..o.end {
                if !mask[i] { continue; }
                let g = gr[i] * k;
                m1[i] = 0.9 * m1[i] + 0.1 * g; m2[i] = 0.999 * m2[i] + 0.001 * g * g;
                let wd = if i < o.e { 1e-4 * lrt as f32 * pr.p[i] } else { 0.0 };
                pr.p[i] -= (lrt * m1[i] as f64 / c1 / ((m2[i] as f64 / c2).sqrt() + 1e-8)) as f32 + wd;
            }
            if step % 100 == 0 { eprintln!("step {step}/{total} loss {:.4} used {:.2} t {:.0}s", ls / cnt as f64, cnt as f64 / (100 * bs) as f64, t0.elapsed().as_secs_f64()); ls = 0.0; cnt = 0; }
            if step >= total { break 'o; }
        }
        pr.save(&out);
        report(&format!("val step {step}"), &evaluate(&pr, &val[..val.len().min(1500)]));
    }
    pr.save(&out);
    report("val final", &evaluate(&pr, &val));
    println!("gamma {:?}", tb.sym.iter().zip(&pr.p[o.gam..]).map(|(s, g)| format!("{s}:{g:.2}")).collect::<Vec<_>>());
    println!("pen {:?} err {:?} scale {:?} time {:.0}s", &pr.p[o.pen..o.pen + 3], &pr.p[o.err..o.err + 3], &pr.p[o.scale..], t0.elapsed().as_secs_f64());
}
