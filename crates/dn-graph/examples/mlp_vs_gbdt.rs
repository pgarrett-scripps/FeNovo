//! Microbenchmark: node-scorer inference cost, GBDT vs MLP, in the real build.
//!
//! The node scorer runs once per graph node (~321×/spectrum) and is the dominant
//! runtime cost. This isolates *just* that inner loop and times the candidate
//! replacements on identical synthetic node-feature batches. Inference time is
//! independent of weight values (only the architecture/tree-shape matters), so a
//! random-weight MLP of the deployment shape is a faithful speed proxy.
//!
//! Run: cargo run --release -p dn-graph --example mlp_vs_gbdt -- \
//!        models/node_model.json /tmp/node_100t.json
//! (build the second argument with
//!  `scripts/truncate_node_model.py models/node_model.json /tmp/node_100t.json 100`)
//!
//! The forward pass below indexes by hand -- `w1[k * H1 + j]` walks a flat
//! row-major weight matrix, and the accumulation order is what lets the inner
//! loop vectorize. Since the whole point of this file is measuring that loop's
//! speed, clippy's iterator rewrite is declined: it would change the codegen
//! under the microbenchmark.
#![allow(clippy::needless_range_loop)]

use std::time::Instant;

use dn_graph::GbdtModel;

const NODES_PER_SPEC: usize = 321; // measured avg on the nine-species eval
const SPECTRA: usize = 4000; // -> ~1.28M node-evals, enough to be stable
const D: usize = 66; // node feature dim
const H1: usize = 128;
const H2: usize = 64;

struct Lcg(u64);
impl Lcg {
    fn f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// A 3-layer MLP (D->H1->H2->1) with ReLU. Weights are stored input-major
/// (`w1[k*H1 + j]` = input k -> output j) so the batched path can accumulate by
/// outer products with a contiguous, FMA-vectorizable inner loop over outputs.
/// Values are random — irrelevant to timing.
struct Mlp {
    w1: Vec<f32>, b1: Vec<f32>, // [D*H1] input-major, [H1]
    w2: Vec<f32>, b2: Vec<f32>, // [H1*H2] input-major, [H2]
    w3: Vec<f32>, b3: f32,      // [H2]
}
impl Mlp {
    fn new(rng: &mut Lcg) -> Self {
        let mk = |rng: &mut Lcg, n: usize| (0..n).map(|_| rng.f32() - 0.5).collect::<Vec<_>>();
        Mlp {
            w1: mk(rng, D * H1), b1: mk(rng, H1),
            w2: mk(rng, H1 * H2), b2: mk(rng, H2),
            w3: mk(rng, H2), b3: rng.f32(),
        }
    }

    /// Single feature vector -> scalar (the naive per-node call), outer-product
    /// accumulation so the inner loop over outputs vectorizes.
    #[inline]
    fn eval(&self, x: &[f32]) -> f32 {
        let mut h1 = self.b1.clone();
        for k in 0..D {
            let xk = x[k];
            let row = &self.w1[k * H1..k * H1 + H1];
            for j in 0..H1 {
                h1[j] += xk * row[j];
            }
        }
        for v in h1.iter_mut() { *v = v.max(0.0); }
        let mut h2 = self.b2.clone();
        for k in 0..H1 {
            let hk = h1[k];
            let row = &self.w2[k * H2..k * H2 + H2];
            for j in 0..H2 {
                h2[j] += hk * row[j];
            }
        }
        let mut out = self.b3;
        for k in 0..H2 {
            out += h2[k].max(0.0) * self.w3[k];
        }
        out
    }

    /// Proper batched GEMM: H1[n*H1] = relu(X[n*D] @ W1 + b1), etc. Outer-product
    /// accumulation keeps each weight row hot in cache across all n rows and the
    /// inner output loop is FMA-vectorizable — this is the layout that gives a
    /// dense net its theoretical edge over branchy tree walks.
    fn eval_batch(&self, x: &[f32], n: usize, out: &mut [f32]) {
        let mut h1 = vec![0f32; n * H1];
        for i in 0..n { h1[i * H1..i * H1 + H1].copy_from_slice(&self.b1); }
        for i in 0..n {
            let xr = &x[i * D..i * D + D];
            let hr = &mut h1[i * H1..i * H1 + H1];
            for k in 0..D {
                let xk = xr[k];
                let wr = &self.w1[k * H1..k * H1 + H1];
                for j in 0..H1 { hr[j] += xk * wr[j]; }
            }
            for v in hr.iter_mut() { *v = v.max(0.0); }
        }
        let mut h2 = vec![0f32; n * H2];
        for i in 0..n { h2[i * H2..i * H2 + H2].copy_from_slice(&self.b2); }
        for i in 0..n {
            let hr1 = &h1[i * H1..i * H1 + H1];
            let hr2 = &mut h2[i * H2..i * H2 + H2];
            for k in 0..H1 {
                let hk = hr1[k];
                let wr = &self.w2[k * H2..k * H2 + H2];
                for j in 0..H2 { hr2[j] += hk * wr[j]; }
            }
            for v in hr2.iter_mut() { *v = v.max(0.0); }
        }
        for i in 0..n {
            let hr2 = &h2[i * H2..i * H2 + H2];
            let mut o = self.b3;
            for k in 0..H2 { o += hr2[k] * self.w3[k]; }
            out[i] = o;
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let gbdt_full = GbdtModel::load(args.next().expect("node_model.json")).unwrap();
    let gbdt_100 = GbdtModel::load(args.next().expect("node_model_100t.json")).unwrap();
    let mut rng = Lcg(0xC0FFEE);
    let mlp = Mlp::new(&mut rng);

    let total = NODES_PER_SPEC * SPECTRA;
    let feats: Vec<f32> = (0..total * D).map(|_| rng.f32()).collect();
    println!(
        "node-evals: {total} ({SPECTRA} spectra x {NODES_PER_SPEC} nodes), dim {D}\n\
         GBDT full: {} trees | GBDT-100: {} trees | MLP: {D}->{H1}->{H2}->1\n",
        gbdt_full.trees.len(), gbdt_100.trees.len()
    );

    let bench = |name: &str, f: &dyn Fn() -> f64| {
        // warmup
        let _ = f();
        let t = Instant::now();
        let sink = f();
        let dt = t.elapsed().as_secs_f64();
        let per_eval_ns = dt * 1e9 / total as f64;
        let per_spec_us = per_eval_ns * NODES_PER_SPEC as f64 / 1e3;
        println!(
            "{name:22}  {per_eval_ns:7.1} ns/eval   {per_spec_us:7.1} us/spectrum   (sink {sink:.1})"
        );
        per_spec_us
    };

    let g_full = bench("GBDT full (400t)", &|| {
        let mut s = 0.0;
        for i in 0..total {
            s += gbdt_full.predict_raw(&feats[i * D..i * D + D]);
        }
        s
    });
    let g_100 = bench("GBDT-100", &|| {
        let mut s = 0.0;
        for i in 0..total {
            s += gbdt_100.predict_raw(&feats[i * D..i * D + D]);
        }
        s
    });
    let m_single = bench("MLP single-eval", &|| {
        let mut s = 0.0f32;
        for i in 0..total {
            s += mlp.eval(&feats[i * D..i * D + D]);
        }
        s as f64
    });
    let m_batch = bench("MLP per-spectrum batch", &|| {
        let mut s = 0.0f32;
        let mut out = vec![0f32; NODES_PER_SPEC];
        for sp in 0..SPECTRA {
            let base = sp * NODES_PER_SPEC * D;
            mlp.eval_batch(&feats[base..base + NODES_PER_SPEC * D], NODES_PER_SPEC, &mut out);
            s += out.iter().sum::<f32>();
        }
        s as f64
    });

    println!("\nspeedup vs GBDT full (400t), per spectrum:");
    println!("  GBDT-100              {:.2}x", g_full / g_100);
    println!("  MLP single-eval       {:.2}x", g_full / m_single);
    println!("  MLP batched           {:.2}x", g_full / m_batch);
    println!("  MLP batched vs GBDT-100 {:.2}x", g_100 / m_batch);
}
