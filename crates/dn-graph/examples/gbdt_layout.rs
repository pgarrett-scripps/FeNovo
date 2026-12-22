//! Micro-benchmark: GBDT inference layout.
//!
//! Profiling put ~34% of single-threaded engine runtime inside GBDT inference
//! (node scorer 3.3s, reranker + intensity 1.9s, refine's re-scoring 1.4s, of
//! 19.5s for 500 spectra). That makes `Tree::eval` the hottest code in the
//! engine, so it is worth knowing whether its memory layout is the limit.
//!
//! The shipped layout is struct-of-arrays: `feature`, `threshold`, `left`,
//! `right` are four separate allocations. Visiting one tree node therefore
//! touches three of them at the same index, which is three cache lines from
//! three different pages for what is logically one 16-byte record. The trees
//! here carry 31 leaves and run 6-21 deep, so a traversal is a data-dependent
//! pointer chase of that length -- exactly the access pattern that punishes a
//! scattered layout.
//!
//! `Packed` is the same tree as one array of 16-byte records. Identical
//! arithmetic, identical results, one cache line per node visited.
//!
//! Run with:
//!   cargo run --release --example gbdt_layout -- models/node_model.json
use dn_graph::model::Tree;
use dn_graph::GbdtModel;
use std::time::Instant;

/// One tree node as a single 16-byte record: the SoA arrays interleaved.
#[derive(Clone, Copy)]
#[repr(C)]
struct Node {
    feature: i32,
    threshold: f32,
    left: i32,
    right: i32,
}

struct PackedTree {
    nodes: Vec<Node>,
    value: Vec<f64>,
}

struct Packed {
    base: f64,
    trees: Vec<PackedTree>,
}

impl Packed {
    fn from(m: &GbdtModel) -> Self {
        let trees = m
            .trees
            .iter()
            .map(|t| PackedTree {
                nodes: (0..t.feature.len())
                    .map(|i| Node {
                        feature: t.feature[i],
                        threshold: t.threshold[i],
                        left: t.left[i],
                        right: t.right[i],
                    })
                    .collect(),
                value: t.value.clone(),
            })
            .collect();
        Packed { base: m.base, trees }
    }

    #[inline]
    fn predict_raw(&self, x: &[f32]) -> f64 {
        let mut acc = self.base;
        for t in &self.trees {
            let mut i = 0usize;
            loop {
                let n = t.nodes[i];
                if n.feature < 0 {
                    acc += t.value[i];
                    break;
                }
                i = if x[n.feature as usize] <= n.threshold {
                    n.left as usize
                } else {
                    n.right as usize
                };
            }
        }
        acc
    }
}

/// Tree-major batched inference: for each tree, traverse it for all `xs` before
/// moving to the next tree.
///
/// The shipped order is input-major (one input, all 400 trees). Both do the same
/// total work; what changes is what is in flight. A single traversal is a chain
/// of dependent loads, each ending in a branch the predictor cannot learn, so the
/// core stalls on nearly every level. Running B of them side by side gives the
/// out-of-order engine B independent chains to interleave, and keeps one tree hot
/// in L1 instead of streaming all 400.
///
/// This matters because the engine already has the batch: `build_graph_scored`
/// scores every node of a spectrum in one loop.
#[inline]
fn predict_batch(m: &GbdtModel, xs: &[Vec<f32>], out: &mut [f64]) {
    for o in out.iter_mut() {
        *o = m.base;
    }
    for t in &m.trees {
        for (k, x) in xs.iter().enumerate() {
            let mut i = 0usize;
            loop {
                let f = t.feature[i];
                if f < 0 {
                    out[k] += t.value[i];
                    break;
                }
                i = if x[f as usize] <= t.threshold[i] {
                    t.left[i] as usize
                } else {
                    t.right[i] as usize
                };
            }
        }
    }
}

/// Deterministic feature vectors. Values are irrelevant to the timing as long as
/// they exercise both sides of the splits, so a fixed LCG keeps the two layouts
/// on identical input without pulling in a dependency.
fn make_inputs(n: usize, n_features: usize) -> Vec<Vec<f32>> {
    let mut s = 0x2545_F491_4F6C_DD1Du64;
    (0..n)
        .map(|_| {
            (0..n_features)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    // Spread over a range wide enough to land on both sides of
                    // the learned thresholds rather than always taking one branch.
                    ((s >> 40) as f32 / 1024.0) - 8.0
                })
                .collect()
        })
        .collect()
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: gbdt_layout <model.json>");
        std::process::exit(2);
    });
    let m = GbdtModel::load(&path).expect("load model");
    let packed = Packed::from(&m);

    let depths: Vec<usize> = m
        .trees
        .iter()
        .map(|t| {
            fn d(t: &Tree, i: usize) -> usize {
                if t.feature[i] < 0 {
                    0
                } else {
                    1 + d(t, t.left[i] as usize).max(d(t, t.right[i] as usize))
                }
            }
            d(t, 0)
        })
        .collect();
    let mean_depth = depths.iter().sum::<usize>() as f64 / depths.len() as f64;
    println!(
        "{}: {} trees, {} features, mean depth {:.1}",
        path,
        m.trees.len(),
        m.n_features,
        mean_depth
    );

    let inputs = make_inputs(4096, m.n_features);
    let reps = 40;

    // Correctness before speed: a layout change that alters a prediction is a
    // bug, not an optimization.
    let mut worst = 0.0f64;
    for x in inputs.iter().take(256) {
        worst = worst.max((m.predict_raw(x) - packed.predict_raw(x)).abs());
    }
    println!("max |soa - packed| over 256 inputs: {worst:.3e}");

    // BEST-of-N, not mean. A contended core inflates a trial but can never make
    // it faster than the machine is capable of, so the minimum is the estimate
    // that survives a busy box; a mean just reports how busy the box was. This
    // was not academic: an earlier mean-based version of this benchmark swung its
    // own baseline from 6.6 to 13.0 us/call across three runs, and reported
    // batching as both a 2.4x win and a 1.7x loss.
    //
    // Best-of-N is a floor, not a fix. On a fully saturated box there is no clean
    // trial to take the minimum OF, and the batch sweep then comes out
    // non-monotonic -- batch 16 slower than 8 and 32 -- which is the tell that the
    // run is measuring the scheduler. Check idle time first (`vmstat 1`); if it is
    // not most of the machine, do not trust anything below.
    let mut sink = 0f64;
    let mut best = |f: &mut dyn FnMut() -> f64| -> f64 {
        let mut lo = f64::MAX;
        for _ in 0..reps {
            let t = Instant::now();
            sink += f();
            lo = lo.min(t.elapsed().as_secs_f64() / inputs.len() as f64 * 1e9);
        }
        lo
    };

    let ns_soa = best(&mut || inputs.iter().map(|x| m.predict_raw(x)).sum());
    let ns_packed = best(&mut || inputs.iter().map(|x| packed.predict_raw(x)).sum());
    println!(
        "SoA (shipped): {ns_soa:>7.1} ns/call    Packed: {ns_packed:>7.1} ns/call    \
         speedup {:.2}x",
        ns_soa / ns_packed
    );
    let t_soa = ns_soa;

    // Batched, at the batch sizes a spectrum's node count actually produces.
    println!("\nbatch  ns/call  speedup vs SoA");
    for &b in &[1usize, 4, 8, 16, 32, 64, 128] {
        let mut out = vec![0f64; b];
        let mut worst_b = 0.0f64;
        predict_batch(&m, &inputs[..b], &mut out);
        for (k, x) in inputs[..b].iter().enumerate() {
            worst_b = worst_b.max((m.predict_raw(x) - out[k]).abs());
        }
        assert!(worst_b < 1e-9, "batched result differs by {worst_b:e}");

        // Scratch hoisted out of the timed region: allocating per chunk measures
        // the allocator, not the traversal, and at small b that dominated.
        let mut o = vec![0f64; b];
        let mut ns = f64::MAX;
        for _ in 0..reps {
            let t = Instant::now();
            let mut n = 0usize;
            for chunk in inputs.chunks(b) {
                predict_batch(&m, chunk, &mut o[..chunk.len()]);
                n += chunk.len();
            }
            ns = ns.min(t.elapsed().as_secs_f64() / n as f64 * 1e9);
            sink += o[0];
        }
        println!("{b:>5}  {ns:>7.1}  {:.2}x", t_soa / ns);
    }

    // Keep the accumulator observable so neither loop can be optimized away.
    if sink == 12345.6789 {
        println!("unreachable {sink}");
    }
}
