//! CSV loading, the train/valid split, and the exact flat-tree exporter.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use anyhow::{bail, Context, Result};
use sequoia_boost::prelude::*;
use sequoia_boost::RegTree;
use serde::Serialize;

/// Feature rows from a `fenovo train-dump` CSV, in row-major order.
pub struct DumpData {
    pub feature_names: Vec<String>,
    pub features: Vec<f32>, // n_rows * n_cols, row-major
    pub labels: Vec<f32>,
    pub n_rows: usize,
    pub n_cols: usize,
    /// Ranking group sizes (summing to `n_rows`), or `None` for non-ranking data.
    pub groups: Option<Vec<usize>>,
}

impl DumpData {
    /// Load a CSV whose first columns are `label` (and, when `need_qid`, `qid`),
    /// followed by the numeric feature columns.
    pub fn load_csv(path: &Path, need_qid: bool) -> Result<Self> {
        let f = File::open(path)?;
        let mut lines = BufReader::new(f).lines();
        let header = lines.next().context("empty CSV")??;
        let cols: Vec<&str> = header.split(',').collect();
        let label_ix = cols.iter().position(|c| *c == "label").context("no `label` column")?;
        let qid_ix = cols.iter().position(|c| *c == "qid");
        if need_qid && qid_ix.is_none() {
            bail!("ranking needs a `qid` column; this dump has none (use --candidates)");
        }
        let feat_ix: Vec<usize> = (0..cols.len())
            .filter(|&i| i != label_ix && Some(i) != qid_ix)
            .collect();
        let feature_names: Vec<String> = feat_ix.iter().map(|&i| cols[i].to_string()).collect();
        let n_cols = feature_names.len();

        let (mut features, mut labels) = (Vec::new(), Vec::new());
        let mut groups: Option<Vec<usize>> = qid_ix.map(|_| Vec::new());
        let (mut cur_qid, mut cur_count): (Option<f64>, usize) = (None, 0);

        for (row, line) in lines.enumerate() {
            let line = line?;
            if line.is_empty() {
                continue;
            }
            let fields: Vec<&str> = line.split(',').collect();
            if fields.len() != cols.len() {
                bail!("row {} has {} fields, header has {}", row + 2, fields.len(), cols.len());
            }
            let parse = |i: usize| -> Result<f32> {
                fields[i].parse::<f32>().with_context(|| format!("row {} col {}: {:?}", row + 2, i, fields[i]))
            };
            labels.push(parse(label_ix)?);
            for &i in &feat_ix {
                features.push(parse(i)?);
            }
            if let (Some(qi), Some(gs)) = (qid_ix, groups.as_mut()) {
                let q = fields[qi].parse::<f64>().unwrap_or(f64::NAN);
                match cur_qid {
                    Some(prev) if prev == q => cur_count += 1,
                    Some(_) => {
                        gs.push(cur_count);
                        cur_count = 1;
                    }
                    None => cur_count = 1,
                }
                cur_qid = Some(q);
            }
        }
        if let Some(gs) = groups.as_mut() {
            if cur_count > 0 {
                gs.push(cur_count);
            }
        }
        let n_rows = labels.len();
        Ok(Self { feature_names, features, labels, n_rows, n_cols, groups })
    }

    /// Split off the last `frac` of the data for early-stopping validation. For
    /// ranking, the split falls on a whole-group boundary so a group is never
    /// straddled (which would leak the answer across the split).
    pub fn split_holdout(&self, frac: f64) -> (DumpView<'_>, DumpView<'_>) {
        let cut_row = match &self.groups {
            None => ((self.n_rows as f64) * (1.0 - frac)) as usize,
            Some(groups) => {
                let target = ((self.n_rows as f64) * (1.0 - frac)) as usize;
                let (mut acc, mut cut) = (0usize, self.n_rows);
                for &g in groups {
                    if acc >= target {
                        cut = acc;
                        break;
                    }
                    acc += g;
                }
                cut
            }
        };
        let train_groups = self.groups.as_ref().map(|gs| take_groups(gs, cut_row, true));
        let valid_groups = self.groups.as_ref().map(|gs| take_groups(gs, cut_row, false));
        (
            DumpView::new(self, 0, cut_row, train_groups),
            DumpView::new(self, cut_row, self.n_rows, valid_groups),
        )
    }
}

/// Split a group-size list at row `cut`; `before=true` keeps groups fully before
/// `cut`, else groups fully at/after it. `cut` is guaranteed on a group boundary.
fn take_groups(groups: &[usize], cut: usize, before: bool) -> Vec<usize> {
    let (mut acc, mut out) = (0usize, Vec::new());
    for &g in groups {
        let keep = if before { acc < cut } else { acc >= cut };
        if keep {
            out.push(g);
        }
        acc += g;
    }
    out
}

/// A contiguous row range over a `DumpData` (no copy of the feature matrix).
pub struct DumpView<'a> {
    parent: &'a DumpData,
    start: usize,
    end: usize,
    pub labels: &'a [f32],
    pub n_rows: usize,
    pub groups: Option<Vec<usize>>,
}

impl<'a> DumpView<'a> {
    fn new(parent: &'a DumpData, start: usize, end: usize, groups: Option<Vec<usize>>) -> Self {
        Self { parent, start, end, labels: &parent.labels[start..end], n_rows: end - start, groups }
    }

    /// Build a sequoia `DMatrix` for this view, attaching labels and (for
    /// ranking) group sizes.
    pub fn to_dmatrix(&self) -> Result<DMatrix> {
        let nc = self.parent.n_cols;
        let flat = &self.parent.features[self.start * nc..self.end * nc];
        let d = DMatrix::from_dense(flat, self.n_rows, nc)
            .and_then(|d| d.with_labels(self.labels))
            .map_err(|e| anyhow::anyhow!("DMatrix: {e}"))?;
        match &self.groups {
            Some(g) => d.with_group_sizes(g).map_err(|e| anyhow::anyhow!("group sizes: {e}")),
            None => Ok(d),
        }
    }
}

// --- exact flat-tree export -------------------------------------------------

#[derive(Serialize)]
struct FlatTree {
    feature: Vec<i32>,
    threshold: Vec<f32>,
    left: Vec<i32>,
    right: Vec<i32>,
    value: Vec<f64>,
}

#[derive(Serialize)]
struct FlatModel {
    base: f64,
    learning_rate: f64,
    n_features: usize,
    feature_names: Vec<String>,
    trees: Vec<FlatTree>,
}

/// The largest f32 strictly less than `x`. FeNovo routes left on
/// `feat <= threshold`; XGBoost routes left on `feat < split_cond`. Since there
/// is no f32 between `next_below(x)` and `x`, `feat <= next_below(x)` holds for
/// exactly the same f32 `feat` as `feat < x` — making the two rules identical.
fn next_below(x: f32) -> f32 {
    if x.is_nan() || x == f32::NEG_INFINITY {
        return x;
    }
    let bits = x.to_bits();
    let next = if x > 0.0 {
        bits - 1
    } else if x == 0.0 {
        // Step from +0.0 to the largest negative subnormal.
        0x8000_0001
    } else {
        bits + 1
    };
    f32::from_bits(next)
}

/// Convert one sequoia `RegTree` to FeNovo's parallel-array form. Node indices
/// carry over unchanged (both are flat, 0-based arrays), so child links map
/// directly.
fn convert_tree(tree: &RegTree) -> Result<FlatTree> {
    let n = tree.num_nodes();
    let mut ft = FlatTree {
        feature: vec![0; n],
        threshold: vec![0.0; n],
        left: vec![0; n],
        right: vec![0; n],
        value: vec![0.0; n],
    };
    for i in 0..n {
        let node = tree.node(i);
        if node.left < 0 {
            // Leaf: FeNovo marks leaves with feature = -1.
            ft.feature[i] = -1;
            ft.value[i] = node.leaf_value as f64;
        } else {
            if node.is_categorical {
                bail!("categorical splits are not supported by the flat-tree format");
            }
            ft.feature[i] = node.split_feature as i32;
            ft.threshold[i] = next_below(node.split_cond);
            ft.left[i] = node.left;
            ft.right[i] = node.right;
        }
    }
    Ok(ft)
}

/// Export `model` to FeNovo's flat-tree JSON at `path`, then load it back and
/// verify that FeNovo's inference reproduces sequoia's raw margins on a sample of
/// training-shaped rows. Fails if the two disagree beyond f32 rounding.
pub fn export_and_verify(model: &BoostedModel, feature_names: &[String], path: &Path) -> Result<()> {
    if model.n_outputs() != 1 {
        bail!("only single-output models export to flat-tree (got {})", model.n_outputs());
    }
    // Respect early stopping: export only the trees the model actually uses.
    let n_use = match model.best_iteration() {
        Some(bi) => (bi + 1) * model.n_outputs(),
        None => model.num_trees(),
    };
    let trees: Vec<FlatTree> = model.trees()[..n_use].iter().map(convert_tree).collect::<Result<_>>()?;

    let flat = FlatModel {
        base: model.base_score() as f64,
        learning_rate: 1.0, // sequoia bakes eta into leaf values; sum trees directly.
        n_features: model.n_features(),
        feature_names: feature_names.to_vec(),
        trees,
    };
    let json = serde_json::to_string(&flat)?;
    let mut w = BufWriter::new(File::create(path).with_context(|| format!("creating {}", path.display()))?);
    w.write_all(json.as_bytes())?;
    w.flush()?;

    fidelity_check(model, path, n_use)?;
    Ok(())
}

/// Load the exported JSON with the engine's own `GbdtModel` and confirm its raw
/// margin equals sequoia's on deterministic probe rows spanning each feature.
fn fidelity_check(model: &BoostedModel, path: &Path, n_use: usize) -> Result<()> {
    let fenovo = dn_graph::GbdtModel::load(path).context("re-loading exported model")?;
    let nf = model.n_features();

    // Probe rows: all-zero, all-one, and one row per feature set to a spread of
    // values. Deterministic (no RNG), and enough to exercise many split paths.
    let mut probes: Vec<Vec<f32>> = vec![vec![0.0; nf], vec![1.0; nf], vec![-1.0; nf]];
    for f in 0..nf {
        for &v in &[0.5f32, 2.0, -2.0, 10.0, 100.0] {
            let mut row = vec![0.0f32; nf];
            row[f] = v;
            probes.push(row);
        }
    }

    let flat: Vec<f32> = probes.iter().flatten().copied().collect();
    let d = DMatrix::from_dense(&flat, probes.len(), nf).map_err(|e| anyhow::anyhow!("probe DMatrix: {e}"))?;
    let seq_margin = model.predict_margin_limited(&d, n_use);

    let mut max_abs = 0.0f64;
    for (row, probe) in probes.iter().enumerate() {
        let fe = fenovo.predict_raw(probe);
        let sq = seq_margin[row] as f64;
        max_abs = max_abs.max((fe - sq).abs());
    }
    // f32 leaf values summed in different orders differ only in the last bits.
    let tol = 1e-4 * (1.0 + model.num_trees() as f64).sqrt();
    if max_abs > tol {
        bail!(
            "fidelity check FAILED: max |FeNovo - sequoia| margin = {max_abs:.3e} over {} probes (tol {tol:.3e}) \
             — the flat-tree export does not reproduce sequoia's routing",
            probes.len()
        );
    }
    eprintln!("fidelity check ok: max margin difference {max_abs:.2e} over {} probes", probes.len());
    Ok(())
}
