//! `dn-train` — pure-Rust offline training for FeNovo's three GBDT models,
//! via `sequoia-boost` (an XGBoost reimplementation). Replaces the Python
//! trainers so reproducing a model needs no Python / LightGBM / scikit-learn.
//!
//! Reads the CSV feature dumps produced by `fenovo train-dump`, trains a
//! sequoia model, and exports it to the flat-tree JSON that `dn-graph`'s
//! `GbdtModel` already loads — so the engine and its golden-tested inference
//! path are completely unchanged. The export is *exact*: FeNovo routes on
//! `x <= threshold` while XGBoost routes on `x < split_cond`, so each threshold
//! is lowered to the next f32 below the split, which makes the two comparisons
//! identical for all f32 inputs. A load-back fidelity check verifies this on a
//! sample of rows before the model is written.

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use sequoia_boost::prelude::*;

mod export;
use export::{export_and_verify, DumpData, DumpView};

#[derive(Parser)]
#[command(name = "dn-train", about = "Pure-Rust GBDT training for FeNovo (via sequoia-boost)")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Train the fragmentation-site node scorer (binary:logistic).
    Node(TrainArgs),
    /// Train the fragment-intensity model (reg:squarederror).
    Intensity(TrainArgs),
    /// Train the peptide reranker (rank:ndcg / LambdaMART; needs a `qid` column).
    Rerank(TrainArgs),
}

#[derive(ValueEnum, Clone, Copy)]
enum Task {
    Binary,
    Regression,
    Rank,
}

#[derive(Parser)]
struct TrainArgs {
    /// Feature-dump CSV from `fenovo train-dump` (first column `label`, plus a
    /// `qid` column for the reranker).
    #[arg(short, long)]
    input: PathBuf,
    /// Output model path (flat-tree JSON, loadable by the engine).
    #[arg(short, long)]
    output: PathBuf,
    /// Boosting rounds (trees).
    #[arg(long, default_value_t = 400)]
    rounds: usize,
    /// Learning rate (eta).
    #[arg(long, default_value_t = 0.05)]
    eta: f64,
    /// Max leaves per tree (leaf-wise growth, matching LightGBM `num_leaves`).
    #[arg(long, default_value_t = 31)]
    max_leaves: usize,
    /// L2 regularization (XGBoost `lambda`).
    #[arg(long, default_value_t = 1.0)]
    lambda: f64,
    /// Minimum child weight (sum of hessians); the XGBoost analogue of
    /// `min_samples_leaf` / `min_child_samples` (not a 1:1 sample count).
    #[arg(long, default_value_t = 5.0)]
    min_child_weight: f64,
    /// Row subsample fraction.
    #[arg(long, default_value_t = 0.8)]
    subsample: f64,
    /// Feature subsample fraction.
    #[arg(long, default_value_t = 0.8)]
    colsample: f64,
    /// Early-stopping patience in rounds (0 = off). Uses a 10% held-out split.
    #[arg(long, default_value_t = 40)]
    early_stopping: usize,
    /// Training threads (0 = all cores). 1 is fully deterministic.
    #[arg(long, default_value_t = 0)]
    threads: usize,
    /// Random seed.
    #[arg(long, default_value_t = 0)]
    seed: u64,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let (task, args) = match &cli.command {
        Command::Node(a) => (Task::Binary, a),
        Command::Intensity(a) => (Task::Regression, a),
        Command::Rerank(a) => (Task::Rank, a),
    };
    train(task, args)
}

fn train(task: Task, args: &TrainArgs) -> Result<()> {
    let need_qid = matches!(task, Task::Rank);
    let data = DumpData::load_csv(&args.input, need_qid)
        .with_context(|| format!("reading {}", args.input.display()))?;
    eprintln!(
        "loaded {} rows x {} features{}",
        data.n_rows,
        data.feature_names.len(),
        data.groups.as_ref().map(|g| format!(", {} groups", g.len())).unwrap_or_default()
    );

    // Hold out the last 10% (by row, or by whole group for ranking) for early
    // stopping — a per-row split would leak within a ranking group.
    let (train, valid) = data.split_holdout(0.10);

    let objective = match task {
        Task::Binary => "binary:logistic",
        Task::Regression => "reg:squarederror",
        Task::Rank => "rank:ndcg",
    };
    let params = TrainingParams::builder()
        .objective(objective)
        .tree_method(TreeMethod::Hist)
        // Leaf-wise growth to match LightGBM's num_leaves semantics.
        .grow_policy(GrowPolicy::LossGuide)
        .max_leaves(args.max_leaves)
        .max_depth(0)
        .eta(args.eta)
        .lambda(args.lambda)
        .min_child_weight(args.min_child_weight)
        .subsample(args.subsample)
        .colsample_bytree(args.colsample)
        .max_bin(255)
        .nthread(args.threads)
        .seed(args.seed)
        .build()
        .map_err(|e| anyhow::anyhow!("params: {e}"))?;

    let dtrain = train.to_dmatrix().context("building training DMatrix")?;
    // `dvalid` must outlive the `evals` borrow, so bind it in the outer scope.
    let dvalid = valid.to_dmatrix().context("building validation DMatrix")?;
    let model = if args.early_stopping > 0 && valid.n_rows > 0 {
        eprintln!(
            "training {objective}: {} rounds, eta {}, {} leaves, early-stop {} (valid {} rows)",
            args.rounds, args.eta, args.max_leaves, args.early_stopping, valid.n_rows
        );
        train_with_eval(&params, &dtrain, args.rounds, &[(&dvalid, "valid")], Some(args.early_stopping))
            .map_err(|e| anyhow::anyhow!("training: {e}"))?
            .model
    } else {
        eprintln!("training {objective}: {} rounds, eta {} (no early stopping)", args.rounds, args.eta);
        sequoia_boost::train(&params, &dtrain, args.rounds).map_err(|e| anyhow::anyhow!("training: {e}"))?
    };
    if let Some(bi) = model.best_iteration() {
        eprintln!("early stopping selected best_iteration = {bi}");
    }

    report_metric(task, &model, &valid, &dvalid)?;

    export_and_verify(&model, &data.feature_names, &args.output)
        .context("exporting to flat-tree JSON")?;
    eprintln!("wrote {} ({} trees)", args.output.display(), model.num_trees());
    Ok(())
}

/// A quick task-appropriate quality readout on the held-out split, so a training
/// run reports something comparable to the Python scripts' printouts.
fn report_metric(task: Task, model: &BoostedModel, valid: &DumpView, dvalid: &DMatrix) -> Result<()> {
    if valid.n_rows == 0 {
        return Ok(());
    }
    let pred = model.predict(dvalid).map_err(|e| anyhow::anyhow!("predict: {e}"))?;
    match task {
        Task::Rank => {
            // Rank-1 hit-rate: fraction of groups whose top-scored candidate is a
            // positive (the exact peptide) — the reranker's selection metric.
            let groups = valid.groups.as_ref().expect("ranking split carries groups");
            let (mut hit, mut total, mut start) = (0usize, 0usize, 0usize);
            for &g in groups {
                let seg = start..start + g;
                if valid.labels[seg.clone()].iter().any(|&l| l > 0.5) {
                    total += 1;
                    let best = seg.clone().max_by(|&a, &b| pred[a].total_cmp(&pred[b])).unwrap();
                    if valid.labels[best] > 0.5 {
                        hit += 1;
                    }
                }
                start += g;
            }
            eprintln!(
                "valid: {total} groups with a positive; rank-1 hit-rate {:.2}%",
                100.0 * hit as f64 / total.max(1) as f64
            );
        }
        Task::Binary => {
            // AUC (Mann-Whitney) over the held-out rows.
            eprintln!("valid: AUC {:.4}", auc(&pred, valid.labels));
        }
        Task::Regression => {
            let n = pred.len() as f64;
            let mse: f64 = pred.iter().zip(valid.labels.iter()).map(|(p, y)| ((p - y) as f64).powi(2)).sum::<f64>() / n;
            eprintln!("valid: RMSE {:.5}", mse.sqrt());
        }
    }
    Ok(())
}

/// Mann-Whitney AUC of positives vs negatives.
fn auc(pred: &[f32], label: &[f32]) -> f64 {
    let mut idx: Vec<usize> = (0..pred.len()).collect();
    idx.sort_by(|&a, &b| pred[a].total_cmp(&pred[b]));
    let (mut rank_sum, mut n_pos, mut i) = (0.0f64, 0usize, 0usize);
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && pred[idx[j + 1]] == pred[idx[i]] {
            j += 1;
        }
        let avg_rank = (i + j) as f64 / 2.0 + 1.0; // 1-based average rank for ties
        for &k in &idx[i..=j] {
            if label[k] > 0.5 {
                rank_sum += avg_rank;
                n_pos += 1;
            }
        }
        i = j + 1;
    }
    let n_neg = pred.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return f64::NAN;
    }
    (rank_sum - n_pos as f64 * (n_pos as f64 + 1.0) / 2.0) / (n_pos as f64 * n_neg as f64)
}

use sequoia_boost::train_with_eval;
