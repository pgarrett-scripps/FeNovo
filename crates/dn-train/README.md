# dn-train

Pure-Rust offline training for FeNovo's three GBDT models, via
[`sequoia-boost`](https://github.com/pgarrett-scripps/sequoia-boost) (an XGBoost
reimplementation in Rust). It supersedes the original Python trainers, which have
been removed, so reproducing a model needs **no Python, LightGBM, or
scikit-learn** — only a Rust toolchain.

The `fenovo` engine does **not** depend on this crate. `dn-train` only *produces*
the flat-tree JSON models the engine already loads; inference is unchanged.

## Pinned training dependency

Cargo fetches `sequoia-boost` from its public repository at commit
`5c2772eef6e34c838bfd114fa34b5ba3455544ec`, the revision used by the local
training checkout. No sibling checkout is required. `Cargo.lock` records this
revision and the transitive dependencies; `rust-toolchain.toml` pins Rust 1.91.0.

A plain `cargo build` / `cargo test` covers the engine. Build the trainer explicitly:

```sh
cargo build --locked --release -p dn-train
```

`cargo test --locked --workspace` includes the trainer, as does CI. The first
build requires network access to fetch the pinned sources.

## Usage

Feed it the CSV feature dumps from `fenovo train-dump`:

```sh
# node scorer (binary:logistic) — from `train-dump` (default node dump)
dn-train node      -i nodes.csv      -o models/node_model.json

# fragment-intensity model (reg:squarederror) — from `train-dump --intensity`
dn-train intensity -i intensity.csv  -o models/intensity_model.json

# peptide reranker (rank:ndcg / LambdaMART) — from `train-dump --candidates`
dn-train rerank    -i candidates.csv -o models/rerank_model.json
```

Hyperparameters (`--rounds`, `--eta`, `--max-leaves`, `--lambda`,
`--min-child-weight`, `--subsample`, `--colsample`, `--early-stopping`,
`--seed`) map to their XGBoost equivalents; `--help` lists them.

## How the export stays exact

FeNovo's engine routes a decision node left on `x <= threshold`; XGBoost/sequoia
route left on `x < split_cond`. The exporter lowers every threshold to the next
representable `f32` below `split_cond`, which makes the two comparisons identical
for all `f32` inputs (there is no `f32` between them). After writing the JSON, the
trainer re-loads it with the engine's own `GbdtModel` and checks that its raw
margins match sequoia's on a battery of probe rows, failing if they diverge
beyond `f32` rounding. So a model trained here scores bit-for-bit as the engine
will run it.
