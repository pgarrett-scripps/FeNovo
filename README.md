# FeNovo

An open-source *de novo* peptide sequencer for tandem mass spectra, written in
Rust. FeNovo combines a spectrum graph, k-best dynamic programming and
gradient-boosted decision trees. It runs and trains on a CPU.

**Status:** version 0.1.0, under active development. The command line, the
configuration and the models may change.

## How it works

1. Deisotope, charge-deconvolve and denoise the spectrum.
2. Build a graph whose nodes are candidate cleavage sites and whose edges are
   residue masses, with bridges over missing cleavages.
3. Score each node with a trained model and find the best 100 paths.
4. Rerank the top candidates with a LambdaMART model that also uses predicted
   fragment intensities.
5. Refine mass-equivalent segments (for example GA/Q) against the observed
   fragments, then report a confidence for the peptide and for each residue.

## Build

```sh
cargo build --locked --release
```

Rust 1.91.0 is pinned in `rust-toolchain.toml`. Builds target the host CPU
(`.cargo/config.toml`), so a binary may not run on an older machine.

mzML and native Bruker `.d` input are optional features:

```sh
cargo build --locked --release --features mzml,bruker
```

## Use

```sh
target/release/fenovo run -i spectra.mgf -o results.tsv \
  -c configs/nine_species_ml.json \
  --model models/node_model.json \
  --rerank-model models/rerank_model.json \
  --intensity-model models/intensity_model.json
```

Use `configs/nonenz_ml.json` for non-tryptic samples. `fenovo demo --peptide
PEPTIDER` runs a synthetic example without any input file.

Output is a tab-separated table: `spectrum_id`, `precursor_mz`, `precursor_z`,
`rank`, `kind` (`peptide` or `tag`), `peptide`, `score`, `confidence`,
`residue_confidence`, `n_gap` and `c_gap`. `residue_confidence` is
comma-separated and aligned to `peptide`.

## Configuration

The JSON configuration follows a subset of Sage's format. Fixed and variable
modifications, `fragment_tol`, `ion_kinds`, `max_fragment_charge`,
`report_psms`, `deisotope` and `max_peaks` are honored; database-search fields
are ignored. FeNovo's own settings are under `denovo`. See
[configs/example.json](configs/example.json).

## Accuracy

The models were trained on the eight non-yeast species of the nine-species
benchmark. On every fifth spectrum of the yeast test split (5,429 spectra),
FeNovo reaches 27.8% peptide accuracy and 64.9% amino-acid precision. Search
settings were chosen on this subset, so it is not an independent test.
To reproduce, download the test split from
[NovoBench](https://huggingface.co/datasets/jingbo02/NovoBench)
(`data/nine_species/test.parquet`), then:

```sh
pip install pyarrow
python3 scripts/parquet_to_mgf.py test.parquet test.mgf
python3 scripts/split_mgf.py test.mgf rest.mgf eval.mgf 5
target/release/fenovo bench -i eval.mgf -c configs/nine_species_ml.json \
  --model models/node_model.json \
  --rerank-model models/rerank_model.json \
  --intensity-model models/intensity_model.json
```

Scoring compares residue masses, so it does not distinguish I from L.

## Limitations

- The models were trained and tested on Orbitrap HCD spectra only. ETD and EThcD
  presets exist, but no model has been trained for them.
- Variable terminal modifications are parsed but not applied.
- Confidence ranks predictions. It is not a calibrated probability, and the
  `bench --fdr` target-decoy estimate is experimental.

## Train

```sh
cargo build --locked --release --workspace
scripts/train_all.sh TRAIN.mgf MODEL_DIR
```

Training uses [`sequoia-boost`](https://github.com/pgarrett-scripps/sequoia-boost)
and needs no Python. The shipped node model keeps the first 200 of 400 trained
trees (`scripts/truncate_node_model.py`). See
[crates/dn-train](crates/dn-train/README.md).

## Crates

| Crate | Purpose |
|---|---|
| `dn-core` | masses, residues, modifications, ion model |
| `dn-io` | MGF, mzML and Bruker input; TSV output |
| `dn-prep` | spectrum preprocessing |
| `dn-graph` | spectrum graph and tree-model inference |
| `dn-score` | path scoring and confidence |
| `dn-search` | k-best path search |
| `dn-engine` | the full pipeline |
| `dn-config` | JSON configuration |
| `dn-cli` | the `fenovo` command |
| `dn-train` | model training |

## License

MIT. See [LICENSE](LICENSE).
