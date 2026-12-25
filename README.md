# FeNovo

FeNovo reads peptide sequences directly from tandem mass spectra (*de novo*
sequencing), without a protein database. It is written in Rust, runs and trains
on a CPU, and is open source under the MIT license.

- **Uses repeat measurements.** Most runs fragment the same peptide more than
  once. FeNovo finds those spectra without labels and lets them share fragment
  evidence and vote on the answer.
- **Fast without a GPU.** About 1,700 tryptic Orbitrap HCD spectra per second
  with 20 threads on a laptop CPU (Intel i7-12700H), using 2 to 3 GB of memory.
- **Reads raw files.** Thermo `.raw`, Bruker timsTOF `.d`, mzML and MGF, with no
  vendor software.
- **Says how sure it is.** Every peptide and every residue has a confidence.

**Status:** version 0.1.0, under active development. The command line, the
configuration and the models may change.

## How it works

![Four steps: find related spectra, share their fragments, search and rank paths, vote](docs/how-it-works.svg)

*Schematic with a made-up peptide.*

1. **Clean the spectrum.** Deisotope, charge-deconvolve and remove noise.
2. **Find related spectra.** Same precursor mass within 10 ppm and similar
   peaks. No sequence labels are used.
3. **Build a graph.** Nodes are possible cleavage sites and edges are residue
   masses, with bridges over missing cleavages. Related spectra add evidence, and
   nodes the spectrum itself missed. Spectra are not merged.
4. **Find the best paths.** A model trained on whole paths (a conditional random
   field) scores the graph, and the 25 best sequences are kept.
5. **Rerank and refine.** Boosted decision trees compare the candidates with the
   matched and predicted fragments, and mass-equivalent segments (for example
   GA/Q) are tried again.
6. **Vote.** Related spectra offer their best candidates, each spectrum scores
   the offers on its own peaks, and the scores are combined.

A spectrum without related spectra is sequenced on its own.

## Build

```sh
cargo build --locked --release
```

Rust 1.97.1 is pinned in `rust-toolchain.toml`. Builds target the host CPU
(`.cargo/config.toml`), so a binary may not run on an older machine.

Thermo, Bruker and mzML files are read through
[rawbridge](https://github.com/pgarrett-scripps/rawbridge).
`--no-default-features` builds with MGF input only.

## Use

```sh
target/release/fenovo run -i sample.raw -o results.tsv \
  -c configs/nine_species_crf.json \
  --crf-model models/path_model.txt \
  --rerank-model models/path_rerank_model.json \
  --intensity-model models/intensity_model.json \
  --related models/related
```

- **Replicates and fractions:** give them together (`-i run1.raw run2.raw`), so
  that spectra from different files can help each other.
- **Non-tryptic samples:** use `configs/nonenz_crf.json`.
- **timsTOF:** add `--fix-precursor`, which corrects precursor mass drift and
  wrong isotope picks.
- **More distinct peptides:** voting makes more spectra correct but can overrule
  a rare peptide. `--no-voting` shares fragments only.
- **Every spectrum on its own:** leave out `--related`.

`fenovo demo --peptide PEPTIDER` runs a synthetic example without any input
file. The first FeNovo models still work, with `configs/nine_species_ml.json`,
`--model models/node_model.json` and `--rerank-model models/rerank_model.json`.

Output is a tab-separated table: `spectrum_id`, `precursor_mz`, `precursor_z`,
`rank`, `kind` (`peptide` or `tag`), `peptide`, `score`, `confidence`,
`residue_confidence`, `n_gap` and `c_gap`. `residue_confidence` is
comma-separated and aligned to `peptide`.

## Configuration

The JSON configuration follows a subset of Sage's format. Fixed and variable
modifications, `fragment_tol`, `ion_kinds`, `max_fragment_charge`,
`report_psms` (or `candidates`), `deisotope` and `max_peaks` are honored; database-search fields
are ignored. FeNovo's own settings are under `denovo`. See
[configs/example.json](configs/example.json).

## Accuracy

Yeast test split of the nine-species benchmark, 27,142 Orbitrap HCD spectra. The
models were trained on the other eight species.

| Mode | Peptide accuracy | Amino-acid precision | Distinct correct peptides |
|---|---|---|---|
| Related spectra, with voting (command above) | **60.2%** | 84.5% | 4,013 |
| Related spectra, `--no-voting` | 52.9% | 81.4% | 4,439 |
| Every spectrum on its own | 38.7% | 71.1% | 4,283 |
| First FeNovo models | 27.9% | 65.1% | 3,313 |

How to read this:

- The first two rows depend on repeat spectra, which this test set has many of.
  Expect less on samples where most peptides are measured once. Compare the third
  row with tools that read one spectrum at a time.
- Settings were chosen on other datasets and fixed before this run. An earlier
  version of this pipeline was scored on the same spectra once before.
- Scoring compares residue masses, so I and L count as the same residue.

To reproduce, download the test split from
[NovoBench](https://huggingface.co/datasets/jingbo02/NovoBench)
(`data/nine_species/test.parquet`), then:

```sh
pip install pyarrow
python3 scripts/parquet_to_mgf.py test.parquet test.mgf
# run the command above with -i test.mgf
python3 scripts/score_run.py test.mgf results.tsv
```

## Limitations

- The models were trained on Orbitrap HCD spectra only. ETD and EThcD
  presets exist, but no model has been trained for them.
- Variable terminal modifications are parsed but not applied.
- With `--related`, confidence was fitted on development spectra from three other
  datasets. Without it, confidence only ranks predictions. The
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

These commands train the first models. The whole-path model is trained with
`cargo run --release --example crf`. The full recipe for the related-spectra models
is not packaged yet.

## Crates

| Crate | Purpose |
|---|---|
| `dn-core` | masses, residues, modifications, ion model |
| `dn-io` | MGF, Thermo, Bruker and mzML input; TSV output |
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
