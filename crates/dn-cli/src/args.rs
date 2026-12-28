//! Shared CLI flag groups.
//!
//! `run`, `bench`, and `train-dump` all need the same three things: an engine
//! configuration, a set of trained models, and the sequence-prior knobs. Each
//! subcommand used to declare (and wire up) those flags itself, which is how
//! `train-dump` ended up silently missing `--rerank-model`. They are now three
//! `#[command(flatten)]` groups that own both the flags and the code that turns
//! them into an `EngineConfig`.

use std::io;
use std::path::PathBuf;
use std::sync::Arc;

use clap::{Args, ValueEnum};
use dn_core::IonModel;
use dn_engine::EngineConfig;
use dn_graph::{GbdtModel, KmerSet};

#[derive(Clone, Copy, ValueEnum)]
pub enum Preset {
    Hcd,
    Etd,
    Ethcd,
    Agnostic,
}

impl Preset {
    pub fn model(self) -> IonModel {
        match self {
            Preset::Hcd => IonModel::hcd(),
            Preset::Etd => IonModel::etd(),
            Preset::Ethcd => IonModel::ethcd(),
            Preset::Agnostic => IonModel::agnostic(),
        }
    }
}

/// Where the engine configuration comes from, and how many threads to use.
#[derive(Args)]
pub struct EngineArgs {
    /// Sage-style JSON config (mods, tolerances, ion kinds). Overrides the
    /// preset/tolerance/k flags when given.
    #[arg(short, long)]
    pub config: Option<PathBuf>,
    /// Fragmentation preset (ignored if --config is given). Defaults to
    /// `agnostic` for `run` and `hcd` for `bench`/`train-dump`.
    #[arg(long, value_enum)]
    pub preset: Option<Preset>,
    /// Fragment tolerance in ppm (ignored if --config is given).
    #[arg(long, default_value_t = 20.0)]
    pub tolerance_ppm: f64,
    /// Candidates to report per spectrum (ignored if --config is given).
    #[arg(short, long, default_value_t = 5)]
    pub k: usize,
    /// Worker threads (0 = all cores).
    #[arg(long, default_value_t = 0)]
    pub threads: usize,
}

impl EngineArgs {
    /// Size the rayon pool, then load `--config` or synthesize a config from the
    /// preset/tolerance/k flags. `fallback_preset` is the subcommand's default;
    /// `run` and `bench` historically disagreed, so it stays explicit per caller
    /// rather than hiding in a shared `default_value`.
    pub fn build(&self, fallback_preset: Preset) -> io::Result<EngineConfig> {
        if self.threads > 0 {
            rayon::ThreadPoolBuilder::new()
                .num_threads(self.threads)
                .build_global()
                .ok();
        }
        let Some(path) = &self.config else {
            return Ok(self.config_from_flags(fallback_preset));
        };
        let loaded =
            dn_config::load(path).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        for w in &loaded.warnings {
            eprintln!("config warning: {w}");
        }
        Ok(loaded.engine)
    }

    fn config_from_flags(&self, fallback_preset: Preset) -> EngineConfig {
        let tol = dn_core::Tolerance::Ppm(self.tolerance_ppm);
        let mut cfg = EngineConfig {
            model: self.preset.unwrap_or(fallback_preset).model(),
            k: self.k,
            ..Default::default()
        };
        cfg.scoring.tolerance = tol;
        cfg.scoring.node_merge_tolerance = tol;
        cfg.prep.tolerance = tol;
        cfg
    }
}

/// The trained models, all optional; absent means the hand-tuned scoring path.
#[derive(Args)]
pub struct ModelArgs {
    /// Trained node-scorer model (JSON from `dn-train node`).
    #[arg(long)]
    pub model: Option<PathBuf>,
    /// Trained edge-scorer model (same JSON format as the node scorer).
    #[arg(long)]
    pub edge_model: Option<PathBuf>,
    /// Trained peptide reranker model (JSON from `dn-train rerank`).
    #[arg(long)]
    pub rerank_model: Option<PathBuf>,
    /// Trained fragment-intensity model (adds intensity-correlation features).
    #[arg(long)]
    pub intensity_model: Option<PathBuf>,
    /// Whole-path (CRF) scorer; replaces the node scorer and k-best search.
    #[arg(long)]
    pub crf_model: Option<PathBuf>,
    /// Node lists of related spectra (from `crf nodes`); needs --group-rel.
    #[arg(long, requires = "group_rel")]
    pub group_lists: Option<PathBuf>,
    /// Relatives per spectrum: `id<TAB>count<TAB>index:cosine ...`.
    #[arg(long)]
    pub group_rel: Option<PathBuf>,
    /// Least weighted support of a node borrowed from relatives.
    #[arg(long, default_value_t = 0.2)]
    pub borrow_min: f64,
    /// Most nodes borrowed per spectrum.
    #[arg(long, default_value_t = 30)]
    pub borrow_max: usize,
}

/// A named model flag and the config field it fills.
type ModelSlot<'a> = (&'a str, &'a Option<PathBuf>, fn(&mut EngineConfig, Arc<GbdtModel>));

impl ModelArgs {
    pub fn attach(&self, cfg: &mut EngineConfig) -> io::Result<()> {
        let slots: [ModelSlot; 4] = [
            ("node", &self.model, |c, m| c.node_model = Some(m)),
            ("edge", &self.edge_model, |c, m| c.edge_model = Some(m)),
            ("rerank", &self.rerank_model, |c, m| {
                c.fragment_features =
                    m.feature_names.iter().filter(|n| dn_engine::fragments::NAMES.contains(&n.as_str())).count();
                c.rerank_model = Some(m)
            }),
            ("intensity", &self.intensity_model, |c, m| c.intensity_model = Some(m)),
        ];
        for (label, path, set) in slots {
            let Some(p) = path else { continue };
            let m = Arc::new(GbdtModel::load(p)?);
            eprintln!(
                "Loaded {label} model from {} ({} trees, {} features)",
                p.display(),
                m.trees.len(),
                m.n_features
            );
            set(cfg, m);
        }
        if let Some(p) = &self.crf_model {
            let c = dn_engine::crf::Crf::load(&p.to_string_lossy(), cfg);
            cfg.crf = Some(Arc::new(c));
        }
        if let (Some(l), Some(r)) = (&self.group_lists, &self.group_rel) {
            cfg.borrow_min = self.borrow_min;
            cfg.borrow_max = self.borrow_max;
            cfg.groups = Some(Arc::new(dn_engine::group::GroupDb::load(&l.to_string_lossy(), &r.to_string_lossy())?));
        }
        Ok(())
    }
}

/// Sequence-prior knobs: gap-ordering branching and organism-aware reranking.
#[derive(Args)]
pub struct PriorArgs {
    /// Emit all residue orderings of bridged gaps (lets the reranker/prior pick).
    #[arg(long, default_value_t = false)]
    pub branch_gaps: bool,
    /// Organism-aware reranking: reference proteome FASTA. Candidates are
    /// penalized for k-mers absent from this proteome (helps known-organism
    /// samples; off by default). Enables gap-ordering branching automatically.
    #[arg(long)]
    pub proteome: Option<PathBuf>,
    /// K-mer size for --proteome (best ~7-8).
    #[arg(long, default_value_t = 8)]
    pub proteome_k: usize,
    /// Penalty per proteome-absent k-mer (0 = off).
    #[arg(long, default_value_t = 3.0)]
    pub proteome_weight: f64,
}

impl PriorArgs {
    /// Wire the priors into the config, then check the attached reranker's
    /// feature layout matches the features this run actually enabled.
    pub fn apply(&self, cfg: &mut EngineConfig) -> io::Result<()> {
        cfg.scoring.branch_gap_orderings |= self.branch_gaps;
        if let Some(p) = &self.proteome {
            let ks = KmerSet::from_fasta(p, self.proteome_k)?;
            eprintln!(
                "Loaded proteome k-mer set from {} (k={}, {} k-mers, weight {})",
                p.display(),
                self.proteome_k,
                ks.len(),
                self.proteome_weight
            );
            cfg.proteome_kmers = Some(Arc::new(ks));
            cfg.proteome_weight = self.proteome_weight;
            // The correct ordering must be a candidate before it can be promoted.
            cfg.scoring.branch_gap_orderings = true;
        }
        cfg.validate_rerank_features()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))
    }
}
