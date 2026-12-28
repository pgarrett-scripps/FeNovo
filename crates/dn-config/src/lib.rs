//! `dn-config` — Sage-compatible JSON configuration.
//!
//! Reads a configuration file in (a subset of) [Sage]'s `config.json` format and
//! produces a [`dn_engine::EngineConfig`]. Database-search-only fields (FASTA,
//! enzyme digestion, decoys, quant) are accepted and ignored; the
//! modification, tolerance, ion-kind, and peak-processing fields are honored.
//! A few de-novo-specific extensions live under an optional `denovo` block.
//!
//! [Sage]: https://github.com/lazear/sage
//!
//! ```json
//! {
//!   "database": {
//!     "static_mods":   { "C": 57.02146 },
//!     "variable_mods": { "M": [15.9949], "^": [304.207] },
//!     "ion_kinds": ["b", "y"]
//!   },
//!   "fragment_tol": { "ppm": [-20, 20] },
//!   "max_fragment_charge": 2,
//!   "report_psms": 5,
//!   "deisotope": true,
//!   "denovo": { "emit_tags": true, "tag_min_len": 3, "min_peptide_confidence": 0.5 }
//! }
//! ```

use std::collections::BTreeMap;
use std::path::Path;

use dn_core::aa::Alphabet;
use dn_core::{CleavageSide, EnzymeSpec, IonModel, ModConfig, ModSpec, ModTarget, Tolerance};
use dn_engine::EngineConfig;
use serde::Deserialize;

/// A loaded configuration plus any non-fatal warnings produced while building it.
pub struct LoadedConfig {
    pub engine: EngineConfig,
    pub warnings: Vec<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct RawConfig {
    database: Database,
    fragment_tol: Option<TolSpec>,
    max_fragment_charge: Option<u8>,
    #[serde(alias = "candidates")]
    report_psms: Option<usize>,
    deisotope: Option<bool>,
    max_peaks: Option<usize>,
    denovo: DeNovo,
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct Database {
    static_mods: BTreeMap<String, f64>,
    variable_mods: BTreeMap<String, VarMod>,
    max_variable_mods: Option<usize>,
    ion_kinds: Option<Vec<String>>,
    /// Sage-style enzyme block. Drives the digest priors (terminal-site bonus,
    /// missed-cleavage penalty, terminal anchor nodes). Default: trypsin.
    enzyme: Option<EnzymeBlock>,
}

/// Sage's `database.enzyme`: `cleave_at` residues, optional `restrict` residue,
/// and `c_terminal` (true = cleave C-side, the Sage default). A `name` shortcut
/// is also accepted for convenience.
#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct EnzymeBlock {
    name: Option<String>,
    cleave_at: Option<String>,
    restrict: Option<String>,
    c_terminal: Option<bool>,
}

impl EnzymeBlock {
    /// Resolve to an enzyme spec. `None` means non-specific (digest priors off).
    fn resolve(&self, warnings: &mut Vec<String>) -> Option<EnzymeSpec> {
        if let Some(name) = &self.name {
            // A name of "none"/"nonspecific" intentionally returns None.
            let low = name.trim().to_ascii_lowercase();
            if matches!(low.as_str(), "none" | "nonspecific" | "non-specific" | "unspecific") {
                return None;
            }
            if let Some(e) = EnzymeSpec::from_name(name) {
                return Some(e);
            }
            // Unknown name: only fall back to cleave_at if the block actually gives
            // sites. Otherwise disable the digest priors (non-specific) rather than
            // silently applying trypsin's K/R bias to a non-trypsin sample.
            if self.cleave_at.is_none() {
                warnings.push(format!(
                    "unknown enzyme name {name:?} and no cleave_at; disabling digest priors (non-specific)"
                ));
                return None;
            }
            warnings.push(format!("unknown enzyme name {name:?}; falling back to cleave_at"));
        }
        let Some(cleave_at) = &self.cleave_at else {
            // No name and no sites: a default empty Sage enzyme block. Keep trypsin.
            return Some(EnzymeSpec::trypsin());
        };
        let side = if self.c_terminal.unwrap_or(true) { CleavageSide::C } else { CleavageSide::N };
        let restrict = self.restrict.as_ref().and_then(|s| s.chars().next());
        EnzymeSpec::from_sites(cleave_at, side, restrict)
    }
}

/// A variable mod value: Sage uses an array of masses, but tolerate a scalar.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum VarMod {
    One(f64),
    Many(Vec<f64>),
}

impl VarMod {
    fn masses(&self) -> Vec<f64> {
        match self {
            VarMod::One(m) => vec![*m],
            VarMod::Many(v) => v.clone(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct TolSpec {
    ppm: Option<[f64; 2]>,
    da: Option<[f64; 2]>,
}

impl TolSpec {
    /// Convert Sage's signed [lower, upper] bounds into a symmetric tolerance.
    fn tolerance(&self) -> Option<Tolerance> {
        if let Some([lo, hi]) = self.ppm {
            Some(Tolerance::Ppm(lo.abs().max(hi.abs())))
        } else {
            self.da.map(|[lo, hi]| Tolerance::Da(lo.abs().max(hi.abs())))
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(default)]
struct DeNovo {
    emit_tags: bool,
    tag_min_len: usize,
    min_peptide_confidence: f64,
    /// Optional preset shortcut: "hcd" | "etd" | "ethcd" | "agnostic".
    fragmentation: Option<String>,
    /// Keep only the best-connected ion-series interpretation per peak.
    prune_ion_type: bool,
    /// Rerank k-best candidates by spectral match (default true).
    rerank: bool,
    /// Score candidates against the raw m/z spectrum (multi-charge + losses).
    raw_rerank: bool,
    /// Weight on the unigram amino-acid background prior in the reranker.
    aa_prior_weight: Option<f64>,
    /// Tryptic C-terminal K/R bonus in the reranker.
    tryptic_cterm_bonus: Option<f64>,
    /// Tryptic internal-K/R penalty in the reranker.
    tryptic_internal_penalty: Option<f64>,
    /// Optional scoring overrides (None = engine default).
    complementary_bonus: Option<f64>,
    peak_bonus: Option<f64>,
    pair_penalty: Option<f64>,
    intensity_weight: Option<f64>,
    ladder_weight: Option<f64>,
    ladder_hops: Option<usize>,
    mass_error_weight: Option<f64>,
    density_weight: Option<f64>,
    rank_intensity: Option<bool>,
    /// Override node-merge tolerance (ppm) independently of fragment_tol.
    node_merge_ppm: Option<f64>,
    /// The instrument's real fragment mass accuracy (ppm), independent of the
    /// search `fragment_tol`. Sets the `tight_frac` reranker feature's window.
    /// Default 5.0 (what the shipped models were trained at); raise for a
    /// lower-accuracy analyzer and retrain.
    fragment_accuracy_ppm: Option<f64>,
    /// Generate 3-residue gap-bridge edges (raises reconstructability ceiling).
    allow_triple_edges: Option<bool>,
    /// Penalty per triple (3-residue) bridge edge.
    triple_penalty: Option<f64>,
    /// Diverse k-best: max beam entries per predecessor (0 = plain top-K).
    diversity_cap: Option<usize>,
    /// Per-node score offset (counteracts beam length bias with trained scorer).
    node_score_offset: Option<f64>,
    /// Score for virtual C-terminal K/R anchor nodes (tryptic digest prior).
    cterm_digest_score: Option<f64>,
    /// Two-stage rerank: full reranker runs only on the top-M candidates by
    /// spectral score (0 = rerank all). Speeds large-K search.
    rerank_topm: Option<usize>,
    /// Collapse neutral-loss satellite peaks in preprocessing (reduces ghost nodes).
    collapse_neutral_loss: Option<bool>,
    /// Novor-style refinement: re-spell the top peptide's ambiguous mass segments.
    refine: Option<bool>,
    /// Refinement breadth: number of top candidates re-spelled + re-ranked
    /// (default 10). Lower values reduce refinement work.
    refine_m: Option<usize>,
    /// Refinement gate: when the top-1/top-2 rerank margin is at least this, only
    /// the top-1 is refined. Defaults to 1.0, trading some candidate coverage
    /// for throughput; DN_REFINE_GATE=inf disables the gate.
    refine_gate: Option<f64>,
    /// Keep the unrefined top answer when the reranker scores it at least this
    /// much above the best refined one. Unset: always report the refined answer.
    refine_keep_margin: Option<f64>,
}

impl Default for DeNovo {
    fn default() -> Self {
        Self {
            emit_tags: true,
            tag_min_len: 3,
            min_peptide_confidence: 0.5,
            fragmentation: None,
            prune_ion_type: false,
            rerank: true,
            raw_rerank: false,
            aa_prior_weight: None,
            tryptic_cterm_bonus: None,
            tryptic_internal_penalty: None,
            complementary_bonus: None,
            peak_bonus: None,
            pair_penalty: None,
            intensity_weight: None,
            ladder_weight: None,
            ladder_hops: None,
            mass_error_weight: None,
            density_weight: None,
            rank_intensity: None,
            node_merge_ppm: None,
            fragment_accuracy_ppm: None,
            allow_triple_edges: None,
            triple_penalty: None,
            diversity_cap: None,
            node_score_offset: None,
            cterm_digest_score: None,
            rerank_topm: None,

            collapse_neutral_loss: None,
            refine: None,
            refine_m: None,
            refine_gate: None,
            refine_keep_margin: None,
        }
    }
}

/// Parse a config from a JSON string.
pub fn from_str(json: &str) -> Result<LoadedConfig, String> {
    let raw: RawConfig = serde_json::from_str(json).map_err(|e| format!("invalid config JSON: {e}"))?;
    Ok(build(raw))
}

/// Load and parse a config file.
pub fn load(path: impl AsRef<Path>) -> Result<LoadedConfig, String> {
    let text = std::fs::read_to_string(path.as_ref())
        .map_err(|e| format!("cannot read {}: {e}", path.as_ref().display()))?;
    from_str(&text)
}

fn build(raw: RawConfig) -> LoadedConfig {
    let mut warnings = Vec::new();

    // --- Modifications ---
    let mut static_mods = Vec::new();
    for (key, mass) in &raw.database.static_mods {
        match ModTarget::parse(key) {
            Some(target) => static_mods.push(ModSpec { target, mass: *mass }),
            None => warnings.push(format!("ignoring unparseable static mod key {key:?}")),
        }
    }
    let mut variable_mods = Vec::new();
    for (key, vm) in &raw.database.variable_mods {
        match ModTarget::parse(key) {
            Some(target) => {
                for mass in vm.masses() {
                    variable_mods.push(ModSpec { target, mass });
                }
            }
            None => warnings.push(format!("ignoring unparseable variable mod key {key:?}")),
        }
    }
    let mods = ModConfig {
        static_mods,
        variable_mods,
        max_variable_mods: raw.database.max_variable_mods.unwrap_or(2),
    };
    warnings.extend(mods.warnings());
    let alphabet = Alphabet::from_mods(&mods);

    // --- Ion model ---
    let mut model = match raw.denovo.fragmentation.as_deref() {
        Some("hcd") => IonModel::hcd(),
        Some("hcd_losses") => IonModel::hcd_losses(),
        Some("etd") => IonModel::etd(),
        Some("ethcd") => IonModel::ethcd(),
        Some("agnostic") | None => default_or_ion_kinds(&raw.database.ion_kinds, &mut warnings),
        Some(other) => {
            warnings.push(format!("unknown fragmentation {other:?}; using agnostic"));
            IonModel::agnostic()
        }
    };
    if let Some(maxz) = raw.max_fragment_charge {
        model.charges = (1..=maxz.max(1)).collect();
    }
    let max_fragment_charge = raw.max_fragment_charge;
    model.nterm_mod = mods.static_nterm_shift();
    model.cterm_mod = mods.static_cterm_shift();

    // --- Tolerances / preprocessing / search ---
    let mut cfg = EngineConfig {
        alphabet,
        model,
        k: raw.report_psms.unwrap_or(5),
        emit_tags: raw.denovo.emit_tags,
        tag_min_len: raw.denovo.tag_min_len.max(1),
        min_peptide_confidence: raw.denovo.min_peptide_confidence,
        rerank: raw.denovo.rerank,
        raw_rerank: raw.denovo.raw_rerank,
        aa_prior_weight: raw.denovo.aa_prior_weight.unwrap_or(0.0),
        tryptic_cterm_bonus: raw.denovo.tryptic_cterm_bonus.unwrap_or(0.0),
        tryptic_internal_penalty: raw.denovo.tryptic_internal_penalty.unwrap_or(0.0),
        refine: raw.denovo.refine.unwrap_or(false),
        refine_m: raw.denovo.refine_m.unwrap_or(10),
        refine_gate: raw.denovo.refine_gate.unwrap_or(1.0),
        refine_keep_margin: raw.denovo.refine_keep_margin,
        ..Default::default()
    };
    // --- Enzyme (digest priors) ---
    // Absent block => trypsin (the trained default). An explicit non-specific
    // enzyme disables every digest prior via an empty cleavage-site set.
    cfg.scoring.enzyme = match &raw.database.enzyme {
        Some(block) => block.resolve(&mut warnings).unwrap_or_else(EnzymeSpec::nonspecific),
        None => EnzymeSpec::trypsin(),
    };

    if let Some(tol) = raw.fragment_tol.as_ref().and_then(|t| t.tolerance()) {
        cfg.scoring.tolerance = tol;
        cfg.scoring.node_merge_tolerance = tol;
        cfg.prep.tolerance = tol;
    }
    if let Some(d) = raw.deisotope {
        cfg.prep.deisotope = d;
    }
    if let Some(maxz) = max_fragment_charge {
        cfg.prep.max_fragment_charge = maxz.max(1);
    }
    cfg.scoring.prune_ion_type = raw.denovo.prune_ion_type;
    if let Some(v) = raw.denovo.complementary_bonus {
        cfg.scoring.complementary_bonus = v;
    }
    if let Some(v) = raw.denovo.peak_bonus {
        cfg.scoring.peak_bonus = v;
    }
    if let Some(v) = raw.denovo.pair_penalty {
        cfg.scoring.pair_penalty = v;
    }
    if let Some(v) = raw.denovo.intensity_weight {
        cfg.scoring.intensity_weight = v;
    }
    if let Some(v) = raw.denovo.ladder_weight {
        cfg.scoring.ladder_weight = v;
    }
    if let Some(v) = raw.denovo.ladder_hops {
        cfg.scoring.ladder_hops = v;
    }
    if let Some(v) = raw.denovo.mass_error_weight {
        cfg.scoring.mass_error_weight = v;
    }
    if let Some(v) = raw.denovo.density_weight {
        cfg.scoring.density_weight = v;
    }
    if let Some(v) = raw.denovo.rank_intensity {
        cfg.scoring.rank_intensity = v;
    }
    if let Some(ppm) = raw.denovo.node_merge_ppm {
        cfg.scoring.node_merge_tolerance = Tolerance::Ppm(ppm);
    }
    if let Some(ppm) = raw.denovo.fragment_accuracy_ppm {
        cfg.scoring.fragment_accuracy_ppm = ppm;
    }
    if let Some(v) = raw.denovo.allow_triple_edges {
        cfg.scoring.allow_triple_edges = v;
    }
    if let Some(v) = raw.denovo.triple_penalty {
        cfg.scoring.triple_penalty = v;
    }
    if let Some(v) = raw.denovo.diversity_cap {
        cfg.diversity_cap = v;
    }
    if let Some(v) = raw.denovo.node_score_offset {
        cfg.scoring.node_score_offset = v;
    }
    if let Some(v) = raw.denovo.cterm_digest_score {
        cfg.scoring.cterm_digest_score = v;
    }
    if let Some(v) = raw.denovo.rerank_topm {
        cfg.rerank_topm = v;
    }
    if let Some(v) = raw.denovo.collapse_neutral_loss {
        cfg.prep.collapse_neutral_loss = v;
    }
    if let Some(mp) = raw.max_peaks {
        // Spread Sage's total-peak budget across ~100 Da windows.
        cfg.prep.top_peaks_per_window = (mp / 10).clamp(4, 50);
    }

    LoadedConfig { engine: cfg, warnings }
}

fn default_or_ion_kinds(kinds: &Option<Vec<String>>, warnings: &mut Vec<String>) -> IonModel {
    let Some(kinds) = kinds else {
        return IonModel::agnostic();
    };
    let mut series = Vec::new();
    for k in kinds {
        match IonModel::series_by_name(k) {
            Some(s) => series.push(s),
            None => warnings.push(format!("ion kind {k:?} is not supported; skipping")),
        }
    }
    if series.is_empty() {
        warnings.push("no usable ion_kinds; using agnostic model".into());
        return IonModel::agnostic();
    }
    IonModel { series, charges: vec![1, 2], nterm_mod: 0.0, cterm_mod: 0.0 }
}
