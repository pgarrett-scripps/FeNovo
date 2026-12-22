//! Per-node feature extraction for the trained fragmentation-site scorer.
//!
//! For a
//! candidate prefix mass (a graph node), describe the spectral evidence that it
//! is a *real* peptide cleavage site. The same feature vector is computed both at
//! training time (to dump labelled examples) and at inference time (to score
//! nodes), so the two can never drift apart.
//!
//! Features are computed against the **decharged neutral peaks** (each real ion
//! is one peak, charge already resolved), looking up, for each modelled ion type,
//! the peak that would support this cleavage: its presence, intensity, intensity
//! rank at two locality scales, mass error, and observed charge — plus
//! node-level context (complementary b/y agreement, position, precursor charge).
//! A gradient-boosted tree over these captures the non-linear interactions that a
//! hand-tuned linear node score cannot (see [`crate::model`]).

use dn_core::mass::{AMMONIA, CO, WATER};
use dn_core::{IonModel, NeutralPeak, Tolerance};

/// Ion types probed per cleavage, in feature order. Charge is folded into the
/// matched peak (neutral space), so `b2`/`y2` are not separate entries — the
/// matched peak's `charge` is reported as a feature instead.
pub const N_IONS: usize = 7;
const ION_NAMES: [&str; N_IONS] = ["b", "y", "a", "b-H2O", "y-H2O", "b-NH3", "y-NH3"];
/// Per-ion feature fields. Two intensity normalizations (`int` = global-max,
/// `h` = local-window-max) and three intensity-rank locality scales (`grank`
/// global, `hrank` medium ±25 Da, `lrank` ±56 Da)
/// describe each supporting peak.
pub const N_ION_FIELDS: usize = 8;
const ION_FIELDS: [&str; N_ION_FIELDS] = ["pres", "int", "h", "grank", "hrank", "lrank", "err", "chg"];
/// Node-level (non per-ion) features. `fwd`/`bwd` are the spectrum-graph *ladder
/// connectivity* (how many residue-mass neighbours this prefix has spectral
/// support for, forward/backward) — a real cleavage sits inside a connected
/// ladder, a coincidental decoy node does not. `comp_int` is the weaker of the
/// complementary b/y intensities (both strong => almost certainly real).
const NODE_FIELDS: [&str; 10] =
    ["comp", "fracpos", "prefix", "suffix", "pep", "z", "npres", "fwd", "bwd", "comp_int"];

/// Total feature-vector length.
pub const N_FEATURES: usize = N_IONS * N_ION_FIELDS + NODE_FIELDS.len();

/// Distinct monoisotopic residue masses (I/L merged) for the ladder-connectivity
/// feature.
const RESIDUE_MASSES: [f64; 19] = [
    57.021464, 71.037114, 87.032028, 97.052764, 99.068414, 101.047678, 103.009185, 113.084064,
    114.042927, 115.026943, 128.058578, 128.094963, 129.042593, 131.040485, 137.058912, 147.068414,
    156.101111, 163.063329, 186.079313,
];

// Indices into a node feature vector, reused as edge-endpoint summaries.
const IDX_B_INT: usize = 1; // b.int  (ion 0, field "int" at offset 1)
const IDX_Y_INT: usize = N_ION_FIELDS + 1; // y.int (ion 1)
const IDX_COMP: usize = N_IONS * N_ION_FIELDS; // comp
const IDX_NPRES: usize = N_IONS * N_ION_FIELDS + 6; // npres

/// Medium-locality window (Da) for `halfRank` — between global and `LOCAL_WINDOW`.
const HALF_WINDOW: f64 = 25.0;

/// Amino acids in fixed order for edge one-hot encoding (by base residue).
const AA_ORDER: [char; 20] = [
    'G', 'A', 'S', 'P', 'V', 'T', 'C', 'L', 'N', 'D', 'Q', 'K', 'E', 'M', 'H', 'F', 'R', 'Y', 'W',
    'I',
];

/// Edge feature-vector length: gap/structure summary + endpoint summaries + AA
/// one-hot.
pub const EDGE_N_FEATURES: usize = 12 + 20;

/// Stable edge feature names, aligned to [`edge_features`].
pub fn edge_feature_names() -> Vec<String> {
    let mut n: Vec<String> = [
        "gap_err", "is_bridge", "fracpos_l", "z", "l_comp", "l_npres", "l_bint", "l_yint", "r_comp",
        "r_npres", "r_bint", "r_yint",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    for c in AA_ORDER {
        n.push(format!("is_{c}"));
    }
    n
}

/// Build the edge feature vector for a candidate residue assignment between two
/// nodes, reusing their precomputed node feature vectors `lf`/`rf` as endpoint
/// summaries. `gap_err` is the normalized residue-mass match quality (1=perfect).
#[allow(clippy::too_many_arguments)]
pub fn edge_features(
    gap_err: f32,
    is_bridge: bool,
    fracpos_l: f32,
    z: f32,
    base: char,
    lf: &[f32],
    rf: &[f32],
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), EDGE_N_FEATURES);
    out[0] = gap_err;
    out[1] = if is_bridge { 1.0 } else { 0.0 };
    out[2] = fracpos_l;
    out[3] = z;
    out[4] = lf[IDX_COMP];
    out[5] = lf[IDX_NPRES];
    out[6] = lf[IDX_B_INT];
    out[7] = lf[IDX_Y_INT];
    out[8] = rf[IDX_COMP];
    out[9] = rf[IDX_NPRES];
    out[10] = rf[IDX_B_INT];
    out[11] = rf[IDX_Y_INT];
    for (k, c) in AA_ORDER.iter().enumerate() {
        out[12 + k] = if *c == base { 1.0 } else { 0.0 };
    }
}

/// Index of a base residue in [`AA_ORDER`], if standard.
fn aa_index(c: char) -> Option<usize> {
    AA_ORDER.iter().position(|&x| x == c)
}

/// Fragment-intensity feature length: N-side + C-side residue one-hots (the
/// dipeptide flanking the cleavage), plus local-environment scalars. (A wider
/// ±2-residue window was benchmarked and did not improve test accuracy — the
/// flanking dipeptide already captures the usable fragmentation signal.)
pub const INTENSITY_N_FEATURES: usize = 20 + 20 + 7;

/// Names for the fragment-intensity model, aligned to [`intensity_features`].
pub fn intensity_feature_names() -> Vec<String> {
    let mut n = Vec::with_capacity(INTENSITY_N_FEATURES);
    for c in AA_ORDER {
        n.push(format!("nside_{c}"));
    }
    for c in AA_ORDER {
        n.push(format!("cside_{c}"));
    }
    for s in ["is_y", "fracpos", "pep_len", "z", "n_basic", "n_basic_pre", "n_basic_suf"] {
        n.push(s.to_string());
    }
    n
}

/// Local-sequence features for the fragment-intensity model: the residues
/// flanking cleavage `k` (prefix length, 1..len), the ion type, position, charge,
/// and basic-residue (mobile-proton) context. Lets a tree learn sequence-driven
/// intensity effects (enhanced cleavage C-terminal to D/E, the proline effect,
/// basic-residue proton sequestration) that the spectrum-graph node/edge scorers
/// cannot see (they have no sequence context).
pub fn intensity_features(bases: &[char], k: usize, is_y: bool, z: u8, out: &mut [f32]) {
    debug_assert_eq!(out.len(), INTENSITY_N_FEATURES);
    out.iter_mut().for_each(|v| *v = 0.0);
    let len = bases.len();
    if k == 0 || k >= len {
        return;
    }
    // N-side residue = last of the prefix; C-side = first of the suffix.
    if let Some(i) = aa_index(bases[k - 1]) {
        out[i] = 1.0;
    }
    if let Some(i) = aa_index(bases[k]) {
        out[20 + i] = 1.0;
    }
    let is_basic = |c: char| c == 'R' || c == 'K' || c == 'H';
    let n_basic = bases.iter().filter(|&&c| is_basic(c)).count();
    let n_basic_pre = bases[..k].iter().filter(|&&c| is_basic(c)).count();
    let base = 40;
    out[base] = if is_y { 1.0 } else { 0.0 };
    out[base + 1] = k as f32 / len as f32;
    out[base + 2] = len as f32;
    out[base + 3] = z as f32;
    out[base + 4] = n_basic as f32;
    out[base + 5] = n_basic_pre as f32;
    out[base + 6] = (n_basic - n_basic_pre) as f32;
}

/// Local-rank window (Da) — intensity rank among nearby peaks.
const LOCAL_WINDOW: f64 = 56.0;

/// Stable feature names, aligned to [`node_features`] output order.
pub fn feature_names() -> Vec<String> {
    let mut names = Vec::with_capacity(N_FEATURES);
    for ion in ION_NAMES {
        for f in ION_FIELDS {
            names.push(format!("{ion}.{f}"));
        }
    }
    for f in NODE_FIELDS {
        names.push(f.to_string());
    }
    names
}

/// Precomputed per-spectrum context for feature extraction. Built once per
/// spectrum, then queried per candidate node mass.
pub struct FeatureCtx<'a> {
    peaks: &'a [NeutralPeak],
    total: f64,
    nterm_mod: f64,
    cterm_mod: f64,
    max_intensity: f64,
    precursor_charge: f64,
    tol: Tolerance,
    /// Global intensity rank per peak (0 = most intense).
    grank: Vec<u32>,
    /// Intensity rank within the medium (±`HALF_WINDOW`) window.
    hrank: Vec<u32>,
    /// Local intensity rank per peak (count of more-intense peaks within window).
    lrank: Vec<u32>,
    /// Max intensity within ±`LOCAL_WINDOW` of each peak (for local-norm `h`).
    local_max: Vec<f32>,
}

impl<'a> FeatureCtx<'a> {
    /// Build feature context from decharged peaks (ascending by neutral mass).
    pub fn new(
        peaks: &'a [NeutralPeak],
        total: f64,
        model: &IonModel,
        precursor_charge: u8,
        tol: Tolerance,
    ) -> Self {
        let max_intensity = peaks.iter().map(|p| p.intensity).fold(0.0f32, f32::max).max(1.0) as f64;
        let grank = global_ranks(peaks);
        let hrank = local_ranks(peaks, HALF_WINDOW);
        let lrank = local_ranks(peaks, LOCAL_WINDOW);
        let local_max = local_max_intensity(peaks, LOCAL_WINDOW);
        FeatureCtx {
            peaks,
            total,
            nterm_mod: model.nterm_mod,
            cterm_mod: model.cterm_mod,
            max_intensity,
            precursor_charge: precursor_charge as f64,
            tol,
            grank,
            hrank,
            lrank,
            local_max,
        }
    }

    /// Most intense peak whose neutral mass matches `target` within tolerance;
    /// returns its index and absolute mass error.
    fn best_match(&self, target: f64) -> Option<(usize, f64)> {
        if target <= 0.0 {
            return None;
        }
        let w = self.tol.window(target);
        let lo = self.peaks.partition_point(|p| p.neutral_mass < target - w);
        let mut best: Option<(usize, f32)> = None;
        let mut i = lo;
        while i < self.peaks.len() && self.peaks[i].neutral_mass <= target + w {
            let v = self.peaks[i].intensity;
            if best.is_none_or(|(_, bv)| v > bv) {
                best = Some((i, v));
            }
            i += 1;
        }
        best.map(|(idx, _)| (idx, (self.peaks[idx].neutral_mass - target).abs()))
    }

    /// Is there any peak within tolerance of `target`?
    fn has_peak(&self, target: f64) -> bool {
        if target <= 0.0 {
            return false;
        }
        let w = self.tol.window(target);
        let lo = self.peaks.partition_point(|p| p.neutral_mass < target - w);
        lo < self.peaks.len() && self.peaks[lo].neutral_mass <= target + w
    }

    /// Does the spectrum support a node at prefix `p` (its b- or y-ion present)?
    /// Used for the ladder-connectivity feature.
    fn prefix_supported(&self, p: f64) -> bool {
        if p <= 0.0 || p >= self.total {
            return false;
        }
        self.has_peak(p + self.nterm_mod) || self.has_peak((self.total - p) + WATER + self.cterm_mod)
    }

    /// Write the feature vector for a candidate prefix mass into `out` (length
    /// [`N_FEATURES`]). N-/C-terminal fixed mods are folded into the expected
    /// neutral masses so the lookups line up with the decharged peaks.
    pub fn write(&self, mass: f64, out: &mut [f32]) {
        debug_assert_eq!(out.len(), N_FEATURES);
        let t = self.total;
        let b = mass + self.nterm_mod;
        let y = (t - mass) + WATER + self.cterm_mod;
        let targets = [
            b,             // b
            y,             // y
            b - CO,        // a
            b - WATER,     // b-H2O
            y - WATER,     // y-H2O
            b - AMMONIA,   // b-NH3
            y - AMMONIA,   // y-NH3
        ];

        let mut npres = 0u32;
        let (mut pres_b, mut pres_y) = (0.0f32, 0.0f32);
        for (k, &target) in targets.iter().enumerate() {
            let base = k * N_ION_FIELDS;
            match self.best_match(target) {
                Some((idx, err)) => {
                    let p = &self.peaks[idx];
                    let w = self.tol.window(target).max(1e-9);
                    out[base] = 1.0; // pres
                    out[base + 1] = (p.intensity as f64 / self.max_intensity) as f32; // int (global norm)
                    out[base + 2] = p.intensity / self.local_max[idx].max(1e-9); // h (local norm)
                    out[base + 3] = 1.0 / (1.0 + self.grank[idx] as f32); // grank (1=top)
                    out[base + 4] = 1.0 / (1.0 + self.hrank[idx] as f32); // hrank (medium)
                    out[base + 5] = 1.0 / (1.0 + self.lrank[idx] as f32); // lrank (1=top)
                    out[base + 6] = (1.0 - err / w).max(0.0) as f32; // err (1=perfect)
                    out[base + 7] = p.charge as f32; // chg
                    npres += 1;
                    if k == 0 {
                        pres_b = 1.0;
                    } else if k == 1 {
                        pres_y = 1.0;
                    }
                }
                None => {
                    for f in 0..N_ION_FIELDS {
                        out[base + f] = 0.0;
                    }
                }
            }
        }

        // Node-level context.
        let nl = N_IONS * N_ION_FIELDS;
        out[nl] = pres_b * pres_y; // comp: both b and y present
        out[nl + 1] = (mass / t.max(1e-9)) as f32; // fracpos
        out[nl + 2] = (mass / 1000.0) as f32; // prefix mass (scaled)
        out[nl + 3] = ((t - mass) / 1000.0) as f32; // suffix mass (scaled)
        out[nl + 4] = (t / 1000.0) as f32; // peptide mass (scaled)
        out[nl + 5] = self.precursor_charge as f32; // z
        out[nl + 6] = npres as f32; // number of ion types present

        // Ladder connectivity: how many residue-mass neighbours have spectral
        // support, forward (prefix+r) and backward (prefix-r). A real cleavage is
        // embedded in a connected ladder; a coincidental decoy node is not.
        let (mut fwd, mut bwd) = (0u32, 0u32);
        for &r in &RESIDUE_MASSES {
            if self.prefix_supported(mass + r) {
                fwd += 1;
            }
            if self.prefix_supported(mass - r) {
                bwd += 1;
            }
        }
        let nr = RESIDUE_MASSES.len() as f32;
        out[nl + 7] = fwd as f32 / nr; // fwd connectivity (normalized)
        out[nl + 8] = bwd as f32 / nr; // bwd connectivity (normalized)
        out[nl + 9] = if pres_b > 0.0 && pres_y > 0.0 {
            out[IDX_B_INT].min(out[IDX_Y_INT]) // comp_int: weaker of complementary b/y intensities
        } else {
            0.0
        };
    }

    /// Convenience: allocate and return the feature vector for `mass`.
    pub fn features(&self, mass: f64) -> Vec<f32> {
        let mut v = vec![0.0f32; N_FEATURES];
        self.write(mass, &mut v);
        v
    }
}

/// Global intensity rank per peak (0 = most intense).
fn global_ranks(peaks: &[NeutralPeak]) -> Vec<u32> {
    let mut order: Vec<usize> = (0..peaks.len()).collect();
    order.sort_by(|&a, &b| {
        peaks[b].intensity.partial_cmp(&peaks[a].intensity).unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut rank = vec![0u32; peaks.len()];
    for (r, &idx) in order.iter().enumerate() {
        rank[idx] = r as u32;
    }
    rank
}

/// Local intensity rank per peak: number of more-intense peaks within ±`window`
/// Da (peaks ascending by neutral mass).
fn local_ranks(peaks: &[NeutralPeak], window: f64) -> Vec<u32> {
    let n = peaks.len();
    let mut out = vec![0u32; n];
    for i in 0..n {
        let mut rank = 0u32;
        let mut j = i;
        while j > 0 && peaks[j - 1].neutral_mass >= peaks[i].neutral_mass - window {
            j -= 1;
            if peaks[j].intensity > peaks[i].intensity {
                rank += 1;
            }
        }
        let mut k = i + 1;
        while k < n && peaks[k].neutral_mass <= peaks[i].neutral_mass + window {
            if peaks[k].intensity > peaks[i].intensity {
                rank += 1;
            }
            k += 1;
        }
        out[i] = rank;
    }
    out
}

/// Max intensity within ±`window` Da of each peak (peaks ascending by mass).
fn local_max_intensity(peaks: &[NeutralPeak], window: f64) -> Vec<f32> {
    let n = peaks.len();
    let mut out = vec![1.0f32; n];
    for i in 0..n {
        let mut m = peaks[i].intensity;
        let mut j = i;
        while j > 0 && peaks[j - 1].neutral_mass >= peaks[i].neutral_mass - window {
            j -= 1;
            m = m.max(peaks[j].intensity);
        }
        let mut k = i + 1;
        while k < n && peaks[k].neutral_mass <= peaks[i].neutral_mass + window {
            m = m.max(peaks[k].intensity);
            k += 1;
        }
        out[i] = m.max(1e-9);
    }
    out
}
