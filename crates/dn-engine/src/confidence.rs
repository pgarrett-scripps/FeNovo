//! peptide and per-residue confidence

use super::*;

/// Bidirectional consensus per-residue confidence for the reported call.
///
/// Idea #4 (bidirectional assembly): a residue is only as trustworthy as the two
/// cleavages that bound it, and a cleavage is trustworthy when *both* ion ladders
/// independently place it. Each internal cleavage at prefix residue-sum `cut`
/// (k = 1..n-1) is tested for a primary N-terminal (b-type) ion and, separately, a
/// primary C-terminal (y-type) ion against the observed peaks — the two ladders'
/// readings of where the backbone breaks. A residue between cuts `i` and `i+1` is
/// N-confirmed when *both* its bounding cuts carry a b-ion (the N→C reading agrees
/// across it) and C-confirmed when both carry a y-ion (the C→N reading agrees).
/// Residues confirmed by both ladders are localized by consensus (full weight);
/// single-ladder residues are weaker; residues whose flank neither ladder supports
/// (gap-bridged) are flagged. The peptide's `overall` confidence scales the whole
/// vector so cross-spectrum ranking is preserved. Primary b/y only (series weight
/// ≥ 1), matching refinement's anchor rule — loss/a-ion satellites make false
/// anchors. cut[0]=0 and cut[n]=total are the precursor-defined termini, supported
/// by both ladders by definition.
pub fn bidirectional_residue_confidence(
    peaks: &[dn_core::NeutralPeak],
    res: &[f64],
    model: &IonModel,
    total: f64,
    tol: dn_core::Tolerance,
    overall: f64,
) -> Vec<f32> {
    residue_ladder_support(peaks, res, model, total, tol)
        .into_iter()
        .map(|(n_conf, c_conf)| (overall * consensus_factor(n_conf, c_conf)) as f32)
        .collect()
}

/// Per-residue two-ladder support: for each residue (between cuts `i` and `i+1`),
/// whether *both* its bounding cuts are seen as a b-ion (`.0`, N-confirmed) and
/// whether both are seen as a y-ion (`.1`, C-confirmed). Primary b/y only (series
/// weight ≥ 1). cut[0]=0 and cut[n]=total are the precursor-defined termini,
/// supported by both ladders by definition.
pub(crate) fn residue_ladder_support(
    peaks: &[dn_core::NeutralPeak],
    res: &[f64],
    model: &IonModel,
    total: f64,
    tol: dn_core::Tolerance,
) -> Vec<(bool, bool)> {
    use dn_core::Terminus;
    let n = res.len();
    if n == 0 {
        return Vec::new();
    }
    let mut bsup = vec![false; n + 1];
    let mut ysup = vec![false; n + 1];
    bsup[0] = true;
    ysup[0] = true;
    bsup[n] = true;
    ysup[n] = true;
    let mut prefix = 0.0;
    for k in 1..n {
        prefix += res[k - 1];
        let suffix = total - prefix;
        for ser in &model.series {
            if ser.weight < 1.0 {
                continue; // primary b/y only; loss/a-ion satellites make false anchors
            }
            let (neutral, slot) = match ser.terminus {
                Terminus::N => (prefix + ser.offset + model.nterm_mod, &mut bsup),
                Terminus::C => (suffix + ser.offset + model.cterm_mod, &mut ysup),
            };
            if best_match_idx(peaks, neutral, tol).is_some() {
                slot[k] = true;
            }
        }
    }
    (0..n).map(|i| (bsup[i] && bsup[i + 1], ysup[i] && ysup[i + 1])).collect()
}

/// Confidence multiplier for a residue's two-ladder support state, calibrated to
/// the empirical accuracy of residues in each bucket (see `bench --consensus`):
/// residues confirmed by both ladders are ~3× more likely correct than those
/// confirmed by neither. The peptide's overall confidence scales these so
/// cross-spectrum ranking is preserved.
pub(crate) fn consensus_factor(n_conf: bool, c_conf: bool) -> f64 {
    match (n_conf, c_conf) {
        (true, true) => 1.0,
        (true, false) | (false, true) => CONSENSUS_SINGLE,
        (false, false) => CONSENSUS_NONE,
    }
}

/// Calibrated single-ladder / no-ladder confidence multipliers, fit to per-bucket
/// residue accuracy on the nine-species eval set (`bench --consensus`): both b+y
/// 96.5% (→1.0), single b|y 78.3% (→0.81), neither 25.2% (→0.26). So a residue
/// localized by both ladders is ~4× more likely correct than one by neither.
pub const CONSENSUS_SINGLE: f64 = 0.81;
pub const CONSENSUS_NONE: f64 = 0.26;

/// Public hook for calibration/diagnostics: per-residue `(n_confirmed, c_confirmed)`
/// two-ladder support for a candidate's residue masses, preprocessing the spectrum
/// internally (mirrors what [`sequence_one`] computes for the reported top-1).
pub fn residue_consensus_support(spec: &Spectrum, cfg: &EngineConfig, residues: &[f64]) -> Vec<(bool, bool)> {
    let clean = preprocess(spec, &cfg.alphabet, &cfg.prep);
    let total = cfg.model.total_residue_mass(spec.precursor_neutral_mass());
    residue_ladder_support(&clean.peaks, residues, &cfg.model, total, cfg.scoring.tolerance)
}

/// Calibrated confidence in [0,1] from ion-series coverage and the score margin
/// over the runner-up. Coverage (matched/total theoretical ions) is the bounded
/// quality signal; the margin sharpens it when one candidate clearly dominates.
pub(crate) fn rerank_confidence(score: f64, runner_up: Option<f64>, matched: usize, total: usize) -> f64 {
    let coverage = if total > 0 { matched as f64 / total as f64 } else { 0.0 };
    let margin = match runner_up {
        Some(r) if score > 0.0 => ((score - r) / score).clamp(0.0, 1.0),
        Some(_) => 0.0,
        None => 1.0,
    };
    (coverage * (0.5 + 0.5 * margin)).clamp(0.0, 1.0)
}
