//! peak-matching primitives shared by scoring and features

use super::*;

/// Index of the most intense peak matching `neutral` within `tol` (or None).
pub(crate) fn best_match_idx(peaks: &[dn_core::NeutralPeak], neutral: f64, tol: dn_core::Tolerance) -> Option<usize> {
    let w = tol.window(neutral);
    let lo = peaks.partition_point(|p| p.neutral_mass < neutral - w);
    let mut best: Option<(usize, f32)> = None;
    let mut i = lo;
    while i < peaks.len() && peaks[i].neutral_mass <= neutral + w {
        let v = peaks[i].intensity;
        if best.is_none_or(|(_, bv)| v > bv) {
            best = Some((i, v));
        }
        i += 1;
    }
    best.map(|(idx, _)| idx)
}

/// Full-spectrum match against the RAW m/z peaks (Sage-style): for each
/// theoretical fragment, try each charge 1..=min(precursor,2) and the main ion
/// plus H2O/NH3 neutral losses, matching observed m/z directly. Robust to
/// decharge errors (we never committed a single charge per peak) and richer
/// (losses, multi-charge). Returns the same MatchStats as `spectral_match`.
pub(crate) fn raw_match(
    raw: &[dn_core::Peak],
    residues: &[f64],
    model: &IonModel,
    total: f64,
    precursor_charge: u8,
    tol: dn_core::Tolerance,
    accuracy_ppm: f64,
) -> MatchStats {
    use dn_core::mass::{AMMONIA, PROTON, WATER};
    use dn_core::Terminus;
    let mut st = MatchStats::default();
    if residues.len() < 2 {
        return st;
    }
    let max_z = precursor_charge.clamp(1, 2);
    let max_raw = raw.iter().map(|p| p.intensity).fold(0.0f32, f32::max).max(1.0) as f64;
    // (loss, weight): main ion full weight, neutral losses down-weighted.
    let losses = [(0.0, 1.0), (WATER, 0.3), (AMMONIA, 0.3)];

    let mut prefix = 0.0;
    let mut run = 0usize;
    for r in &residues[..residues.len() - 1] {
        prefix += r;
        let suffix = total - prefix;
        let mut covered = false;
        for s in &model.series {
            st.considered += 1;
            let base_neutral = match s.terminus {
                Terminus::N => prefix + s.offset + model.nterm_mod,
                Terminus::C => suffix + s.offset + model.cterm_mod,
            };
            // Best (intensity, loss-weight, ppm) over losses × charges for this ion.
            let mut best: Option<(f32, f64, f64)> = None;
            for &(loss, lw) in &losses {
                let neutral = base_neutral - loss;
                if neutral <= 0.0 {
                    continue;
                }
                for z in 1..=max_z {
                    let mz = (neutral + z as f64 * PROTON) / z as f64;
                    if let Some((int, obs)) = match_raw(raw, mz, tol) {
                        if best.is_none_or(|(bi, _, _)| int > bi) {
                            let sppm = ((obs - mz) / mz * 1e6).clamp(-1e3, 1e3);
                            best = Some((int, lw, sppm));
                        }
                    }
                }
            }
            if let Some((int, lw, sppm)) = best {
                let norm = (int as f64 / max_raw).max(0.0).sqrt();
                st.weighted += s.weight * lw * (1.0 + norm);
                st.matched += 1;
                covered = true;
                let ppm = sppm.abs();
                st.sum_ppm += ppm;
                st.sum_sppm += sppm;
                st.sum_ppm2 += sppm * sppm;
                if ppm <= accuracy_ppm {
                    st.n_tight += 1;
                }
                match s.terminus {
                    Terminus::N => st.n_nterm += 1,
                    Terminus::C => st.n_cterm += 1,
                }
            }
        }
        if covered {
            run += 1;
            st.longest_run = st.longest_run.max(run);
        } else {
            run = 0;
        }
    }
    st
}

/// Most intense raw peak whose m/z matches `mz` within `tol`; returns its
/// (intensity, observed m/z).
pub(crate) fn match_raw(raw: &[dn_core::Peak], mz: f64, tol: dn_core::Tolerance) -> Option<(f32, f64)> {
    let w = tol.window(mz);
    let lo = raw.partition_point(|p| p.mz < mz - w);
    let mut best: Option<(f32, f64)> = None;
    let mut i = lo;
    while i < raw.len() && raw[i].mz <= mz + w {
        let v = raw[i].intensity;
        if best.is_none_or(|(b, _)| v > b) {
            best = Some((v, raw[i].mz));
        }
        i += 1;
    }
    best
}

/// Most intense observed peak whose neutral mass matches `neutral` within `tol`.
pub(crate) fn best_match(peaks: &[dn_core::NeutralPeak], neutral: f64, tol: dn_core::Tolerance) -> Option<f32> {
    let w = tol.window(neutral);
    let lo = peaks.partition_point(|p| p.neutral_mass < neutral - w);
    let mut best: Option<f32> = None;
    let mut i = lo;
    while i < peaks.len() && peaks[i].neutral_mass <= neutral + w {
        let v = peaks[i].intensity;
        if best.is_none_or(|b| v > b) {
            best = Some(v);
        }
        i += 1;
    }
    best
}
