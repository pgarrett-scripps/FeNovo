//! Choose between two precursor masses by how well each one can be sequenced.

use super::*;
use crate::exchange::score_with;

/// Weight of the MS1 pattern score, and the total advantage a second mass needs.
const GAP_WEIGHT: f64 = 4.0;
const NEEDED: f64 = 0.3;

/// Replace a spectrum's precursor m/z by its `second` choice, given as (spectrum index,
/// m/z, MS1 pattern score minus the first choice's), when the evidence favours it.
/// Returns how many were replaced. Needs the whole-path model and a trained reranker.
pub fn choose_masses(spectra: &mut [Spectrum], second: &[(usize, f64, f64)], cfg: &EngineConfig) -> usize {
    let top = |s: &Spectrum| score_with(s, cfg, None, &[], true).iter().map(|c| c.score).reduce(f64::max);
    let take: Vec<(usize, f64)> = second.par_iter().filter_map(|&(i, mz, gap)| {
        let mut other = spectra[i].clone();
        other.precursor_mz = mz;
        let new = top(&other)?;
        let old = top(&spectra[i]).unwrap_or(-9.0);
        (new - old + GAP_WEIGHT * gap > NEEDED).then_some((i, mz))
    }).collect();
    for &(i, mz) in &take { spectra[i].precursor_mz = mz; }
    take.len()
}
