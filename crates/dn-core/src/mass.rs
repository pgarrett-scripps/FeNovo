//! Fundamental monoisotopic mass constants and helpers.
//!
//! All masses are monoisotopic and expressed in daltons (Da). Fragment-ion
//! conversions work in *residue-sum* space: a node at residue-sum `x` means the
//! summed residue masses of a peptide prefix (from the N-terminus) is `x`.

/// Mass of a proton (charge carrier), Da.
pub const PROTON: f64 = 1.007_276_466_88;
/// Mass of a neutral hydrogen atom, Da.
pub const HYDROGEN: f64 = 1.007_825_031_9;
/// Mass of water (H2O), Da.
pub const WATER: f64 = 18.010_564_684;
/// Mass of ammonia (NH3), Da.
pub const AMMONIA: f64 = 17.026_549_101;
/// Mass of carbon monoxide (CO), Da.
pub const CO: f64 = 27.994_914_619;
/// Spacing between isotope peaks (approx, neutron mass), Da.
pub const ISOTOPE_SPACING: f64 = 1.002_835;

/// Convert an observed m/z at a given charge to the neutral fragment mass.
#[inline]
pub fn mz_to_neutral(mz: f64, charge: u8) -> f64 {
    mz * charge as f64 - charge as f64 * PROTON
}

/// Convert a singly-charged neutral mass back to m/z at a given charge.
#[inline]
pub fn neutral_to_mz(neutral: f64, charge: u8) -> f64 {
    (neutral + charge as f64 * PROTON) / charge as f64
}
