//! Instrument-agnostic ion model.
//!
//! Rather than hard-coding b/y ions, fragment series are declared as data: a
//! terminus and a *neutral offset* relating the fragment's neutral mass to the
//! residue-sum it implies. Presets (HCD/ETD/EThcD) are just bundled `IonModel`s.
//!
//! The model also carries fixed N-/C-terminal modification shifts (e.g. a TMT
//! label on the N-terminus), which move fragment masses in residue-sum space.

use crate::mass::{mz_to_neutral, AMMONIA, CO, HYDROGEN, WATER};

/// Which terminus a fragment series is anchored to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Terminus {
    /// N-terminal series (a, b, c): residue-sum measured from the N-terminus.
    N,
    /// C-terminal series (x, y, z): residue-sum measured from the C-terminus.
    C,
}

/// One fragment-ion series.
///
/// For a fragment of this series, `neutral_mass = residue_sum + offset`, where
/// `residue_sum` is the summed residue masses of the prefix (N) or suffix (C),
/// excluding terminal modifications (handled by [`IonModel`]).
#[derive(Debug, Clone)]
pub struct IonSeries {
    pub name: &'static str,
    pub terminus: Terminus,
    pub offset: f64,
    /// Relative weight of this series' evidence in scoring (priors).
    pub weight: f64,
}

/// A set of fragment series, the fragment charges to consider, and fixed
/// terminal modification shifts.
#[derive(Debug, Clone)]
pub struct IonModel {
    pub series: Vec<IonSeries>,
    /// Fragment charge states to test for each peak (e.g. [1, 2]).
    pub charges: Vec<u8>,
    /// Fixed mass added at the peptide N-terminus (Da).
    pub nterm_mod: f64,
    /// Fixed mass added at the peptide C-terminus (Da).
    pub cterm_mod: f64,
}

// Canonical neutral offsets (residue-sum -> neutral fragment mass).
const OFF_A: f64 = -CO;
const OFF_B: f64 = 0.0;
const OFF_C: f64 = AMMONIA;
const OFF_Y: f64 = WATER;
const OFF_Z: f64 = WATER - AMMONIA; // z (even-electron)
const OFF_Z_RADICAL: f64 = WATER - AMMONIA + HYDROGEN; // z• / z+1

impl IonModel {
    fn series_a() -> IonSeries { IonSeries { name: "a", terminus: Terminus::N, offset: OFF_A, weight: 0.3 } }
    fn series_b() -> IonSeries { IonSeries { name: "b", terminus: Terminus::N, offset: OFF_B, weight: 1.0 } }
    fn series_c() -> IonSeries { IonSeries { name: "c", terminus: Terminus::N, offset: OFF_C, weight: 1.0 } }
    fn series_y() -> IonSeries { IonSeries { name: "y", terminus: Terminus::C, offset: OFF_Y, weight: 1.0 } }
    fn series_z() -> IonSeries { IonSeries { name: "z", terminus: Terminus::C, offset: OFF_Z_RADICAL, weight: 1.0 } }
    #[allow(dead_code)]
    fn series_z_even() -> IonSeries { IonSeries { name: "z", terminus: Terminus::C, offset: OFF_Z, weight: 0.5 } }

    fn with(series: Vec<IonSeries>, charges: Vec<u8>) -> Self {
        IonModel { series, charges, nterm_mod: 0.0, cterm_mod: 0.0 }
    }

    /// HCD/CID preset: b and y dominant, a-ion as weak support.
    pub fn hcd() -> Self {
        Self::with(vec![Self::series_b(), Self::series_y(), Self::series_a()], vec![1, 2])
    }

    // Neutral-loss series (water / ammonia loss off b and y) as weak node sources.
    fn series_b_h2o() -> IonSeries { IonSeries { name: "b-H2O", terminus: Terminus::N, offset: -WATER, weight: 0.2 } }
    fn series_y_h2o() -> IonSeries { IonSeries { name: "y-H2O", terminus: Terminus::C, offset: 0.0, weight: 0.2 } }
    fn series_b_nh3() -> IonSeries { IonSeries { name: "b-NH3", terminus: Terminus::N, offset: -AMMONIA, weight: 0.2 } }
    fn series_y_nh3() -> IonSeries { IonSeries { name: "y-NH3", terminus: Terminus::C, offset: WATER - AMMONIA, weight: 0.2 } }

    /// HCD plus neutral-loss (−H2O/−NH3) ions as weak node-creating series, so a
    /// cleavage seen only via a loss satellite still gets a node.
    pub fn hcd_losses() -> Self {
        Self::with(
            vec![
                Self::series_b(),
                Self::series_y(),
                Self::series_a(),
                Self::series_b_h2o(),
                Self::series_y_h2o(),
                Self::series_b_nh3(),
                Self::series_y_nh3(),
            ],
            vec![1, 2],
        )
    }

    /// ETD preset: c and z• ions.
    pub fn etd() -> Self {
        Self::with(vec![Self::series_c(), Self::series_z()], vec![1, 2])
    }

    /// EThcD preset: b/y plus c/z•.
    pub fn ethcd() -> Self {
        Self::with(
            vec![Self::series_b(), Self::series_y(), Self::series_c(), Self::series_z()],
            vec![1, 2],
        )
    }

    /// Instrument-agnostic default: the broad union used when fragmentation is
    /// unknown. Lower precision than a tuned preset but works everywhere.
    pub fn agnostic() -> Self {
        Self::with(
            vec![
                Self::series_b(),
                Self::series_y(),
                Self::series_a(),
                Self::series_c(),
                Self::series_z(),
            ],
            vec![1, 2],
        )
    }

    /// Look up a series by single-letter name (for config); falls back to `b`.
    pub fn series_by_name(name: &str) -> Option<IonSeries> {
        match name {
            "a" => Some(Self::series_a()),
            "b" => Some(Self::series_b()),
            "c" => Some(Self::series_c()),
            "y" => Some(Self::series_y()),
            "z" => Some(Self::series_z()),
            _ => None,
        }
    }

    /// Total residue mass of the peptide implied by a neutral precursor mass:
    /// `precursor − water − terminal mods`.
    #[inline]
    pub fn total_residue_mass(&self, precursor_neutral: f64) -> f64 {
        precursor_neutral - WATER - self.nterm_mod - self.cterm_mod
    }

    /// Map an observed peak (m/z, charge) under `series` to the residue-sum it
    /// implies *from the N-terminus*, given the peptide's total residue mass.
    /// Terminal-mod shifts are removed so the result is in pure residue-sum space.
    #[inline]
    pub fn peak_to_prefix(&self, series: &IonSeries, mz: f64, charge: u8, total_residue_mass: f64) -> f64 {
        self.neutral_to_prefix(series, mz_to_neutral(mz, charge), total_residue_mass)
    }

    /// Map a *neutral* fragment mass under `series` to the N-terminal residue-sum
    /// it implies. Use this when peaks are already decharged to neutral space.
    #[inline]
    pub fn neutral_to_prefix(&self, series: &IonSeries, neutral: f64, total_residue_mass: f64) -> f64 {
        let partial = neutral - series.offset;
        match series.terminus {
            Terminus::N => partial - self.nterm_mod,
            Terminus::C => total_residue_mass - (partial - self.cterm_mod),
        }
    }
}

impl Default for IonModel {
    fn default() -> Self {
        Self::agnostic()
    }
}
