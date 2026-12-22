//! Spectrum and peak types shared across the pipeline.

use crate::mass::{mz_to_neutral, WATER};

/// A fragment peak after deisotoping + charge resolution: a single monoisotopic
/// *neutral* mass (decharged), its intensity, and the charge it was observed at.
/// Working in neutral-mass space means each real ion contributes exactly one
/// peak, regardless of the charge it happened to carry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeutralPeak {
    /// Monoisotopic neutral fragment mass (Da).
    pub neutral_mass: f64,
    pub intensity: f32,
    /// Charge the peak was observed at (1 if assumed).
    pub charge: u8,
}

/// A preprocessed spectrum in neutral-mass space, ready for graph construction.
#[derive(Debug, Clone)]
pub struct ProcessedSpectrum {
    pub id: String,
    pub precursor_neutral_mass: f64,
    pub precursor_charge: u8,
    /// Decharged fragment peaks, ascending by neutral mass.
    pub peaks: Vec<NeutralPeak>,
    pub ground_truth: Option<String>,
}

impl ProcessedSpectrum {
    /// Highest peak intensity (for normalization). Returns 1.0 if empty.
    pub fn max_intensity(&self) -> f32 {
        self.peaks.iter().map(|p| p.intensity).fold(0.0f32, f32::max).max(1.0)
    }
}

/// A single mass-spectral peak.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Peak {
    pub mz: f64,
    pub intensity: f32,
}

/// A tandem (MS/MS) spectrum ready for sequencing.
#[derive(Debug, Clone)]
pub struct Spectrum {
    /// Identifier (scan id / title), for reporting.
    pub id: String,
    /// Precursor m/z as acquired.
    pub precursor_mz: f64,
    /// Precursor charge (1+ if unknown).
    pub precursor_charge: u8,
    /// Fragment peaks, ascending by m/z (invariant maintained by constructors).
    pub peaks: Vec<Peak>,
    /// Ground-truth peptide (e.g. from an MGF `SEQ=` line), if annotated. Used
    /// only for benchmarking; ignored by the search.
    pub ground_truth: Option<String>,
}

impl Spectrum {
    pub fn new(id: impl Into<String>, precursor_mz: f64, precursor_charge: u8, mut peaks: Vec<Peak>) -> Self {
        peaks.sort_by(|a, b| a.mz.partial_cmp(&b.mz).unwrap_or(std::cmp::Ordering::Equal));
        Self {
            id: id.into(),
            precursor_mz,
            precursor_charge: precursor_charge.max(1),
            peaks,
            ground_truth: None,
        }
    }

    /// Attach a ground-truth peptide annotation (builder style).
    pub fn with_ground_truth(mut self, seq: impl Into<String>) -> Self {
        self.ground_truth = Some(seq.into());
        self
    }

    /// Neutral (uncharged) precursor mass.
    #[inline]
    pub fn precursor_neutral_mass(&self) -> f64 {
        mz_to_neutral(self.precursor_mz, self.precursor_charge)
    }

    /// Total residue mass of the peptide = neutral precursor mass minus one
    /// water. This is the coordinate of the C-terminal sentinel node.
    #[inline]
    pub fn total_residue_mass(&self) -> f64 {
        self.precursor_neutral_mass() - WATER
    }

    /// Highest peak intensity (for normalization). Returns 1.0 if empty.
    pub fn max_intensity(&self) -> f32 {
        self.peaks.iter().map(|p| p.intensity).fold(0.0f32, f32::max).max(1.0)
    }
}
