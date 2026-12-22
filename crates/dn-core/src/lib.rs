//! `dn-core` — fundamental types for FeNovo: monoisotopic masses, the
//! amino-acid alphabet (with PTMs), the instrument-agnostic ion model, spectra,
//! and mass tolerance. Every other crate builds on these.

pub mod aa;
pub mod enzyme;
pub mod ion;
pub mod mass;
pub mod mods;
pub mod result;
pub mod scoring;
pub mod spectrum;
pub mod synth;
pub mod tolerance;

pub use aa::{Alphabet, Residue, ResidueLabel};
pub use enzyme::{CleavageSide, EnzymeSpec};
pub use ion::{IonModel, IonSeries, Terminus};
pub use mods::{ModConfig, ModSpec, ModTarget};
pub use result::{Candidate, ResultKind, SequencingResult};
pub use scoring::ScoringConfig;
pub use spectrum::{NeutralPeak, Peak, ProcessedSpectrum, Spectrum};
pub use tolerance::Tolerance;
