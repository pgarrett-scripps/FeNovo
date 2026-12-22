//! Synthetic spectrum generation — used for tests and demos. Given a peptide and
//! an ion model, emit the theoretical fragment peaks. Not part of the search.

use crate::aa::Alphabet;
use crate::ion::{IonModel, Terminus};
use crate::mass::{neutral_to_mz, PROTON, WATER};
use crate::spectrum::{Peak, Spectrum};

/// Generate a theoretical MS/MS spectrum for `peptide` (unmodified base
/// residues) under `model`, including any fixed terminal-mod shifts.
///
/// Returns `None` if the peptide contains residues outside `alphabet`.
pub fn theoretical_spectrum(
    peptide: &str,
    alphabet: &Alphabet,
    model: &IonModel,
    precursor_charge: u8,
) -> Option<Spectrum> {
    let residues: Option<Vec<f64>> =
        peptide.chars().map(|c| alphabet.base_residue(c).map(|r| r.mass)).collect();
    let residues = residues?;
    let total: f64 = residues.iter().sum();

    let mut peaks = Vec::new();
    let mut prefix = 0.0;
    for r in residues.iter().take(residues.len() - 1) {
        prefix += r;
        let suffix = total - prefix;
        for s in &model.series {
            let neutral = match s.terminus {
                Terminus::N => prefix + model.nterm_mod + s.offset,
                Terminus::C => suffix + model.cterm_mod + s.offset,
            };
            if neutral <= 0.0 {
                continue;
            }
            peaks.push(Peak { mz: neutral_to_mz(neutral, 1), intensity: 1.0 });
        }
    }

    let precursor_neutral = total + WATER + model.nterm_mod + model.cterm_mod;
    let precursor_mz =
        (precursor_neutral + precursor_charge as f64 * PROTON) / precursor_charge as f64;
    Some(Spectrum::new(format!("synth:{peptide}"), precursor_mz, precursor_charge, peaks))
}
