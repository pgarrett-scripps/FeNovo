//! Native Bruker timsTOF reading via `timsrust` (the reader Sage uses). Compiled
//! only with the `bruker` feature. Reads a `.d` folder (TDF) or miniTDF dataset
//! and yields MS2 spectra as our [`Spectrum`] type — no vendor conversion needed.

use std::path::Path;

use dn_core::{Peak, Spectrum};
use timsrust::readers::SpectrumReader;

/// Read all MS2 (DDA) spectra from a Bruker `.d` / TDF dataset.
pub fn read_bruker(path: impl AsRef<Path>) -> Result<Vec<Spectrum>, String> {
    let path = path.as_ref();
    let reader = SpectrumReader::build()
        .with_path(path)
        .finalize()
        .map_err(|e| format!("opening Bruker dataset {}: {e}", path.display()))?;

    let mut out = Vec::with_capacity(reader.len());
    for index in 0..reader.len() {
        let s = match reader.get(index) {
            Ok(s) => s,
            Err(_) => continue,
        };
        if s.mz_values.is_empty() {
            continue;
        }
        let (precursor_mz, charge) = match &s.precursor {
            Some(p) => (p.mz, p.charge.unwrap_or(2) as u8),
            None => (0.0, 2),
        };
        let peaks: Vec<Peak> = s
            .mz_values
            .iter()
            .zip(s.intensities.iter())
            .map(|(&mz, &it)| Peak { mz, intensity: it as f32 })
            .collect();
        let id = format!("index={}", s.index);
        out.push(Spectrum::new(id, precursor_mz, charge, peaks));
    }
    Ok(out)
}
