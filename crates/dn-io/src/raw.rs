//! Instrument files through `rawbridge`: Thermo `.raw`, Bruker `.d` and mzML, detected by
//! content. MS2 spectra only.

use std::path::Path;

use dn_core::{Peak, Spectrum};
use rawbridge::bruker::AcquisitionType;
use rawbridge::{Format, Run, Settings};
use rayon::prelude::*;

/// Charge assumed when the file has none.
const DEFAULT_CHARGE: u8 = 2;

/// Read all MS2 spectra of an instrument file.
pub fn read_raw(path: impl AsRef<Path>) -> Result<Vec<Spectrum>, String> {
    let path = path.as_ref();
    let mut settings = Settings::default();
    settings.thermo.decode_ms1 = false;
    // Centroids profile spectra; Thermo ones come as stored centroids already. Not for mzML, where a
    // spectrum without the centroid term would be taken for profile data and lose its peaks.
    settings.peak_picking.enabled = rawbridge::detect(path).map_err(|e| e.to_string())? != Format::MzML;
    settings.peak_picking.ms_levels = "2-".into();
    let run = rawbridge::open_with(path, &settings).map_err(|e| e.to_string())?;
    if run.format() == Format::BrukerTdf {
        let tdf = run.tdf().map_err(|e| e.to_string())?;
        if tdf.acquisition_type() == AcquisitionType::DdaPasef {
            return crate::tims::read_dda(tdf).map_err(|e| format!("{}: {e}", path.display()));
        }
    }
    read_run(&run)
}

fn read_run(run: &Run) -> Result<Vec<Spectrum>, String> {
    // A batch at a time, so that a run's MS1 peaks are never all in memory.
    const BATCH: usize = 4096;
    let mut out = Vec::new();
    let (mut failed, mut first, mut no_precursor) = (0usize, None, 0usize);
    for start in (0..run.len()).step_by(BATCH) {
        let batch: Vec<_> = (start..(start + BATCH).min(run.len())).into_par_iter().map(|i| {
            let s = run.get(i)?;
            Ok::<_, rawbridge::Error>((s.ms_level == 2).then(|| convert(s)))
        }).collect();
        for r in batch {
            match r {
                Ok(None) => {}
                Ok(Some(Some(s))) => out.push(s),
                Ok(Some(None)) => no_precursor += 1,
                Err(e) => { failed += 1; first.get_or_insert(e.to_string()); }
            }
        }
    }
    if let Some(e) = first {
        if out.is_empty() { return Err(e); }
        eprintln!("{}: {failed} spectra could not be read and are left out; first: {e}", run.path().display());
    }
    if no_precursor > 0 {
        eprintln!("{}: {no_precursor} MS2 spectra have no precursor m/z and are left out", run.path().display());
    }
    Ok(out)
}

/// `None` without a precursor m/z: there is no peptide mass to sequence against.
fn convert(s: rawbridge::Spectrum) -> Option<Spectrum> {
    let p = s.precursors.first()?;
    let mz = p.selected_mz.or(p.isolation_target_mz).filter(|x| *x > 0.0)?;
    let charge = p.charge.and_then(|z| u8::try_from(z).ok()).filter(|z| *z > 0).unwrap_or(DEFAULT_CHARGE);
    let peaks = s.mz.iter().zip(&s.intensity).map(|(&mz, &intensity)| Peak { mz, intensity }).collect();
    Some(Spectrum::new(s.native_id, mz, charge, peaks))
}
