//! timsTOF DDA-PASEF: one spectrum per precursor, summed over all its frames and mobility scans.

use rawbridge::bruker::{tdf, LinearMzScale, TdfReader};
use rayon::prelude::*;

use dn_core::{Peak, Spectrum};

/// m/z of a TOF index in one frame.
pub(crate) enum MzScale {
    /// The file's acquisition range only, as `timsrust` converts.
    Linear(LinearMzScale),
    /// The instrument's calibration at the frame's temperature, as the vendor library converts.
    Calibrated(Box<tdf::MzModel>),
}

impl MzScale {
    pub(crate) fn new(reader: &TdfReader, frame: u64, linear: bool) -> tdf::Result<Self> {
        // A run recalibrated after acquisition has no linear scale.
        if let (true, Ok(s)) = (linear, reader.linear_mz_scale()) { return Ok(Self::Linear(s)); }
        reader.mz_model(frame).map(|m| Self::Calibrated(Box::new(m)))
    }
    pub(crate) fn mz(&self, tof: f64) -> tdf::Result<f64> {
        match self { Self::Linear(s) => Ok(s.mz(tof)), Self::Calibrated(m) => m.mz(tof) }
    }
    pub(crate) fn tof(&self, mz: f64) -> tdf::Result<f64> {
        match self { Self::Linear(s) => Ok(s.tof_index(mz)), Self::Calibrated(m) => m.tof_index(mz) }
    }
}

/// The linear scale is the default: on two labelled runs the calibration did not raise accuracy
/// (48.92 against 48.99%). `FENOVO_TIMS_MZ=calibrated` selects the calibration.
pub(crate) fn linear() -> bool { std::env::var("FENOVO_TIMS_MZ").map_or(true, |v| v != "calibrated") }

/// Spectra in precursor order; the id is the precursor's position, `index=N`.
pub(crate) fn read_dda(reader: &TdfReader) -> tdf::Result<Vec<Spectrum>> {
    let linear = linear();
    let precursors = reader.precursors()?;
    let mut at: Vec<(u64, usize)> = precursors.iter().enumerate().map(|(i, p)| (p.id, i)).collect();
    at.sort_unstable();
    let mut windows = reader.pasef_frame_msms_info()?;
    windows.sort_by_key(|w| w.frame);
    let frames: Vec<&[tdf::PasefFrameMsMsInfo]> = windows.chunk_by(|a, b| a.frame == b.frame).collect();

    // Peaks of each precursor from each frame, reading every frame once.
    type Peaks = Vec<(u32, u32)>; // (TOF index, intensity)
    type Part = (usize, u64, Peaks);
    let parts: Vec<Vec<Part>> = frames.par_iter().map(|ws| {
        let f = reader.read_frame(ws[0].frame)?;
        Ok(ws.iter().filter_map(|w| {
            let i = at[at.binary_search_by_key(&w.precursor?, |x| x.0).ok()?].1;
            let scan = |s: u32| f.scan_offsets[(s as usize).min(f.scan_count())];
            let r = scan(w.scan_num_begin)..scan(w.scan_num_end).max(scan(w.scan_num_begin));
            Some((i, f.id, f.tof_indices[r.clone()].iter().copied().zip(f.intensities[r].iter().copied()).collect()))
        }).collect())
    }).collect::<tdf::Result<_>>()?;
    let mut by: Vec<Vec<(u64, Peaks)>> = vec![Vec::new(); precursors.len()];
    for (i, frame, peaks) in parts.into_iter().flatten() {
        if !peaks.is_empty() { by[i].push((frame, peaks)); }
    }

    by.into_par_iter().zip(&precursors).enumerate().filter(|(_, (b, _))| !b.is_empty()).map(|(i, (b, p))| {
        // A precursor's frames are at most seconds apart, so its first frame's scale holds for all.
        let frame = b[0].0;
        let scale = MzScale::new(reader, frame, linear)?;
        let peaks = centroid(b.into_iter().flat_map(|x| x.1).collect());
        let peaks = peaks.into_iter().map(|(t, n)| Ok(Peak { mz: scale.mz(f64::from(t))?, intensity: n as f32 })).collect::<tdf::Result<Vec<_>>>()?;
        let mz = reader.recalibrated_mz(p.parent.unwrap_or(frame), p.monoisotopic_mz.unwrap_or(p.largest_peak_mz))?;
        let charge = p.charge.and_then(|z| u8::try_from(z).ok()).filter(|z| *z > 0).unwrap_or(2);
        Ok(Spectrum::new(format!("index={i}"), mz, charge, peaks))
    }).collect()
}

/// Sum equal TOF indices, add each peak's direct neighbours, keep the local maxima.
fn centroid(mut raw: Vec<(u32, u32)>) -> Vec<(u32, u64)> {
    raw.sort_unstable_by_key(|x| x.0);
    let sums: Vec<(u32, u64)> = raw.chunk_by(|a, b| a.0 == b.0).map(|c| (c[0].0, c.iter().map(|x| u64::from(x.1)).sum())).collect();
    let near = |i: usize, j: usize| sums[j].0 - sums[i].0 == 1;
    let n = sums.len();
    let smooth: Vec<u64> = (0..n).map(|i| {
        sums[i].1 + if i > 0 && near(i - 1, i) { sums[i - 1].1 } else { 0 } + if i + 1 < n && near(i, i + 1) { sums[i + 1].1 } else { 0 }
    }).collect();
    // On a tie the lower index stays.
    (0..n).filter(|&i| !(i > 0 && near(i - 1, i) && smooth[i - 1] >= smooth[i]) && !(i + 1 < n && near(i, i + 1) && smooth[i] < smooth[i + 1]))
        .map(|i| (sums[i].0, smooth[i])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn centroid_sums_scans_and_keeps_local_maxima() {
        // 10 seen in two scans, neighbours 9 and 11 join it, 20 stands alone, 30/31 tie
        let c = centroid(vec![(10, 5), (9, 1), (11, 2), (10, 4), (20, 7), (31, 3), (30, 3)]);
        assert_eq!(c, vec![(10, 12), (20, 7), (30, 6)]);
    }
}
