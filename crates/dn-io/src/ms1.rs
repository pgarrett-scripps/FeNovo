//! Check timsTOF precursor masses against MS1. The instrument sometimes picks the wrong
//! isotope peak as monoisotopic; the isotope pattern around it shows a better one.

use std::path::Path;

use rayon::prelude::*;
use rawbridge::bruker::{open_tdf, tdf, Frame, TdfReader};

use crate::tims::{linear, MzScale};

const ISOTOPE: f64 = 1.00335;
const PPM: f64 = 15.0;
/// Isotope positions summed, relative to the vendor's monoisotopic peak: -4..=4.
const LEFT: i32 = 4;
const POSITIONS: usize = 9;
/// Monoisotopic offsets compared, and isotopes per pattern.
const OFFSETS: [i32; 5] = [-3, -2, -1, 0, 1];
const N_ISO: usize = 4;
/// Report a second mass when its pattern score is at most this much below the vendor's.
const MAX_WORSE: f64 = 0.2;

/// The best monoisotopic m/z other than the vendor's, and its pattern score minus the vendor's.
#[derive(Debug, Clone, Copy)]
pub struct SecondMass { pub mz: f64, pub gap: f64 }

struct Precursor { mono: Option<f64>, largest: f64, z: u8, scans: (usize, usize), frame: u64 }

fn precursors(reader: &TdfReader) -> tdf::Result<Vec<Precursor>> {
    let mut scans = std::collections::HashMap::new();
    for w in reader.pasef_frame_msms_info()? {
        let Some(p) = w.precursor else { continue };
        let e = scans.entry(p).or_insert((usize::MAX, 0));
        *e = (e.0.min(w.scan_num_begin as usize), e.1.max(w.scan_num_end as usize));
    }
    reader.precursors()?.into_iter().map(|p| {
        let frame = p.parent.unwrap_or(0);
        let mz = |x| if p.parent.is_none() { Ok(x) } else { reader.recalibrated_mz(frame, x) };
        Ok(Precursor {
            mono: p.monoisotopic_mz.map(mz).transpose()?,
            largest: mz(p.largest_peak_mz)?,
            z: p.charge.and_then(|z| u8::try_from(z).ok()).unwrap_or(2),
            frame,
            scans: scans.get(&p.id).copied().unwrap_or((1, 0)),
        })
    }).collect()
}

/// An MS1 frame and its m/z scale.
struct Ms1 { frame: Frame, scale: MzScale }

impl Ms1 {
    fn mz(&self, tof: f64) -> f64 { self.scale.mz(tof).unwrap_or(f64::NAN) }
    fn tof(&self, mz: f64) -> f64 { self.scale.tof(mz).unwrap_or(f64::NAN) }
}

/// Relative isotope abundances of an average peptide of mass `m`, unit length.
fn averagine(m: f64) -> [f64; N_ISO] {
    const ELEMENTS: [(&[f64], f64); 5] = [
        (&[0.9893, 0.0107], 4.9384), (&[0.999885, 0.000115], 7.7583), (&[0.99636, 0.00364], 1.3577),
        (&[0.99757, 0.00038, 0.00205], 1.4773), (&[0.9499, 0.0075, 0.0425, 0.0, 0.0001], 0.0417),
    ];
    const L: usize = 16;
    let k = m / 111.1254;
    let turn = std::f64::consts::TAU / L as f64;
    // product of the elements' spectra to the power of their atom counts, as (log length, angle)
    let f: Vec<(f64, f64)> = (0..L).map(|w| ELEMENTS.iter().fold((0.0, 0.0), |a, (iso, n)| {
        let (re, im) = iso.iter().enumerate().fold((0.0, 0.0), |s, (j, p)| {
            let t = turn * ((w * j) % L) as f64;
            (s.0 + p * t.cos(), s.1 - p * t.sin())
        });
        (a.0 + 0.5 * (re * re + im * im).ln() * n * k, a.1 + im.atan2(re) * n * k)
    })).collect();
    let mut a: [f64; N_ISO] = std::array::from_fn(|j| f.iter().enumerate().map(|(w, (r, t))| r.exp() * (t + turn * ((w * j) % L) as f64).cos()).sum::<f64>().abs());
    let n = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    for x in &mut a { *x /= n; }
    a
}

/// m/z of a TOF index: the reader's conversion corrected by the vendor's precursor m/z values.
struct Calibration { knots: Vec<(f64, f64)>, frames: Vec<f64> }

impl Calibration {
    /// Error of the reader's conversion in ppm at `mz` in MS1 frame number `k`.
    fn ppm(&self, mz: f64, k: usize) -> f64 {
        let i = self.knots.partition_point(|x| x.0 < mz);
        let at = |i: usize| self.knots[i];
        let e = match i {
            0 => self.knots.first().map_or(0.0, |x| x.1),
            i if i == self.knots.len() => at(i - 1).1,
            i => { let (a, b) = (at(i - 1), at(i)); a.1 + (b.1 - a.1) * (mz - a.0) / (b.0 - a.0) }
        };
        e + self.frames.get(k).copied().unwrap_or(0.0)
    }
    /// `hits`: (m/z, frame number, ppm error of the reader).
    fn fit(mut hits: Vec<(f64, usize, f64)>, n_frames: usize) -> Self {
        let mut c = Calibration { knots: Vec::new(), frames: Vec::new() };
        if hits.len() < 200 { return c; }
        for _ in 0..3 {
            hits.sort_by(|a, b| a.0.total_cmp(&b.0));
            let size = (hits.len() / 40).max(50);
            let frames = std::mem::take(&mut c.frames);
            c.knots = hits.chunks(size).filter(|h| h.len() >= 50).map(|h| {
                (median(h.iter().map(|x| x.0).collect()), median(h.iter().map(|x| x.2 - frames.get(x.1).copied().unwrap_or(0.0)).collect()))
            }).collect();
            hits.sort_by_key(|x| x.1);
            c.frames = (0..n_frames).map(|k| {
                let (mut lo, mut hi) = (hits.partition_point(|x| x.1 + 5 < k), hits.partition_point(|x| x.1 <= k + 5));
                let short = 60usize.saturating_sub(hi - lo);
                lo = lo.saturating_sub(short / 2);
                hi = (hi + short / 2).min(hits.len());
                median(hits[lo..hi].iter().map(|x| x.2 - Calibration { knots: c.knots.clone(), frames: Vec::new() }.ppm(x.0, 0)).collect())
            }).collect();
        }
        c
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() { return 0.0; }
    let k = v.len() / 2;
    *v.select_nth_unstable_by(k, f64::total_cmp).1
}

/// Summed intensity and intensity-weighted TOF index within a TOF range and scan range.
fn sum(f: &Frame, scans: (usize, usize), lo: f64, hi: f64) -> (f64, f64) {
    let (mut s, mut t) = (0.0, 0.0);
    for scan in scans.0..=scans.1.min(f.scan_offsets.len().saturating_sub(2)) {
        let (a, b) = (f.scan_offsets[scan], f.scan_offsets[scan + 1]);
        let tof = &f.tof_indices[a..b];
        let i = tof.partition_point(|x| f64::from(*x) < lo);
        for (x, y) in tof[i..].iter().zip(&f.intensities[a + i..b]).take_while(|x| f64::from(*x.0) <= hi) {
            s += f64::from(*y);
            t += f64::from(*y) * f64::from(*x);
        }
    }
    (s, if s > 0.0 { t / s } else { 0.0 })
}

/// For every precursor of a `.d` folder, in spectrum order: a second monoisotopic m/z
/// where MS1 leaves room for one.
pub fn second_masses(path: impl AsRef<Path>) -> Result<Vec<Option<SecondMass>>, String> {
    let path = path.as_ref();
    let err = |e: &dyn std::fmt::Display| format!("reading MS1 of {}: {e}", path.display());
    let reader = open_tdf(path).map_err(|e| err(&e))?;
    let pre = precursors(&reader).map_err(|e| err(&e))?;
    let ms1: Vec<u64> = reader.frames().filter(|f| f.msms_type == 0).map(|f| f.id).collect();
    // precursors by parent MS1 frame
    let mut by: Vec<Vec<usize>> = vec![Vec::new(); ms1.len()];
    for (i, p) in pre.iter().enumerate() {
        if let Ok(k) = ms1.binary_search(&p.frame) { by[k].push(i); }
    }
    let load = |k: usize| Some(Ms1 { frame: reader.read_frame(ms1[k]).ok()?, scale: MzScale::new(&reader, ms1[k], linear()).ok()? });

    let hits = (0..ms1.len()).into_par_iter().flat_map_iter(|k| {
        let f = if by[k].is_empty() { None } else { load(k) };
        f.map(|f| by[k].iter().filter_map(|&i| {
            let p = &pre[i];
            // strongest 6 ppm slice within 60 ppm, then its centre
            let slice = |c: f64, w: f64| sum(&f.frame, p.scans, f.tof(p.largest * (1.0 + (c - w) * 1e-6)), f.tof(p.largest * (1.0 + (c + w) * 1e-6)));
            let best = (-20..=20).map(|c| f64::from(c) * 3.0).max_by(|a, b| slice(*a, 3.0).0.total_cmp(&slice(*b, 3.0).0))?;
            let (s, t) = slice(best, 8.0);
            (s > 0.0).then(|| (p.largest, k, (f.mz(t) / p.largest - 1.0) * 1e6))
        }).collect::<Vec<_>>()).unwrap_or_default()
    }).collect();
    let cal = Calibration::fit(hits, ms1.len());

    const CHUNK: usize = 16;
    let found: Vec<(usize, SecondMass)> = (0..ms1.len().div_ceil(CHUNK)).into_par_iter().flat_map_iter(|c| {
        let (a, b) = (c * CHUNK, ((c + 1) * CHUNK).min(ms1.len()));
        let first = a.saturating_sub(1);
        let frames: Vec<Option<Ms1>> = (first..(b + 1).min(ms1.len())).map(load).collect();
        let mut out = Vec::new();
        for (k, ids) in by.iter().enumerate().take(b).skip(a) {
            for &i in ids {
                let p = &pre[i];
                let near = (k.saturating_sub(1)..=(k + 1).min(ms1.len() - 1)).filter_map(|q| Some((q, frames.get(q - first)?.as_ref()?)));
                if let Some(s) = second_mass(p, near.collect(), &cal) { out.push((i, s)); }
            }
        }
        out
    }).collect();
    let mut out = vec![None; pre.len()];
    for (i, s) in found { out[i] = Some(s); }
    Ok(out)
}

fn second_mass(p: &Precursor, frames: Vec<(usize, &Ms1)>, cal: &Calibration) -> Option<SecondMass> {
    let mono = p.mono.unwrap_or(p.largest);
    let z = f64::from(p.z.clamp(1, 5));
    let real_z = f64::from(p.z.max(1));
    let mut int = [0.0; POSITIONS];
    let mut err = [0.0; POSITIONS];
    for (q, f) in frames {
        for j in 0..POSITIONS {
            let t = mono + f64::from(j as i32 - LEFT) * ISOTOPE / z;
            let raw = t * (1.0 + cal.ppm(t, q) * 1e-6); // where the reader's conversion puts it
            let (s, c) = sum(&f.frame, p.scans, f.tof(raw * (1.0 - PPM * 1e-6)), f.tof(raw * (1.0 + PPM * 1e-6)));
            int[j] += s;
            if s > 0.0 { err[j] += s * (f.mz(c) / raw - 1.0) * 1e6; }
        }
    }
    let score = |o: i32| {
        let a = averagine((mono - 1.00728) * real_z + f64::from(o) * ISOTOPE);
        let at = (LEFT + o) as usize;
        let r = &int[at..at + N_ISO];
        let dot: f64 = a.iter().zip(r).map(|(a, r)| a * r).sum();
        let before = if at > 0 { int[at - 1] } else { 0.0 };
        dot * dot / (r.iter().map(|x| x * x).sum::<f64>() + before * before).max(1e-9)
    };
    let (o, s) = OFFSETS.iter().filter(|o| **o != 0).map(|&o| (o, score(o))).fold((0, -1.0), |a, b| if b.1 > a.1 { b } else { a });
    let gap = s - score(0);
    let at = (LEFT + o) as usize;
    let e = if int[at] > 0.0 { err[at] / int[at] } else { 0.0 };
    (gap > -MAX_WORSE).then(|| SecondMass { mz: (mono + f64::from(o) * ISOTOPE / real_z) * (1.0 + e * 1e-6), gap })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn averagine_shifts_to_heavier_isotopes_with_mass() {
        let (a, b) = (averagine(800.0), averagine(3000.0));
        assert!(a[0] > a[1] && a[1] > a[2]);
        assert!(b[1] > b[0]);
        assert!((a.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-9);
    }
    #[test]
    fn calibration_follows_mz_and_time() {
        let hits = (0..4000).map(|i| { let mz = 400.0 + (i % 100) as f64 * 8.0; let k = i / 40; (mz, k, 5.0 + mz / 200.0 + k as f64 * 0.05) }).collect();
        let c = Calibration::fit(hits, 100);
        assert!((c.ppm(800.0, 50) - 11.5).abs() < 0.3, "{}", c.ppm(800.0, 50));
    }
}
