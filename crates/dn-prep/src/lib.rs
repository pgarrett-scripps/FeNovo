//! `dn-prep` — spectrum preprocessing into **neutral-mass space**.
//!
//! Pipeline: drop the precursor region → detect isotope envelopes and read their
//! charge from the isotope spacing → **decharge** every peak to a single
//! monoisotopic neutral mass (each real ion becomes exactly one peak) → resolve
//! ambiguous (single-peak, no envelope) charges by which charge state is best
//! *connected* to already-confident peaks via amino-acid mass gaps → rank-based
//! denoise. The output is a [`ProcessedSpectrum`] the graph builds on directly,
//! so the graph no longer brute-forces charge states.

use dn_core::aa::Alphabet;
use dn_core::mass::{mz_to_neutral, AMMONIA, ISOTOPE_SPACING, PROTON, WATER};
use dn_core::{NeutralPeak, Peak, ProcessedSpectrum, Spectrum, Tolerance};

#[derive(Debug, Clone)]
pub struct PrepConfig {
    /// Keep at most this many peaks per sliding window.
    pub top_peaks_per_window: usize,
    /// Width of the ranking window, Da.
    pub window_size: f64,
    /// Apply sqrt transform to intensities (compresses dynamic range).
    pub sqrt_intensity: bool,
    /// Detect isotope envelopes to read charge (and collapse them). If false,
    /// every peak is assumed singly charged.
    pub deisotope: bool,
    /// Tolerance for isotope / connectivity matching.
    pub tolerance: Tolerance,
    /// Drop fragment peaks at or above the precursor mass.
    pub remove_precursor_region: bool,
    /// Largest fragment charge to consider (capped by precursor charge).
    pub max_fragment_charge: u8,
    /// Collapse neutral-loss satellites: a peak with a more-intense parent at
    /// +H2O or +NH3 (neutral) is a −H2O/−NH3 loss of it; fold its intensity into
    /// the parent and drop it, so it stops creating ghost graph nodes.
    pub collapse_neutral_loss: bool,
}

impl Default for PrepConfig {
    fn default() -> Self {
        Self {
            top_peaks_per_window: 12,
            window_size: 100.0,
            sqrt_intensity: true,
            deisotope: true,
            tolerance: Tolerance::Ppm(20.0),
            remove_precursor_region: true,
            max_fragment_charge: 3,
            collapse_neutral_loss: false,
        }
    }
}

/// A monoisotopic peak after envelope detection: its m/z, intensity, and charge
/// if the envelope revealed one (`None` = single peak, charge unknown).
struct MonoPeak {
    mz: f64,
    intensity: f32,
    charge: Option<u8>,
}

/// Preprocess a spectrum into neutral-mass space.
pub fn preprocess(spec: &Spectrum, alphabet: &Alphabet, cfg: &PrepConfig) -> ProcessedSpectrum {
    let mut peaks = spec.peaks.clone();
    peaks.sort_by(|a, b| a.mz.partial_cmp(&b.mz).unwrap_or(std::cmp::Ordering::Equal));

    if cfg.remove_precursor_region {
        let limit = spec.precursor_neutral_mass() + PROTON;
        peaks.retain(|p| p.mz < limit - 0.5);
    }

    let max_z = cfg.max_fragment_charge.clamp(1, spec.precursor_charge.max(1));

    // 1. Collapse isotope envelopes and read charge where possible.
    let monos = if cfg.deisotope {
        detect_envelopes(&peaks, cfg.tolerance, max_z)
    } else {
        peaks.iter().map(|p| MonoPeak { mz: p.mz, intensity: p.intensity, charge: Some(1) }).collect()
    };

    // 2. Decharge: charge-resolved peaks become neutral anchors immediately;
    //    ambiguous peaks are resolved next by connectivity.
    let aa_masses = aa_mass_table(alphabet);
    let (min_aa, max_aa) = (alphabet.min_mass, alphabet.max_mass);

    let mut neutral: Vec<NeutralPeak> = Vec::with_capacity(monos.len());
    let mut anchors = Anchors::new(&aa_masses, (min_aa, max_aa), cfg.tolerance, monos.len());
    let mut ambiguous: Vec<&MonoPeak> = Vec::new();
    for m in &monos {
        match m.charge {
            Some(z) => {
                let nm = mz_to_neutral(m.mz, z);
                anchors.push(nm);
                neutral.push(NeutralPeak { neutral_mass: nm, intensity: m.intensity, charge: z });
            }
            None => ambiguous.push(m),
        }
    }

    // 3. Resolve ambiguous charges: process strongest first so confident
    //    assignments become anchors for weaker peaks. Pick the charge whose
    //    neutral mass connects to the most anchors via an amino-acid gap.
    ambiguous.sort_by(|a, b| b.intensity.partial_cmp(&a.intensity).unwrap_or(std::cmp::Ordering::Equal));
    for m in ambiguous {
        let mut best: Option<(usize, u8, f64)> = None; // (score, z, neutral)
        for z in 1..=max_z {
            let nm = mz_to_neutral(m.mz, z);
            if nm <= 0.0 {
                continue;
            }
            let score = anchors.connected(nm);
            // Prefer higher connectivity; break ties toward lower charge.
            let better = match best {
                None => true,
                Some((bs, bz, _)) => score > bs || (score == bs && z < bz),
            };
            if better {
                best = Some((score, z, nm));
            }
        }
        let (score, z, nm) = best.unwrap_or((0, 1, mz_to_neutral(m.mz, 1)));
        // If nothing connects, fall back to singly charged.
        let (z, nm) = if score == 0 { (1, mz_to_neutral(m.mz, 1)) } else { (z, nm) };
        anchors.push(nm);
        neutral.push(NeutralPeak { neutral_mass: nm, intensity: m.intensity, charge: z });
    }

    // 4. Intensity transform + rank-based denoise in neutral space.
    if cfg.sqrt_intensity {
        for p in &mut neutral {
            p.intensity = p.intensity.max(0.0).sqrt();
        }
    }
    neutral.sort_by(|a, b| a.neutral_mass.partial_cmp(&b.neutral_mass).unwrap_or(std::cmp::Ordering::Equal));
    if cfg.collapse_neutral_loss {
        neutral = collapse_losses(neutral, cfg.tolerance);
    }
    let neutral = rank_filter(&neutral, cfg.window_size, cfg.top_peaks_per_window);

    ProcessedSpectrum {
        id: spec.id.clone(),
        precursor_neutral_mass: spec.precursor_neutral_mass(),
        precursor_charge: spec.precursor_charge,
        peaks: neutral,
        ground_truth: spec.ground_truth.clone(),
    }
}

/// Walk isotope ladders to find monoisotopic peaks and their charges. A peak is
/// monoisotopic if, for some charge z, peaks exist at +k·(1.00283/z) with
/// non-increasing intensity; those members are consumed. Peaks with no ladder
/// keep `charge = None`.
fn detect_envelopes(peaks: &[Peak], tol: Tolerance, max_z: u8) -> Vec<MonoPeak> {
    let n = peaks.len();
    let mut consumed = vec![false; n];
    let mut out = Vec::new();

    for i in 0..n {
        if consumed[i] {
            continue;
        }
        // Find the charge giving the longest isotope ladder from peak i.
        let mut best_z: Option<u8> = None;
        let mut best_members: Vec<usize> = Vec::new();
        for z in 1..=max_z {
            let members = ladder_members(peaks, &consumed, i, z, tol);
            if members.len() > best_members.len() {
                best_members = members;
                best_z = Some(z);
            }
        }
        for &m in &best_members {
            consumed[m] = true;
        }
        out.push(MonoPeak { mz: peaks[i].mz, intensity: peaks[i].intensity, charge: best_z });
        consumed[i] = true;
    }
    out
}

/// Indices of isotope-ladder members above peak `i` at charge `z`.
fn ladder_members(peaks: &[Peak], consumed: &[bool], i: usize, z: u8, tol: Tolerance) -> Vec<usize> {
    let step = ISOTOPE_SPACING / z as f64;
    let mono_int = peaks[i].intensity;
    let mut members = Vec::new();
    let mut target = peaks[i].mz + step;
    let mut j = i + 1;
    loop {
        while j < peaks.len() && peaks[j].mz < target - tol.window(target) {
            j += 1;
        }
        let mut found = None;
        let mut k = j;
        while k < peaks.len() && peaks[k].mz <= target + tol.window(target) {
            // accept a not-yet-consumed peak no taller than the monoisotopic
            if !consumed[k] && peaks[k].intensity <= mono_int * 1.2 {
                found = Some(k);
                break;
            }
            k += 1;
        }
        match found {
            Some(idx) => {
                members.push(idx);
                target += step;
            }
            None => break,
        }
    }
    members
}

/// Neutral masses placed so far, indexed so that those an amino-acid mass away from a
/// new one are found without reading all of them.
struct Anchors<'a> {
    aa_masses: &'a [f64],
    range: (f64, f64),
    tol: Tolerance,
    /// Lowest and highest mass difference of each group of overlapping residue windows.
    groups: Vec<(f64, f64)>,
    /// First anchor (plus 1) of each hashed mass bin, and the next one in the same bin.
    head: Vec<u32>,
    list: Vec<(f64, u32)>,
}

impl<'a> Anchors<'a> {
    const BINS: usize = 1 << 12;
    /// Bins per Da.
    const PER_DA: f64 = 20.0;
    /// Room for rounding at the edges of a group; `matches` decides.
    const SLACK: f64 = 1e-6;

    /// `aa_masses` ascending.
    fn new(aa_masses: &'a [f64], (min_aa, max_aa): (f64, f64), tol: Tolerance, n: usize) -> Self {
        let mut groups: Vec<(f64, f64)> = Vec::with_capacity(aa_masses.len());
        for &m in aa_masses {
            let w = tol.window(m) + Self::SLACK;
            match groups.last_mut() {
                Some(g) if m - w <= g.1 => g.1 = g.1.max(m + w),
                _ => groups.push((m - w, m + w)),
            }
        }
        let range = (min_aa - tol.window(min_aa), max_aa + tol.window(max_aa));
        Self { aa_masses, range, tol, groups, head: vec![0; Self::BINS], list: Vec::with_capacity(n) }
    }
    fn bin(mass: f64) -> i64 {
        (mass * Self::PER_DA).floor() as i64
    }
    fn push(&mut self, mass: f64) {
        let head = &mut self.head[Self::bin(mass) as usize % Self::BINS];
        self.list.push((mass, *head));
        *head = self.list.len() as u32;
    }
    /// Is this mass difference that of a residue?
    fn matches(&self, d: f64) -> bool {
        d >= self.range.0 && d <= self.range.1 && self.aa_masses.iter().any(|&aa| (d - aa).abs() <= self.tol.window(aa))
    }
    /// Number of anchors that sit an amino-acid mass away from `neutral` (within
    /// tolerance) — a proxy for "how well this neutral mass fits the sequence graph".
    fn connected(&self, neutral: f64) -> usize {
        let mut count = 0;
        // the groups do not overlap, so no anchor is counted twice
        for &(near, far) in &self.groups {
            for (lo, hi) in [(neutral - far, neutral - near), (neutral + near, neutral + far)] {
                for b in Self::bin(lo)..=Self::bin(hi) {
                    let mut k = self.head[b as usize % Self::BINS];
                    while k != 0 {
                        let (a, next) = self.list[k as usize - 1];
                        // a hashed bin also holds other masses
                        if Self::bin(a) == b && a >= lo && a <= hi && self.matches((neutral - a).abs()) {
                            count += 1;
                        }
                        k = next;
                    }
                }
            }
        }
        count
    }
}

fn aa_mass_table(alphabet: &Alphabet) -> Vec<f64> {
    let mut v: Vec<f64> = alphabet.residues.iter().map(|r| r.mass).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
    v
}

/// Collapse neutral-loss satellites: a peak with a more-intense "parent" at
/// +H2O or +NH3 (neutral) is a −H2O/−NH3 loss of that parent. Fold its intensity
/// into the parent and drop it, so it no longer creates ghost graph nodes (a loss
/// peak interpreted as b/y/a lands at a wrong prefix). Peaks are sorted ascending
/// by neutral mass. The loss evidence survives via the parent + the node model's
/// loss features (which probe the loss m/z relative to each node).
fn collapse_losses(mut peaks: Vec<NeutralPeak>, tol: Tolerance) -> Vec<NeutralPeak> {
    let n = peaks.len();
    if n < 2 {
        return peaks;
    }
    let masses: Vec<f64> = peaks.iter().map(|p| p.neutral_mass).collect();
    let mut drop = vec![false; n];
    let mut add = vec![0.0f32; n];
    for i in 0..n {
        for loss in [WATER, AMMONIA] {
            let target = masses[i] + loss;
            let w = tol.window(target);
            let lo = masses.partition_point(|&m| m < target - w);
            let mut j = lo;
            let mut best: Option<usize> = None;
            while j < n && masses[j] <= target + w {
                if peaks[j].intensity >= peaks[i].intensity
                    && best.is_none_or(|b| peaks[j].intensity > peaks[b].intensity)
                {
                    best = Some(j);
                }
                j += 1;
            }
            if let Some(p) = best {
                drop[i] = true;
                add[p] += peaks[i].intensity;
                break;
            }
        }
    }
    for (pk, a) in peaks.iter_mut().zip(&add) {
        pk.intensity += *a;
    }
    peaks.into_iter().zip(drop).filter_map(|(p, d)| if d { None } else { Some(p) }).collect()
}

/// Keep only the top-N most intense peaks within each window of `window` Da.
fn rank_filter(peaks: &[NeutralPeak], window: f64, top_n: usize) -> Vec<NeutralPeak> {
    if peaks.is_empty() {
        return Vec::new();
    }
    let mut keep = vec![false; peaks.len()];
    let mut start = 0usize;
    while start < peaks.len() {
        let win_hi = peaks[start].neutral_mass + window;
        let mut end = start;
        while end < peaks.len() && peaks[end].neutral_mass < win_hi {
            end += 1;
        }
        let mut idx: Vec<usize> = (start..end).collect();
        idx.sort_by(|&a, &b| {
            peaks[b].intensity.partial_cmp(&peaks[a].intensity).unwrap_or(std::cmp::Ordering::Equal)
        });
        for &i in idx.iter().take(top_n) {
            keep[i] = true;
        }
        start = end;
    }
    peaks.iter().zip(keep).filter_map(|(p, k)| if k { Some(*p) } else { None }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_anchors_give_the_same_counts_as_reading_all_of_them() {
        // K and Q overlap at the widest tolerance and are apart at the others
        let aa = [57.02146, 71.03711, 113.08406, 115.02694, 128.05858, 128.09496, 147.0354, 186.07931];
        let mut seed = 7u64;
        let mut next = |n: u64| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed % n };
        let mut found = 0;
        for tol in [Tolerance::Ppm(20.0), Tolerance::Ppm(45.0), Tolerance::Ppm(400.0), Tolerance::Da(0.5)] {
            let mut index = Anchors::new(&aa, (aa[0], aa[7]), tol, 0);
            let mut all: Vec<f64> = Vec::new();
            for _ in 0..1500 {
                // residue steps from an earlier anchor, some exactly on a window's edge
                let step = aa[next(8) as usize] + [0.0, 1.0, -1.0, 0.7, 1.3][next(5) as usize] * tol.window(aa[next(8) as usize]);
                let m = match all.len() {
                    0 => 500.0,
                    n if next(2) == 0 => (all[next(n as u64) as usize] + if next(2) == 0 { step } else { -step }).abs(),
                    _ => next(3_000_000) as f64 / 1000.0,
                };
                let slow = all.iter().filter(|a| index.matches((m - **a).abs())).count();
                assert_eq!(index.connected(m), slow, "{m} {tol:?}");
                found += slow;
                index.push(m);
                all.push(m);
            }
        }
        assert!(found > 1000);
    }
}
