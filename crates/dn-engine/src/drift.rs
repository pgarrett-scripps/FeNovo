//! Correct a run's precursor m/z drift from its own confident answers. No labels are used.

use dn_core::mass::WATER;

use super::*;

/// Spectra sequenced to fit the drift (evenly spaced through the run).
const SAMPLE: usize = 10_000;
const MIN_CONF: f64 = 0.5;
const MIN_FIT: usize = 50;
const MAX_PPM: f64 = 30.0;

/// Precursor error in ppm as a line in m/z, flat outside the fitted range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Drift { pub slope: f64, pub offset: f64, pub lo: f64, pub hi: f64, pub n: usize }

impl Drift {
    pub fn ppm(&self, mz: f64) -> f64 { self.offset + self.slope * mz.clamp(self.lo, self.hi) }
    pub fn correct(&self, mz: f64) -> f64 { mz / (1.0 + self.ppm(mz) * 1e-6) }
    pub fn apply(&self, spectra: &mut [Spectrum]) {
        for s in spectra { s.precursor_mz = self.correct(s.precursor_mz); }
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

fn line(p: &[(f64, f64)]) -> (f64, f64) {
    let n = p.len() as f64;
    let (mx, my) = (p.iter().map(|x| x.0).sum::<f64>() / n, p.iter().map(|x| x.1).sum::<f64>() / n);
    let xx: f64 = p.iter().map(|x| (x.0 - mx).powi(2)).sum();
    let b = if xx > 0.0 { p.iter().map(|x| (x.0 - mx) * (x.1 - my)).sum::<f64>() / xx } else { 0.0 };
    (b, my - b * mx)
}

/// Fit (m/z, ppm error) points by a line, dropping outliers beyond 2.5 robust deviations.
fn fit(mut p: Vec<(f64, f64)>) -> Option<Drift> {
    p.retain(|x| x.1.abs() < MAX_PPM);
    if p.len() < MIN_FIT { return None; }
    p.sort_by(|a, b| a.0.total_cmp(&b.0));
    let at = |q: f64| p[((p.len() - 1) as f64 * q).round() as usize].0;
    let mut keep = p.clone();
    let mut c = (0.0, 0.0);
    for _ in 0..10 {
        c = line(&keep);
        let r = |x: &(f64, f64)| x.1 - c.0 * x.0 - c.1;
        let mid = median(&mut keep.iter().map(r).collect::<Vec<_>>());
        let all = median(&mut p.iter().map(r).collect::<Vec<_>>());
        let sd = 1.4826 * median(&mut p.iter().map(|x| (r(x) - all).abs()).collect::<Vec<_>>());
        let next: Vec<_> = p.iter().filter(|x| (r(x) - mid).abs() < 2.5 * sd).copied().collect();
        if next.len() < MIN_FIT { break; }
        keep = next;
    }
    Some(Drift { slope: c.0, offset: c.1, lo: at(0.01), hi: at(0.99), n: p.len() })
}

/// The run's precursor drift; None with too few confident answers to fit one.
pub fn precursor_drift(spectra: &[Spectrum], cfg: &EngineConfig) -> Option<Drift> {
    let step = spectra.len().div_ceil(SAMPLE).max(1);
    let sample: Vec<Spectrum> = spectra.iter().step_by(step).cloned().collect();
    let points = sequence_all(&sample, cfg).iter().zip(&sample).filter_map(|(r, s)| {
        let c = r.best().filter(|c| c.confidence > MIN_CONF && c.kind == ResultKind::FullPeptide)?;
        let mass = WATER + residue_mass(&c.peptide, &cfg.alphabet)?;
        Some((s.precursor_mz, (s.precursor_neutral_mass() - mass) / mass * 1e6))
    }).collect();
    fit(points)
}

fn residue_mass(pep: &str, alphabet: &Alphabet) -> Option<f64> {
    let (mut rest, mut mass) = (pep, 0.0);
    while !rest.is_empty() {
        let n = if rest[1..].starts_with('[') { rest.find(']')? + 1 } else { 1 };
        mass += alphabet.residues.iter().find(|r| r.symbol == rest[..n])?.mass;
        rest = &rest[n..];
    }
    Some(mass)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_line_is_recovered_despite_wrong_answers() {
        let p = (0..400).map(|i| {
            let mz = 400.0 + 2.0 * f64::from(i);
            (mz, if i % 10 == 0 { -25.0 } else { 2.0 + 0.01 * mz + 0.2 * f64::from(i % 3 - 1) })
        }).collect();
        let d = fit(p).unwrap();
        assert!((d.ppm(700.0) - 9.0).abs() < 0.1, "{d:?}");
        assert_eq!(d.ppm(5000.0), d.ppm(d.hi));
        let mut s = [Spectrum::new("a", 700.0 * (1.0 + 9e-6), 2, vec![])];
        d.apply(&mut s);
        assert!((s[0].precursor_mz - 700.0).abs() < 1e-4);
        assert!(fit(vec![(500.0, 1.0); 10]).is_none());
    }
}
