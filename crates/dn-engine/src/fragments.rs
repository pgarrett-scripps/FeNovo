//! Reranker evidence beyond the b/y ladders: internal fragments and immonium ions.
//!
//! Where a stretch has no b/y ion, every order of its residues fits equally well.
//! An internal fragment (cut from the middle of the peptide) weighs a run of
//! consecutive residues, so it can still tell those orders apart.
use dn_core::mass::PROTON;

const TOL_PPM: f64 = 20.0;
const CO: f64 = 27.994_914_6;
const H2O: f64 = 18.010_564_7;
/// Longest internal fragment, in residues.
const MAX_LEN: usize = 6;
/// Candidates whose b/y ions are set aside before looking for internal fragments.
pub(crate) const N_CLAIM: usize = 12;

pub const NAMES: [&str; 8] = [
    "if_sum", "if_frac", "if_hit_rate", "if_per_len", "if_gap_support", // internal fragments
    "imm_found", "imm_foreign", "imm_hit_rate", // immonium ions
];

/// Immonium ions strong enough to be informative: (residue mass, ion m/z).
fn immonium(res: f64) -> f64 {
    res - CO + PROTON
}

/// Observed peaks prepared once per spectrum.
pub(crate) struct FragmentPeaks {
    /// Peaks no leading candidate explains as b or y, as (m/z, sqrt relative intensity).
    free: Vec<(f64, f64)>,
    free_total: f64,
    /// All peaks below the largest immonium ion.
    low: Vec<(f64, f64)>,
}

fn find(peaks: &[(f64, f64)], mz: f64) -> Option<usize> {
    let tol = mz * TOL_PPM * 1e-6;
    let start = peaks.partition_point(|p| p.0 < mz - tol);
    let mut best: Option<usize> = None;
    for (i, p) in peaks.iter().enumerate().skip(start) {
        if p.0 > mz + tol {
            break;
        }
        if best.is_none_or(|b| p.1 > peaks[b].1) {
            best = Some(i);
        }
    }
    best
}

/// b and y m/z values of a residue sequence at charges 1 to z-1 (at least 1).
fn ladder(res: &[f64], z: u8) -> impl Iterator<Item = (usize, f64)> + '_ {
    let total: f64 = res.iter().sum();
    let mut prefix = 0.0;
    res[..res.len().saturating_sub(1)].iter().enumerate().flat_map(move |(i, r)| {
        prefix += r;
        let (b, y) = (prefix, total - prefix + H2O);
        (1..=z.saturating_sub(1).max(1)).flat_map(move |c| {
            let c = f64::from(c);
            [(i, b / c + PROTON), (i, y / c + PROTON)]
        })
    })
}

impl FragmentPeaks {
    pub(crate) fn new(raw: &[dn_core::Peak], leading: &[Vec<f64>], z: u8) -> Self {
        let max = raw.iter().map(|p| p.intensity).fold(0.0f32, f32::max).max(f32::MIN_POSITIVE);
        let mut all: Vec<(f64, f64)> =
            raw.iter().map(|p| (p.mz, f64::from(p.intensity.max(0.0) / max).sqrt())).collect();
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut claimed: Vec<f64> = leading.iter().flat_map(|r| ladder(r, z)).map(|x| x.1).collect();
        claimed.sort_by(f64::total_cmp);
        let low = all.iter().copied().filter(|p| p.0 < 170.0).collect();
        all.retain(|p| {
            let tol = p.0 * TOL_PPM * 1e-6;
            let i = claimed.partition_point(|m| *m < p.0 - tol);
            claimed.get(i).is_none_or(|m| *m > p.0 + tol)
        });
        let free_total = all.iter().map(|p| p.1).sum();
        Self { free: all, free_total, low }
    }

    /// Feature values aligned to [`NAMES`]. `raw` alphabet masses are used to spot
    /// immonium ions of residues the candidate does not contain.
    pub(crate) fn features(&self, raw: &[(f64, f64)], res: &[f64], z: u8, alphabet: &[f64]) -> [f32; 8] {
        let n = res.len();
        if n < 2 {
            return [0.0; 8];
        }
        let (mut hits, mut tried) = (Vec::new(), 0usize);
        // cleavage i lies between residues i and i+1
        let mut endpoint = vec![false; n - 1];
        for start in 1..n.saturating_sub(2) {
            let mut mass = res[start];
            for end in start + 1..(start + MAX_LEN).min(n - 1) {
                mass += res[end];
                for ion in [mass + PROTON, mass + PROTON - CO] {
                    tried += 1;
                    if let Some(i) = find(&self.free, ion) {
                        hits.push(i);
                        endpoint[start - 1] = true;
                        endpoint[end] = true;
                    }
                }
            }
        }
        hits.sort_unstable();
        hits.dedup();
        let sum: f64 = hits.iter().map(|&i| self.free[i].1).sum();
        let mut covered = vec![false; n - 1];
        for (i, mz) in ladder(res, z) {
            covered[i] = covered[i] || find(raw, mz).is_some();
        }
        let gaps = covered.iter().filter(|c| !**c).count();
        let helped = covered.iter().zip(&endpoint).filter(|(c, e)| !**c && **e).count();

        let has = |m: f64| res.iter().any(|r| (r - m).abs() < 0.005);
        let (mut found, mut foreign, mut kinds, mut seen) = (0.0, 0.0, 0usize, 0usize);
        for &m in alphabet {
            let mine = has(m);
            let hit = find(&self.low, immonium(m)).map(|i| self.low[i].1);
            kinds += usize::from(mine);
            match (mine, hit) {
                (true, Some(x)) => {
                    found += x;
                    seen += 1;
                }
                (false, Some(x)) => foreign += x,
                _ => {}
            }
        }
        [
            sum as f32,
            (sum / self.free_total.max(1e-9)) as f32,
            hits.len() as f32 / tried.max(1) as f32,
            (sum / n as f64) as f32,
            if gaps > 0 { helped as f32 / gaps as f32 } else { 1.0 },
            found as f32,
            foreign as f32,
            seen as f32 / kinds.max(1) as f32,
        ]
    }
}

/// Raw peaks as sorted (m/z, intensity) pairs for ladder coverage look-ups.
pub(crate) fn pairs(raw: &[dn_core::Peak]) -> Vec<(f64, f64)> {
    let mut v: Vec<(f64, f64)> = raw.iter().map(|p| (p.mz, f64::from(p.intensity))).collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    const G: f64 = 57.021_464;
    const A: f64 = 71.037_114;
    const S: f64 = 87.032_028;
    const R: f64 = 156.101_111;
    const Y: f64 = 163.063_329;

    fn peak(mz: f64) -> dn_core::Peak {
        dn_core::Peak { mz, intensity: 100.0 }
    }

    #[test]
    fn internal_fragment_separates_two_orders_of_a_gap() {
        // G R A S G and G S R A G weigh the same; an internal ion of A+S supports only the first.
        let (a, b) = (vec![G, R, A, S, G], vec![G, S, R, A, G]);
        let raw = [peak(A + S + PROTON)];
        let f = FragmentPeaks::new(&raw, &[a.clone(), b.clone()], 2);
        let p = pairs(&raw);
        assert!(f.features(&p, &a, 2, &[])[0] > 0.0);
        assert_eq!(f.features(&p, &b, 2, &[])[0], 0.0);
    }

    #[test]
    fn peaks_claimed_by_b_or_y_ions_are_not_counted_as_internal() {
        let a = vec![A, S, G, A, S, G];
        let raw = [peak(A + S + PROTON)]; // b2, and also the internal fragment AS
        let f = FragmentPeaks::new(&raw, std::slice::from_ref(&a), 2);
        assert_eq!(f.features(&pairs(&raw), &a, 2, &[])[0], 0.0);
    }

    #[test]
    fn immonium_ions_count_for_or_against() {
        let raw = [peak(136.0757)];
        let f = FragmentPeaks::new(&raw, &[], 2);
        let p = pairs(&raw);
        let with = f.features(&p, &[G, Y, G], 2, &[G, Y]);
        let without = f.features(&p, &[G, S, G], 2, &[G, Y]);
        assert!(with[5] > 0.0 && with[6] == 0.0);
        assert!(without[5] == 0.0 && without[6] > 0.0);
    }
}
