//! candidate feature extraction and the rerank score

use super::*;

/// Internal-fragment peaks, all peaks as (m/z, intensity), and the residue masses.
type FragmentEvidence = (crate::fragments::FragmentPeaks, Vec<(f64, f64)>, Vec<f64>);

/// Reusable work for ONE processed spectrum. Keep it through both reranking and
/// refinement; never reuse it for a different spectrum or precursor charge.
#[derive(Default)]
pub(crate) struct CandidateCache<'a> {
    pub(crate) group: Option<crate::group::Group<'a>>,
    pub(crate) intensities: dn_graph::IntMap<f64>,
    pub(crate) top_peaks: Option<Vec<usize>>,
    pub(crate) fragments: Option<FragmentEvidence>,
}

impl CandidateCache<'_> {
    /// Prepare the internal-fragment and immonium evidence. `leading`: the search's
    /// candidates, best first.
    pub(crate) fn prepare_fragments(&mut self, cfg: &EngineConfig, spec: &Spectrum, leading: &[Path]) {
        if cfg.fragment_features == 0 {
            return;
        }
        let lead: Vec<Vec<f64>> = leading
            .iter()
            .take(crate::fragments::N_CLAIM)
            .map(|p| p.edges.iter().flat_map(|e| e.residues.iter().map(|r| r.mass)).collect())
            .collect();
        let mut masses: Vec<f64> = cfg.alphabet.residues.iter().map(|r| r.mass).collect();
        masses.sort_by(f64::total_cmp);
        masses.dedup_by(|a, b| (*a - *b).abs() < 0.005);
        self.fragments = Some((
            crate::fragments::FragmentPeaks::new(&spec.peaks, &lead, spec.precursor_charge),
            crate::fragments::pairs(&spec.peaks),
            masses,
        ));
    }
}

/// Statistics from matching a candidate's theoretical fragments against the
/// observed (decharged) peaks under the full ion model.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MatchStats {
    /// Weighted spectral score: Σ series.weight·(1 + intensity) over matches.
    pub(crate) weighted: f64,
    /// Matched N-terminal ions (b/a/c).
    pub(crate) n_nterm: usize,
    /// Matched C-terminal ions (y/z).
    pub(crate) n_cterm: usize,
    /// Total matched ions.
    pub(crate) matched: usize,
    /// Total theoretical ions considered.
    pub(crate) considered: usize,
    /// Longest run of consecutive covered cleavages (a b- or y-ion present).
    pub(crate) longest_run: usize,
    /// Sum of |mass error| (ppm) over matched ions, and count matched within the
    /// instrument's tight accuracy window ([`ScoringConfig::fragment_accuracy_ppm`])
    /// — a true peptide's ions match tightly; a near-miss's coincidental matches
    /// are looser. Absolute ppm is already
    /// the instrument-invariant quantity (true ions match at the analyzer's real
    /// accuracy regardless of how wide the search tolerance is set).
    pub(crate) sum_ppm: f64,
    pub(crate) n_tight: usize,
    /// Sum of squared signed ppm error (for the spread/consistency feature).
    pub(crate) sum_ppm2: f64,
    /// Sum of signed ppm error (for the mean used in the std).
    pub(crate) sum_sppm: f64,
}

impl MatchStats {
    /// The base spectral score (series-weighted), used for ranking and for the
    /// calibrated confidence margin.
    pub(crate) fn linear(&self) -> f64 {
        self.weighted
    }
    /// Mean |mass error| (ppm) over matched ions (0 if none).
    pub(crate) fn mean_ppm(&self) -> f64 {
        if self.matched > 0 {
            self.sum_ppm / self.matched as f64
        } else {
            0.0
        }
    }
    /// Fraction of matched ions within the tight sub-window.
    pub(crate) fn tight_frac(&self) -> f64 {
        if self.matched > 0 {
            self.n_tight as f64 / self.matched as f64
        } else {
            0.0
        }
    }
    /// Std of signed ppm error — true peptides have a *systematic* (consistent)
    /// calibration error; near-misses' coincidental matches scatter.
    pub(crate) fn ppm_std(&self) -> f64 {
        if self.matched < 2 {
            return 0.0;
        }
        let n = self.matched as f64;
        let mean = self.sum_sppm / n;
        (self.sum_ppm2 / n - mean * mean).max(0.0).sqrt()
    }
}

pub(crate) fn spectral_match(
    peaks: &[dn_core::NeutralPeak],
    residues: &[f64],
    model: &IonModel,
    total: f64,
    tol: dn_core::Tolerance,
    accuracy_ppm: f64,
) -> MatchStats {
    use dn_core::Terminus;
    let mut st = MatchStats::default();
    if residues.len() < 2 {
        return st;
    }
    let mut prefix = 0.0;
    let mut run = 0usize;
    for r in &residues[..residues.len() - 1] {
        prefix += r;
        let suffix = total - prefix;
        let mut covered = false;
        for s in &model.series {
            st.considered += 1;
            let neutral = match s.terminus {
                Terminus::N => prefix + s.offset + model.nterm_mod,
                Terminus::C => suffix + s.offset + model.cterm_mod,
            };
            if let Some(idx) = best_match_idx(peaks, neutral, tol) {
                let intensity = peaks[idx].intensity;
                st.weighted += s.weight * (1.0 + intensity as f64);
                st.matched += 1;
                covered = true;
                let sppm = ((peaks[idx].neutral_mass - neutral) / neutral * 1e6).clamp(-1e3, 1e3);
                let ppm = sppm.abs();
                st.sum_ppm += ppm;
                st.sum_sppm += sppm;
                st.sum_ppm2 += sppm * sppm;
                if ppm <= accuracy_ppm {
                    st.n_tight += 1;
                }
                match s.terminus {
                    Terminus::N => st.n_nterm += 1,
                    Terminus::C => st.n_cterm += 1,
                }
            }
        }
        if covered {
            run += 1;
            st.longest_run = st.longest_run.max(run);
        } else {
            run = 0;
        }
    }
    st
}

pub(crate) fn base_of(symbol: &str) -> char {
    symbol.chars().next().unwrap_or('X')
}

/// (terminal-residue-is-a-cleavage-site, internal-missed-cleavages) counts for
/// the digest prior, driven by the configured enzyme. Generalizes the old
/// hard-wired tryptic `(cterm_is_KR, internal_KR_not_before_P)`.
pub(crate) fn cleavage_counts(p: &Path, enzyme: &dn_core::EnzymeSpec) -> (usize, usize) {
    let residues: Vec<char> =
        p.edges.iter().flat_map(|e| e.residues.iter().map(|r| base_of(&r.symbol))).collect();
    enzyme.cleavage_counts(&residues)
}

/// Full rerank score for a candidate path: linear spectral match plus all the
/// configurable terms (bridge penalty, AA prior, hyperscore, consecutive run,
/// tryptic prior). Returns (rank score, match stats) — the stats drive the
/// (decoupled) confidence.
pub(crate) fn rerank_score(
    clean_peaks: &[dn_core::NeutralPeak],
    spec: &Spectrum,
    p: &Path,
    cfg: &EngineConfig,
    total: f64,
) -> (f64, MatchStats) {
    let res: Vec<f64> = p.edges.iter().flat_map(|e| e.residues.iter().map(|r| r.mass)).collect();
    let st = if cfg.raw_rerank {
        raw_match(&spec.peaks, &res, &cfg.model, total, spec.precursor_charge, cfg.scoring.tolerance, cfg.scoring.fragment_accuracy_ppm)
    } else {
        spectral_match(clean_peaks, &res, &cfg.model, total, cfg.scoring.tolerance, cfg.scoring.fragment_accuracy_ppm)
    };
    let (cterm_kr, internal_kr) = cleavage_counts(p, &cfg.scoring.enzyme);
    let tryptic = cfg.tryptic_cterm_bonus * cterm_kr as f64 - cfg.tryptic_internal_penalty * internal_kr as f64;
    let rank = st.linear() + cfg.aa_prior_weight * log_prior_sum(p) + tryptic;
    (rank, st)
}

/// Path-level feature vector for the trained peptide reranker. Built from the
/// spectral-match stats plus path structure and the candidate's standing in the
/// DP k-best list. Computed identically at training and inference time.
pub(crate) fn rerank_feature_vec(
    st: &MatchStats,
    p: &Path,
    dp_rank: usize,
    dp_score: f64,
    best_dp: f64,
    precursor_charge: u8,
    enzyme: &dn_core::EnzymeSpec,
) -> Vec<f32> {
    let len = p.residue_len() as f32;
    let bridges = p.edges.iter().filter(|e| e.bridged).count() as f32;
    let (cterm, internal) = cleavage_counts(p, enzyme);
    let cov = if st.considered > 0 { st.matched as f32 / st.considered as f32 } else { 0.0 };
    let safe_len = len.max(1.0);
    vec![
        st.weighted as f32,
        st.matched as f32,
        st.considered as f32,
        cov,
        st.n_nterm as f32,
        st.n_cterm as f32,
        st.longest_run as f32,
        len,
        bridges,
        log_prior_sum(p) as f32,
        cterm as f32,
        internal as f32,
        dp_score as f32,
        dp_rank as f32,
        (best_dp - dp_score) as f32,
        precursor_charge as f32,
        st.matched as f32 / safe_len,
        st.weighted as f32 / safe_len,
        st.longest_run as f32 / safe_len,
        st.mean_ppm() as f32,
        st.tight_frac() as f32,
        st.ppm_std() as f32,
    ]
}

/// Feature names for the reranker, aligned to [`candidate_feature_vec`]. When an
/// intensity model is active, two predicted-vs-observed correlation features are
/// appended.
pub fn rerank_feature_names(has_intensity: bool) -> Vec<String> {
    let mut names: Vec<String> = [
        "weighted", "matched", "considered", "coverage", "n_nterm", "n_cterm", "longest_run", "len",
        "bridges", "aa_prior", "tryptic_cterm", "tryptic_internal", "dp_score", "dp_rank", "dp_delta",
        "z", "matched_per_len", "weighted_per_len", "run_per_len", "mean_ppm", "tight_frac", "ppm_std",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    names.push("peak_reuse".into());
    names.push("raw_cov".into());
    names.push("raw_weighted_pl".into());
    names.push("raw_matched_pl".into());
    names.push("raw_mean_ppm".into());
    names.push("raw_tight_frac".into());
    names.push("top_explained".into());
    if has_intensity {
        names.push("int_cosine".into());
        names.push("int_pearson".into());
    }
    names
}

/// Names of the reranker inputs taken from related spectra.
pub fn group_feature_names() -> Vec<String> {
    ["mean_score", "min_score", "found", "mean_logit", "sum_score", "relatives", "similarity"].iter().map(|s| format!("group_{s}")).collect()
}

/// Base residue characters spelled by a path (mods stripped to the base AA).
pub(crate) fn path_bases(p: &Path) -> Vec<char> {
    p.edges
        .iter()
        .flat_map(|e| e.residues.iter().map(|r| r.symbol.chars().next().unwrap_or('X')))
        .collect()
}

/// Cosine and Pearson correlation between the fragment-intensity model's
/// predicted b/y intensities and the observed (normalized) intensities for a
/// candidate. This is the local-sequence-aware signal: the true peptide's
/// sequence predicts an intensity pattern that matches the observed spectrum;
/// a near-miss predicts a different pattern that fits worse.
#[allow(clippy::too_many_arguments)]
pub(crate) fn intensity_correlation(
    clean_peaks: &[dn_core::NeutralPeak],
    res: &[f64],
    bases: &[char],
    model: &IonModel,
    total: f64,
    z: u8,
    tol: dn_core::Tolerance,
    im: &GbdtModel,
    cache: &mut dn_graph::IntMap<f64>,
) -> (f32, f32) {
    use dn_core::mass::WATER;
    let l = res.len();
    if l < 2 {
        return (0.0, 0.0);
    }
    let max_int = clean_peaks.iter().map(|p| p.intensity).fold(0.0f32, f32::max).max(1.0) as f64;
    let is_basic = |c: char| c == 'R' || c == 'K' || c == 'H';
    let n_basic_total = bases.iter().filter(|&&c| is_basic(c)).count();
    let mut buf = vec![0.0f32; dn_graph::INTENSITY_N_FEATURES];
    let (mut pred, mut obs): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let mut prefix = 0.0;
    let mut n_basic_pre = 0usize;
    for k in 1..l {
        prefix += res[k - 1];
        if is_basic(bases[k - 1]) {
            n_basic_pre += 1;
        }
        let suffix = total - prefix;
        for is_y in [false, true] {
            // The intensity feature vector is fully determined (given fixed z) by
            // these integers, so memoize predictions on them — near-miss
            // candidates share most cleavages, giving a high cache-hit rate.
            let key = (is_y as u64)
                | ((bases[k - 1] as u64) << 1)
                | ((bases[k] as u64) << 9)
                | ((k as u64) << 17)
                | ((l as u64) << 25)
                | ((n_basic_total as u64) << 33)
                | ((n_basic_pre as u64) << 40);
            // the charge is fixed within a spectrum but not between spectra
            let shared = key | ((z as u64) << 48);
            let p = *cache.entry(key).or_insert_with(|| {
                im.remember(shared, || {
                    intensity_features(bases, k, is_y, z, &mut buf);
                    im.predict_raw(&buf).max(0.0)
                })
            });
            let neutral = if is_y { suffix + WATER + model.cterm_mod } else { prefix + model.nterm_mod };
            let o = best_match(clean_peaks, neutral, tol).map(|i| i as f64 / max_int).unwrap_or(0.0);
            pred.push(p);
            obs.push(o);
        }
    }
    (cosine(&pred, &obs) as f32, pearson(&pred, &obs) as f32)
}

pub(crate) fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    if na > 0.0 && nb > 0.0 {
        dot / (na * nb)
    } else {
        0.0
    }
}

pub(crate) fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    if n < 2.0 {
        return 0.0;
    }
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let mut cov = 0.0;
    let mut va = 0.0;
    let mut vb = 0.0;
    for (x, y) in a.iter().zip(b) {
        cov += (x - ma) * (y - mb);
        va += (x - ma).powi(2);
        vb += (y - mb).powi(2);
    }
    if va > 0.0 && vb > 0.0 {
        cov / (va.sqrt() * vb.sqrt())
    } else {
        0.0
    }
}

/// Build the full candidate feature vector for the reranker (base path features
/// plus, if an intensity model is configured, the two correlation features).
#[allow(clippy::too_many_arguments)]
pub(crate) fn candidate_feature_vec(
    clean_peaks: &[dn_core::NeutralPeak],
    raw_peaks: &[dn_core::Peak],
    st: &MatchStats,
    p: &Path,
    dp_rank: usize,
    dp_score: f64,
    best_dp: f64,
    res: &[f64],
    cfg: &EngineConfig,
    total: f64,
    z: u8,
    cache: &mut CandidateCache<'_>,
) -> Vec<f32> {
    let mut v = rerank_feature_vec(st, p, dp_rank, dp_score, best_dp, z, &cfg.scoring.enzyme);
    // PepNovo-style antisymmetry signal: fraction of this candidate's matched
    // b/y ions that REUSE the same observed peak across different cleavages.
    // A true peptide explains each peak once; a spurious mass-equivalent path
    // fabricates cleavages from coincidental peaks, reusing them.
    v.push(peak_reuse_frac(clean_peaks, res, &cfg.model, total, cfg.scoring.tolerance));
    // RAW-spectrum match: score this candidate's theoretical ions (×charge ×
    // neutral losses) against the UNFILTERED raw m/z peaks — surfaces weak/charge/
    // loss evidence the decharged+rank-filtered peaks drop. As reranker features
    // (not the main score) the trained model can weight them without the
    // saturation that made raw scoring fail as a standalone score.
    let rst = raw_match(raw_peaks, res, &cfg.model, total, z, cfg.scoring.tolerance, cfg.scoring.fragment_accuracy_ppm);
    let rlen = p.residue_len().max(1) as f32;
    v.push(if rst.considered > 0 { rst.matched as f32 / rst.considered as f32 } else { 0.0 });
    v.push(rst.linear() as f32 / rlen);
    v.push(rst.matched as f32 / rlen);
    v.push(rst.mean_ppm() as f32);
    v.push(rst.tight_frac() as f32);
    // Does the candidate explain the DOMINANT observed peaks? A near-miss can
    // match many theoretical ions yet leave the most intense real peaks
    // unexplained. Fraction of the top-15 most-intense cleaned peaks the
    // candidate's b/y/a ions hit.
    let top = cache.top_peaks.get_or_insert_with(|| top_peak_indices(clean_peaks, 15));
    v.push(top_peak_explained(clean_peaks, res, &cfg.model, total, cfg.scoring.tolerance, top));
    if let Some(im) = cfg.intensity_model.as_deref() {
        let bases = path_bases(p);
        let (cos, pear) = intensity_correlation(
            clean_peaks, res, &bases, &cfg.model, total, z, cfg.scoring.tolerance, im, &mut cache.intensities,
        );
        v.push(cos);
        v.push(pear);
    }
    if let Some((f, raw, alphabet)) = &cache.fragments {
        v.extend_from_slice(&f.features(raw, res, z, alphabet)[..cfg.fragment_features]);
    }
    if cfg.groups.is_some() {
        v.extend(cache.group.as_ref().map_or([0.0; crate::group::GR], |g| g.candidate(res)));
    }
    // NOTE: bidirectional (b/y) consensus shape (both/neither-confirmed residue
    // fractions) was tried as two reranker features and *measured worse* in a
    // controlled ablation (same dump, with vs without): peptide top-1 28.36→28.12%,
    // AA prec 63.57→63.38%. The two-ladder signal is redundant with the existing
    // spectral features (n_nterm/n_cterm/peak_reuse/coverage) and only adds noise.
    // Kept as a per-residue *confidence* signal only (see bidirectional_residue_confidence).
    v
}

/// Fraction of a candidate's matched b/y ions that land on an already-used peak
/// (antisymmetry / forbidden-pair signal). 0 = every cleavage explains a distinct
/// peak; high = the path reuses peaks to fabricate cleavages.
pub(crate) fn peak_reuse_frac(
    clean_peaks: &[dn_core::NeutralPeak],
    res: &[f64],
    model: &IonModel,
    total: f64,
    tol: dn_core::Tolerance,
) -> f32 {
    use dn_core::mass::WATER;
    let l = res.len();
    if l < 2 {
        return 0.0;
    }
    let mut used: Vec<usize> = Vec::new();
    let mut matches = 0usize;
    let mut prefix = 0.0;
    for r in &res[..l - 1] {
        prefix += r;
        let suffix = total - prefix;
        for neutral in [prefix + model.nterm_mod, suffix + WATER + model.cterm_mod] {
            if let Some(idx) = best_match_idx(clean_peaks, neutral, tol) {
                matches += 1;
                used.push(idx);
            }
        }
    }
    if matches == 0 {
        return 0.0;
    }
    used.sort_unstable();
    let distinct = used.dedup_count();
    (matches - distinct) as f32 / matches as f32
}

/// Select the same stable intensity ordering once for all candidates.
fn top_peak_indices(clean_peaks: &[dn_core::NeutralPeak], top_n: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..clean_peaks.len()).collect();
    order.sort_by(|&a, &b| {
        clean_peaks[b].intensity.partial_cmp(&clean_peaks[a].intensity).unwrap_or(std::cmp::Ordering::Equal)
    });
    order.truncate(top_n);
    order
}

/// Fraction of the preselected most-intense cleaned peaks that this candidate's
/// b/y/a ions explain. Targets near-misses that match many theoretical ions but
/// leave the dominant observed peaks unexplained.
pub(crate) fn top_peak_explained(
    clean_peaks: &[dn_core::NeutralPeak],
    res: &[f64],
    model: &IonModel,
    total: f64,
    tol: dn_core::Tolerance,
    top: &[usize],
) -> f32 {
    use dn_core::Terminus;
    if top.is_empty() || res.len() < 2 {
        return 0.0;
    }
    // Peaks the candidate explains (any series at any cleavage).
    let mut explained: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut prefix = 0.0;
    for r in &res[..res.len() - 1] {
        prefix += r;
        let suffix = total - prefix;
        for s in &model.series {
            let neutral = match s.terminus {
                Terminus::N => prefix + s.offset + model.nterm_mod,
                Terminus::C => suffix + s.offset + model.cterm_mod,
            };
            if let Some(idx) = best_match_idx(clean_peaks, neutral, tol) {
                explained.insert(idx);
            }
        }
    }
    let hit = top.iter().filter(|i| explained.contains(i)).count();
    hit as f32 / top.len() as f32
}

/// Count distinct values in a sorted slice.
trait DedupCount {
    fn dedup_count(&self) -> usize;
}
impl DedupCount for [usize] {
    fn dedup_count(&self) -> usize {
        let mut c = 0;
        let mut prev: Option<usize> = None;
        for &x in self {
            if prev != Some(x) {
                c += 1;
                prev = Some(x);
            }
        }
        c
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn strongest_peak_selection_preserves_ties_and_handles_short_spectra() {
        let peaks: Vec<_> = (0..18).map(|i| dn_core::NeutralPeak {
            neutral_mass: 100.0 + i as f64,
            intensity: 10.0,
            charge: 1,
        }).collect();
        assert_eq!(top_peak_indices(&peaks, 15), (0..15).collect::<Vec<_>>());
        assert_eq!(top_peak_indices(&peaks[..3], 15), vec![0, 1, 2]);
        assert!(top_peak_indices(&[], 15).is_empty());
    }
}
