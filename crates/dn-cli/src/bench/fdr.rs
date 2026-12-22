//! the experimental target-decoy FDR diagnostic

use super::*;

/// Build a decoy spectrum (NovoBoard-style): remove `frac` of the peaks and
/// replace them with noise peaks drawn from `pool` (the dataset's pooled peaks),
/// keeping the peak count and m/z range. This breaks the true fragment ladder
/// while preserving peak statistics, so re-searching it yields a fair null — an
/// *optimized* wrong answer, which random/shuffled peptide decoys are not.
pub(crate) fn decoy_spectrum(spec: &Spectrum, pool: &[(f64, f32)], frac: f64, seed: u64) -> Spectrum {
    let n = spec.peaks.len();
    if n == 0 || pool.is_empty() {
        return spec.clone();
    }
    let mut s = seed;
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as usize
    };
    let n_remove = ((n as f64) * frac).round() as usize;
    let n_keep = n - n_remove;

    // Keep a random subset of the real peaks (Fisher–Yates prefix).
    let mut idx: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        idx.swap(i, next() % (i + 1));
    }
    let mut peaks: Vec<Peak> = idx[..n_keep].iter().map(|&i| spec.peaks[i]).collect();

    // Replace the rest with noise peaks sampled from the pool, within range.
    let limit = spec.precursor_neutral_mass() + PROTON - 0.5;
    let (mut added, mut tries) = (0usize, 0usize);
    while added < n_remove && tries < n_remove * 40 + 40 {
        tries += 1;
        let (mz, inten) = pool[next() % pool.len()];
        if mz > 50.0 && mz < limit {
            peaks.push(Peak { mz, intensity: inten });
            added += 1;
        }
    }
    Spectrum::new(spec.id.clone(), spec.precursor_mz, spec.precursor_charge, peaks)
}

/// De novo target-decoy FDR via NovoBoard-style **decoy spectra**, validated
/// against ground truth: the engine's top peptide on the real spectrum (target)
/// vs its top peptide on a peak-perturbed decoy spectrum (decoy), scored
/// identically. The report prints estimated FDR alongside the TRUE error rate.
pub fn run_fdr(spectra: &[Spectrum], cfg: &EngineConfig, n_decoys: usize, removal: f64) {
    let base_std = Alphabet::standard();
    let truth_base = |c: char| base_std.base_residue(c).map(|r| r.mass);
    let pred_base = |c: char| cfg.alphabet.base_residue(c).map(|r| r.mass);

    // Noise pool: all peaks across the dataset (capped for memory).
    let pool: Vec<(f64, f32)> = spectra.iter().flat_map(|s| s.peaks.iter().map(|p| (p.mz, p.intensity))).collect();

    // (score, is_target, target_is_correct)
    let mut entries: Vec<(f64, bool, bool)> = spectra
        .par_iter()
        .enumerate()
        .filter_map(|(i, spec)| {
            let truth_str = spec.ground_truth.as_ref()?;
            let truth = residue_masses(truth_str, &truth_base)?;
            if truth.is_empty() {
                return None;
            }
            // Compete on CONFIDENCE (cross-spectrum comparable), not raw score.
            let (_, tconf, tpep) = top_peptide_score(spec, cfg)?;
            let correct = residue_masses(&tpep, &pred_base).map(|p| is_exact(&p, &truth)).unwrap_or(false);
            let mut dconf = f64::NEG_INFINITY;
            for k in 0..n_decoys.max(1) {
                let seed = (i as u64).wrapping_mul(1_000_003).wrapping_add(k as u64 + 1);
                let dspec = decoy_spectrum(spec, &pool, removal, seed);
                if let Some((_, dc, _)) = top_peptide_score(&dspec, cfg) {
                    dconf = dconf.max(dc);
                }
            }
            if !dconf.is_finite() {
                return None;
            }
            Some(vec![(tconf, true, correct), (dconf, false, false)])
        })
        .flatten()
        .collect();

    entries.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    // Walk highest→lowest score; at each accepted target record estimated FDR
    // (decoys/targets above) and the TRUE error (wrong targets above).
    let (mut t, mut d, mut w) = (0usize, 0usize, 0usize);
    let mut curve: Vec<(usize, f64, f64, f64)> = Vec::new(); // (targets, cutoff, estFDR, trueErr)
    for (score, is_target, correct) in &entries {
        if *is_target {
            t += 1;
            if !correct {
                w += 1;
            }
            curve.push((t, *score, d as f64 / t as f64, w as f64 / t as f64));
        } else {
            d += 1;
        }
    }

    // q-values: running minimum of estFDR from the most permissive end back.
    let mut q = vec![0.0f64; curve.len()];
    let mut run = f64::INFINITY;
    for i in (0..curve.len()).rev() {
        run = run.min(curve[i].2);
        q[i] = run;
    }

    println!("\n=== De novo target-decoy FDR (decoy spectra, removal={:.0}%, n_decoys={n_decoys}) ===", removal * 100.0);
    println!("Decoy = peak-perturbed spectrum re-searched (NovoBoard-style). Compare");
    println!("estFDR vs TRUEerror to judge calibration (TRUEerror needs ground truth).");
    println!("targets: {t}, decoys: {d}");
    println!("targetFDR  cutoff   accepted   estFDR   TRUEerror");
    for level in [0.01, 0.05, 0.10, 0.20] {
        let pick = (0..curve.len()).filter(|&i| q[i] <= level).next_back();
        match pick {
            Some(i) => {
                let (acc, cutoff, est, tru) = curve[i];
                println!("  {:>5.0}%   {:>6.2}   {:>7}   {:>5.1}%   {:>5.1}%", level * 100.0, cutoff, acc, est * 100.0, tru * 100.0);
            }
            None => println!("  {:>5.0}%   (no targets reach this FDR)", level * 100.0),
        }
    }
    println!("(TRUEerror = actual % wrong among accepted, from ground truth — validates estFDR)");
}
