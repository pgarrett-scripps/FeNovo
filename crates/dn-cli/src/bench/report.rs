//! human-readable benchmark output and the precision-coverage curves

use super::*;

pub(crate) fn report(a: &Acc, reconstruct: bool, provenance: bool, neutral_loss: bool, consensus: bool, true_path: bool) {
    let pct = |x: usize, n: usize| if n > 0 { 100.0 * x as f64 / n as f64 } else { 0.0 };
    println!("\n=== Benchmark (nine-species-style metrics) ===");
    println!("spectra with ground truth : {}", a.total);
    println!("spectra with a prediction : {} ({:.1}%)", a.predicted, pct(a.predicted, a.total));
    println!("\nPeptide-level (top-1, exact, I/L-insensitive):");
    println!("  accuracy over all truth   : {:.2}%", pct(a.peptide_correct, a.total));
    println!("  accuracy over predicted   : {:.2}%", pct(a.peptide_correct, a.predicted));
    println!("\nAmino-acid level (cumulative-mass match):");
    println!("  precision (matches/pred)  : {:.2}%", pct(a.aa_matches, a.pred_len));
    println!("  recall    (matches/truth) : {:.2}%", pct(a.aa_matches, a.truth_len));
    println!();
    precision_coverage(a);
    aa_precision_coverage(a);

    println!("\n=== Diagnostics ===");
    println!("Top-k vs top-1 (is the answer there but mis-ranked?):");
    println!("  top-1 correct (of predicted) : {:.2}%", pct(a.peptide_correct, a.predicted));
    println!("  top-k correct (of predicted) : {:.2}%", pct(a.topk_correct, a.predicted));
    let rerank_gain = a.topk_correct.saturating_sub(a.peptide_correct);
    println!(
        "  recoverable by reranking     : {rerank_gain} spectra (+{:.2} pts of predicted)",
        pct(rerank_gain, a.predicted)
    );

    println!("\nNear-miss distribution (predicted; truth residues missed):");
    let labels = ["exact", "off by 1", "off by 2", "off by 3-4", "off by 5+"];
    for (i, l) in labels.iter().enumerate() {
        println!("  {l:<11}: {:>6} ({:.1}%)", a.offby[i], pct(a.offby[i], a.predicted));
    }
    let within2 = a.offby[0] + a.offby[1] + a.offby[2];
    println!("  within 2 residues of correct : {:.1}% of predicted", pct(within2, a.predicted));

    println!("\nError location (unmatched truth residues):");
    let unmatched = a.term_unmatched + a.int_unmatched;
    println!("  terminal : {:.1}%", pct(a.term_unmatched, unmatched));
    println!("  interior : {:.1}%", pct(a.int_unmatched, unmatched));

    println!("\nPrecursor mass vs truth (isotope-offset check, all truth spectra):");
    let il = ["~0 (ok)", "+1 Da", "+2 Da", "-1 Da", "other"];
    for (i, l) in il.iter().enumerate() {
        println!("  {l:<8}: {:>6} ({:.1}%)", a.iso[i], pct(a.iso[i], a.total));
    }
    let isotope_fixable = a.iso[1] + a.iso[2] + a.iso[3];
    println!("  potentially isotope-offset   : {:.1}% of all spectra", pct(isotope_fixable, a.total));

    if provenance {
        let line = |label: &str, g: &ProvAgg| {
            let f = |x: usize| if g.internal > 0 { 100.0 * x as f64 / g.internal as f64 } else { 0.0 };
            let per = |x: usize| if g.spectra > 0 { x as f64 / g.spectra as f64 } else { 0.0 };
            println!(
                "  {label:<18}: {} spectra | complementary {:.1}% | single-hyp {:.1}% | bridges {:.2}/pep | len {:.1}",
                g.spectra,
                f(g.complementary),
                f(g.single),
                per(g.bridges),
                per(g.internal),
            );
        };
        println!("\nTop-1 path node provenance (duplication-as-decoy test):");
        line("correct preds", &a.prov_correct);
        line("wrong preds", &a.prov_wrong);
        println!("  -> if wrong preds have much higher single-hyp %, b/y duplication feeds decoys");
    }

    if neutral_loss {
        let f = |x: usize| if a.nl_internal > 0 { 100.0 * x as f64 / a.nl_internal as f64 } else { 0.0 };
        let missing = a.nl_internal - a.nl_main;
        let frac_loss = |x: usize| if missing > 0 { 100.0 * x as f64 / missing as f64 } else { 0.0 };
        println!("\nNeutral-loss recovery of cleavages (all truth, b/y +/- H2O,NH3):");
        println!("  cleavages total            : {}", a.nl_internal);
        println!("  main b/y present           : {:.1}%", f(a.nl_main));
        println!("  no main, but loss present  : {:.1}% of all  ({:.1}% of the missing)", f(a.nl_loss_only), frac_loss(a.nl_loss_only));
        println!("  still absent (no peak)     : {:.1}%", f(missing - a.nl_loss_only));
        println!("  -> loss-of-missing is the upside of modelling neutral losses");
    }

    if reconstruct {
        let n = a.recon_total;
        println!("\nGraph reconstructability of truth (the accuracy ceiling):");
        println!("  avg node coverage of truth   : {:.1}%", 100.0 * a.recon_cov_sum / n.max(1) as f64);
        // Resolvable via gaps up to G residues = max consecutive missing nodes ≤ G-1.
        let mut cum = 0usize;
        for g in 0..=3usize {
            cum += a.recon_run[g];
            let label = match g {
                0 => "1-residue gaps only (all nodes present)",
                1 => "up to 2-residue gaps (single+pair, CURRENT)",
                2 => "up to 3-residue gaps (+triple)",
                _ => "up to 4-residue gaps (+quad)",
            };
            println!("  resolvable {:<42}: {:.1}%", label, pct(cum, n));
        }
        let unreachable = n - (a.recon_run[0] + a.recon_run[1] + a.recon_run[2] + a.recon_run[3]);
        println!("  needs 5+-residue gaps / unreachable          : {:.1}%", pct(unreachable, n));

        // Assembly-vs-recognition waterfall: where the peptide-accuracy gap goes.
        let w = a.wf_total;
        let [correct, rank_loss, beam_loss, cov_loss] = a.waterfall;
        println!("\nAssembly-vs-recognition waterfall (all truth spectra, {w} total):");
        println!("  correct (top-1 exact)                     : {:>5.1}%  [{correct}/{w}]", pct(correct, w));
        println!("  rank loss   (in top-k, not #1)            : {:>5.1}%  [{rank_loss}/{w}]   ranking (saturated)", pct(rank_loss, w));
        println!("  beam loss   (reconstructable, not top-k)  : {:>5.1}%  [{beam_loss}/{w}]   search/beam (the lever)", pct(beam_loss, w));
        println!("  coverage loss (truth not reconstructable) : {:>5.1}%  [{cov_loss}/{w}]   missing fragment nodes", pct(cov_loss, w));
        if cov_loss > 0 {
            println!("      of coverage loss, neutral-loss recoverable: {:.1}%", pct(a.wf_cov_nl_recoverable, cov_loss));
        }
        println!("  -> beam+rank = {:.1}%: reconstructable-but-missed, the non-DL headroom", pct(beam_loss + rank_loss, w));

        if true_path {
            let t = a.tp_total;
            let [evicted, outranked, notform] = a.tp;
            println!("\nBeam-loss mechanism (force-the-true-path, {t} beam-loss spectra):");
            println!("  evicted    (top-k score, pruned early)   : {:>5.1}%  [{evicted}/{t}]   A*/lookahead/tag-anchor", pct(evicted, t));
            println!("  outranked  (>=k decoys outscore truth)   : {:>5.1}%  [{outranked}/{t}]   scoring objective/normalization", pct(outranked, t));
            println!("  not formable (gap can't spell truth)     : {:>5.1}%  [{notform}/{t}]   coverage/gap-spelling", pct(notform, t));
            println!("  true path needs a bridged TERMINAL gap   : {:>5.1}%", pct(a.tp_terminal_bridge, t));
            println!("  true path needs a bridged INTERIOR gap   : {:>5.1}%", pct(a.tp_interior_bridge, t));
            println!(
                "  [self-check] correct spectra NotFormable : {:.2}% of {} [{}/{}] (must be ~0)",
                pct(a.tp_check_notformable, a.tp_check_total), a.tp_check_total, a.tp_check_notformable, a.tp_check_total
            );
        }
    }

    if consensus {
        println!("\nBidirectional consensus calibration (AA accuracy by two-ladder support):");
        println!("  bucket            residues   accuracy   (suggested factor)");
        let total_acc = {
            let (m, t): (usize, usize) = a.cons_bucket.iter().fold((0, 0), |(m, t), &(bm, bt)| (m + bm, t + bt));
            if t > 0 { m as f64 / t as f64 } else { 0.0 }
        };
        let both_acc = {
            let (m, t) = a.cons_bucket[0];
            if t > 0 { m as f64 / t as f64 } else { 0.0 }
        };
        for (i, label) in ["both b+y", "single (b|y)", "neither"].iter().enumerate() {
            let (m, t) = a.cons_bucket[i];
            let acc = if t > 0 { m as f64 / t as f64 } else { 0.0 };
            // Factor calibrated relative to the both-ladder bucket (= 1.0).
            let factor = if both_acc > 0.0 { acc / both_acc } else { 0.0 };
            println!("  {:<14}  {:>9}   {:>6.2}%   ({:.3})", label, t, 100.0 * acc, factor);
        }
        println!("  overall AA accuracy: {:.2}%", 100.0 * total_acc);
    }
}

/// Amino-acid-level precision–coverage: rank every predicted residue by its
/// per-residue (bidirectional-consensus) confidence and report precision at
/// increasing coverage. Residues localized by both ion ladders should be far more
/// precise than the bulk — the "usable precision" gain even where the full-length
/// call is wrong.
pub(crate) fn aa_precision_coverage(a: &Acc) {
    if a.aa_scored.is_empty() {
        return;
    }
    let mut scored = a.aa_scored.clone();
    scored.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
    let total = scored.len();
    println!("\nPrecision–coverage (amino-acid level):");
    println!("  coverage   precision   (confidence cutoff)");
    for &cov in &[0.10, 0.25, 0.50, 0.75, 1.00] {
        let take = (((total as f64) * cov).round() as usize).clamp(1, total);
        let correct = scored[..take].iter().filter(|(_, c)| *c).count();
        println!(
            "  {:>6.0}%    {:>7.2}%   (>= {:.3})",
            100.0 * take as f64 / total as f64,
            100.0 * correct as f64 / take as f64,
            scored[take - 1].0
        );
    }
}

pub(crate) fn precision_coverage(a: &Acc) {
    let mut scored = a.scored.clone();
    scored.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
    println!("Precision–coverage (peptide-level):");
    println!("  coverage   precision   (confidence cutoff)");
    for &cov in &[0.10, 0.25, 0.50, 0.75, 1.00] {
        let take = (((a.total as f64) * cov).round() as usize).min(scored.len());
        if take == 0 {
            continue;
        }
        let correct = scored[..take].iter().filter(|(_, c)| *c).count();
        println!(
            "  {:>6.0}%    {:>7.2}%   (>= {:.3})",
            100.0 * take as f64 / a.total as f64,
            100.0 * correct as f64 / take as f64,
            scored[take - 1].0
        );
    }
}
