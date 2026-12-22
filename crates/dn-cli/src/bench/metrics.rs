//! accuracy accumulators and the residue-mass match rule

pub(crate) const AA_TOL: f64 = 0.1;
pub(crate) const PREFIX_TOL: f64 = 0.5;
/// C13–C12 spacing, for precursor isotope-offset detection.
pub(crate) const ISOTOPE: f64 = 1.003_355;

pub(crate) fn residue_masses(pep: &str, base: &dyn Fn(char) -> Option<f64>) -> Option<Vec<f64>> {
    let mut masses: Vec<f64> = Vec::new();
    let mut chars = pep.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_ascii_alphabetic() {
            masses.push(base(c)?);
        } else if c == '[' || c == '(' {
            let close = if c == '[' { ']' } else { ')' };
            let mut tok = String::new();
            for d in chars.by_ref() {
                if d == close {
                    break;
                }
                tok.push(d);
            }
            let delta: f64 = tok.trim_start_matches('+').parse().ok()?;
            if let Some(last) = masses.last_mut() {
                *last += delta;
            }
        }
    }
    Some(masses)
}

pub(crate) fn prefix_sums(masses: &[f64]) -> Vec<f64> {
    let mut acc = 0.0;
    masses
        .iter()
        .map(|m| {
            acc += m;
            acc
        })
        .collect()
}

/// Matched amino acids and which truth positions were matched (cumulative-mass
/// criterion: residue mass and N-terminal prefix mass both within tolerance).
pub(crate) fn match_indices(pred: &[f64], truth: &[f64]) -> (usize, Vec<bool>, Vec<bool>) {
    let pp = prefix_sums(pred);
    let tp = prefix_sums(truth);
    let mut truth_matched = vec![false; truth.len()];
    let mut pred_matched = vec![false; pred.len()];
    let (mut i, mut j, mut m) = (0usize, 0usize, 0usize);
    while i < pred.len() && j < truth.len() {
        if (pp[i] - tp[j]).abs() < PREFIX_TOL && (pred[i] - truth[j]).abs() < AA_TOL {
            truth_matched[j] = true;
            pred_matched[i] = true;
            m += 1;
            i += 1;
            j += 1;
        } else if pp[i] < tp[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    (m, truth_matched, pred_matched)
}

pub(crate) fn is_exact(pred: &[f64], truth: &[f64]) -> bool {
    pred.len() == truth.len() && match_indices(pred, truth).0 == truth.len()
}

#[derive(Default)]
pub(crate) struct Acc {
    pub(crate) total: usize,
    pub(crate) predicted: usize,
    pub(crate) peptide_correct: usize,
    pub(crate) topk_correct: usize,
    pub(crate) aa_matches: usize,
    pub(crate) pred_len: usize,
    pub(crate) truth_len: usize,
    pub(crate) scored: Vec<(f64, bool)>,
    // per-residue (confidence, matched) for amino-acid precision–coverage
    pub(crate) aa_scored: Vec<(f64, bool)>,
    // consensus calibration: (matched, total) residues per two-ladder support
    // bucket — [both ladders, single ladder, neither].
    pub(crate) cons_bucket: [(usize, usize); 3],
    // near-miss distribution (among predicted): truth residues not recovered
    pub(crate) offby: [usize; 5], // 0, 1, 2, 3-4, 5+
    // error location (unmatched truth residues)
    pub(crate) term_unmatched: usize,
    pub(crate) int_unmatched: usize,
    // precursor isotope offset (over all truth spectra): our_total - truth_sum
    pub(crate) iso: [usize; 5], // ~0, +1, +2, -1, other
    // graph reconstructability of the truth (over all truth spectra)
    pub(crate) recon_cov_sum: f64,        // sum of per-spectrum node-coverage fraction
    pub(crate) recon_run: [usize; 6],     // histogram of max consecutive missing nodes (0,1,2,3,4,5+)
    pub(crate) recon_total: usize,        // spectra counted for reconstructability
    // Assembly-vs-recognition waterfall (mutually exclusive, over recon spectra):
    // where does each truth spectrum fall out? [correct, rank_loss, beam_loss,
    // coverage_loss]. correct = top-1 exact; rank_loss = truth in top-k but not #1
    // (ranking); beam_loss = truth reconstructable from the graph but absent from
    // top-k (search/beam); coverage_loss = truth not reconstructable (missing
    // fragment nodes — the regime a learned decoder wins).
    pub(crate) waterfall: [usize; 4],
    pub(crate) wf_total: usize,
    // Of coverage_loss spectra, how many have every missing main ion covered by a
    // neutral-loss satellite (i.e. recoverable by modelling losses)?
    pub(crate) wf_cov_nl_recoverable: usize,
    // Force-true-path split of BEAM-LOSS spectra: [evicted, outranked, not_formable]
    // (why a reconstructable truth missed the top-k), plus how many of those true
    // paths require a bridged gap at a terminus vs the interior.
    pub(crate) tp: [usize; 3],
    pub(crate) tp_total: usize,
    pub(crate) tp_terminal_bridge: usize,
    pub(crate) tp_interior_bridge: usize,
    // Self-check: correct (top-1) spectra must be formable; count any that aren't.
    pub(crate) tp_check_total: usize,
    pub(crate) tp_check_notformable: usize,
    // node provenance of top-1 path, bucketed by correctness
    pub(crate) prov_correct: ProvAgg,
    pub(crate) prov_wrong: ProvAgg,
    // neutral-loss recovery of missing cleavages (over all truth spectra)
    pub(crate) nl_internal: usize,
    pub(crate) nl_main: usize,
    pub(crate) nl_loss_only: usize,
}

#[derive(Default)]
pub(crate) struct ProvAgg {
    pub(crate) spectra: usize,
    pub(crate) internal: usize,
    pub(crate) complementary: usize,
    pub(crate) single: usize, // n_only + c_only
    pub(crate) bridges: usize,
}

pub(crate) fn iso_bucket(d: f64) -> usize {
    let near = |x: f64| (d - x).abs() < 0.2;
    if d.abs() < 0.1 {
        0
    } else if near(ISOTOPE) {
        1
    } else if near(2.0 * ISOTOPE) {
        2
    } else if near(-ISOTOPE) {
        3
    } else {
        4
    }
}
