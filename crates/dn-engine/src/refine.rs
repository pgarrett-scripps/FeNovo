//! the refinement stage — re-spelling ambiguous mass segments

use super::*;

/// Memo for [`best_arrangement`], keyed on the bit patterns of
/// `(segment mass, prefix)`.
pub(crate) type ArrangementCache =
    std::cell::RefCell<std::collections::HashMap<(u64, u64), Option<Vec<dn_core::ResidueLabel>>>>;

// --- Novor-style refinement -------------------------------------------------
// Largest mass segment we re-enumerate.
pub(crate) const REFINE_MAX_SEG_MASS: f64 = 500.0;
// Most residues a re-enumerated segment may span (bounds the search).
pub(crate) const REFINE_MAX_SEG_RES: usize = 5;
// Penalty an arrangement pays per internal cleavage with no peak support. Any
// value >0 makes a single residue (no internal cleavage, score 0) beat a
// mass-equal split whose internal cleavage is unseen; the magnitude is inert
// (measured), so a fixed value suffices.
pub(crate) const REFINE_MISSING_PENALTY: f64 = 0.5;
// A segment mass is a difference of residue-mass sums, so it is exact: a tight
// window only needs to absorb float error and isobaric residues (I/L).
const REFINE_SUM_WIN: f64 = 0.02;

/// Which masses a few residues can add up to, so the search can drop dead ends early.
pub(crate) struct SumTable { masses: Vec<f64>, /** bit k-1: k residues reach this bin */ reach: Vec<u8> }

impl SumTable {
    const BIN: f64 = 0.005;
    /// Slack around a sum: the search window and some room for rounding.
    const SLACK: f64 = REFINE_SUM_WIN + 1e-6;

    fn new(alphabet: &Alphabet) -> Self {
        fn fill(m: &[f64], sum: f64, k: usize, reach: &mut [u8]) {
            for (i, r) in m.iter().enumerate() {
                let s = sum + r;
                if s > REFINE_MAX_SEG_MASS + 1.0 { continue; }
                let lo = ((s - SumTable::SLACK) / SumTable::BIN).floor().max(0.0) as usize;
                let hi = ((s + SumTable::SLACK) / SumTable::BIN).floor() as usize;
                for b in reach.iter_mut().take(hi + 1).skip(lo) { *b |= 1 << k; }
                if k + 1 < REFINE_MAX_SEG_RES { fill(&m[i..], s, k + 1, reach); }
            }
        }
        let masses: Vec<f64> = alphabet.residues.iter().map(|r| r.mass).collect();
        let mut reach = vec![0u8; ((REFINE_MAX_SEG_MASS + 2.0) / Self::BIN) as usize];
        fill(&masses, 0.0, 0, &mut reach);
        SumTable { masses, reach }
    }
    /// The table of an alphabet, built once per process.
    pub(crate) fn of(alphabet: &Alphabet) -> Arc<Self> {
        static ALL: std::sync::Mutex<Vec<Arc<SumTable>>> = std::sync::Mutex::new(Vec::new());
        let mut all = ALL.lock().unwrap();
        let same = |t: &&Arc<SumTable>| t.masses.len() == alphabet.residues.len() && t.masses.iter().zip(&alphabet.residues).all(|(a, r)| *a == r.mass);
        if let Some(t) = all.iter().find(same) { return t.clone(); }
        all.push(Arc::new(Self::new(alphabet)));
        all.last().unwrap().clone()
    }
    /// Can 1 to `most` residues add up to `mass`? May say yes wrongly, never no.
    fn reachable(&self, mass: f64, most: usize) -> bool {
        most > 0 && self.reach.get((mass / Self::BIN) as usize).is_none_or(|b| b & ((1u16 << most) - 1) as u8 != 0)
    }
}

/// Context for refinement: the observed peaks under the ion model. Cleavage
/// evidence is the **primary b/y** match only — including a-ions/loss satellites
/// as anchors was measured *worse* (a coincidental a-ion anchors a wrong split
/// and blocks the correct re-spell; b/y-only: 27.1% vs 25.9% top-1). The trained
/// node model was also tried and lost (it anchors too few sites, over-rearranges).
pub(crate) struct RefineCtx<'a> {
    pub(crate) peaks: &'a [dn_core::NeutralPeak],
    pub(crate) model: &'a IonModel,
    pub(crate) total: f64,
    pub(crate) tol: dn_core::Tolerance,
    pub(crate) alphabet: &'a Alphabet,
    pub(crate) max_seg_res: usize,
    pub(crate) max_seg_mass: f64,
    /// Exact-key memo for [`best_arrangement`]. The same `(seg_mass, prefix)`
    /// segment recurs across fixpoint passes and the M refined candidates of one
    /// spectrum; the result is a deterministic function of those two f64s and the
    /// (per-spectrum-fixed) ctx, so caching on their bit patterns is exact — no
    /// accuracy change, just avoided re-enumeration.
    pub(crate) arr_cache: ArrangementCache,
    pub(crate) sums: Arc<SumTable>,
}

impl RefineCtx<'_> {
    /// Primary-ion (b/y; series weight ≥ 1) support at absolute prefix `prefix`:
    /// Σ `weight·(1+intensity)` over matched peaks. >0 ⇒ the cleavage is observed.
    pub(crate) fn support(&self, prefix: f64) -> f64 {
        use dn_core::Terminus;
        let suffix = self.total - prefix;
        let mut s = 0.0;
        for ser in &self.model.series {
            if ser.weight < 1.0 {
                continue; // primary b/y only; a-ion / loss satellites make false anchors
            }
            let neutral = match ser.terminus {
                Terminus::N => prefix + ser.offset + self.model.nterm_mod,
                Terminus::C => suffix + ser.offset + self.model.cterm_mod,
            };
            if let Some(idx) = best_match_idx(self.peaks, neutral, self.tol) {
                s += ser.weight * (1.0 + self.peaks[idx].intensity as f64);
            }
        }
        s
    }

    /// Is this prefix a confident cleavage (segment boundary / anchor)?
    pub(crate) fn is_anchor(&self, prefix: f64) -> bool {
        self.support(prefix) > 0.0
    }

    /// Contribution of one internal cleavage to a candidate arrangement's score:
    /// positive when the cleavage is supported, negative when it is required but
    /// unseen (so a single residue beats a mass-equal split lacking an internal
    /// peak, and loses to one whose split is observed).
    pub(crate) fn internal_delta(&self, prefix: f64) -> f64 {
        let s = self.support(prefix);
        if s > 0.0 {
            s
        } else {
            -REFINE_MISSING_PENALTY
        }
    }
}

/// Enumerate every residue arrangement whose masses sum to `seg_mass` (within a
/// tight residue-sum window) and return the one whose internal cleavages best
/// match observed peaks. `n_off` is the absolute prefix mass at the segment's
/// left (N-terminal) anchor. Ties break toward fewer residues (Occam: prefer a
/// single residue over a mass-equal pair unless a peak splits it).
pub(crate) fn best_arrangement(
    seg_mass: f64,
    n_off: f64,
    ctx: &RefineCtx,
) -> Option<Vec<dn_core::ResidueLabel>> {
    // Exact-key memo: the enumeration is a pure function of (seg_mass, n_off, ctx),
    // and the same segments recur across fixpoint passes / candidates of a spectrum.
    let key = (seg_mass.to_bits(), n_off.to_bits());
    if let Some(hit) = ctx.arr_cache.borrow().get(&key) {
        return hit.clone();
    }
    let out = best_arrangement_uncached(seg_mass, n_off, ctx);
    ctx.arr_cache.borrow_mut().insert(key, out.clone());
    out
}

pub(crate) fn best_arrangement_uncached(
    seg_mass: f64,
    n_off: f64,
    ctx: &RefineCtx,
) -> Option<Vec<dn_core::ResidueLabel>> {
    // The search carries residue INDICES, not labels.
    //
    // `ResidueLabel` owns a `String` symbol, so building one costs a heap
    // allocation, and the DFS built one for every residue tried at every depth --
    // then deep-cloned the whole stack (another allocation per residue) on each
    // improvement. All of that is thrown away for every arrangement that is not
    // the winner, which is nearly all of them.
    //
    // An index is Copy, so the search allocates nothing, and labels are
    // materialized once for the arrangement that actually wins.
    let mut best: Option<(f64, usize, Vec<u32>)> = None;
    let mut cur: Vec<u32> = Vec::with_capacity(8);

    pub(crate) fn dfs(
        remaining: f64,
        abs_prefix: f64,
        score: f64,
        seg_win: f64,
        ctx: &RefineCtx,
        cur: &mut Vec<u32>,
        best: &mut Option<(f64, usize, Vec<u32>)>,
    ) {
        if cur.len() >= ctx.max_seg_res {
            return;
        }
        for (i, r) in ctx.alphabet.residues.iter().enumerate() {
            let rem2 = remaining - r.mass;
            if rem2 < -seg_win {
                break; // residues sorted ascending: no heavier residue fits either
            }
            cur.push(i as u32);
            if rem2.abs() <= seg_win {
                // r closes the segment; its cleavage is the (already supported)
                // right anchor, so it is not scored. `score` holds the internal
                // cleavages only.
                let better = match best {
                    None => true,
                    Some((bs, bn, _)) => score > *bs + 1e-9 || (score > *bs - 1e-9 && cur.len() < *bn),
                };
                if better {
                    *best = Some((score, cur.len(), cur.clone()));
                }
            } else if rem2 > seg_win && ctx.sums.reachable(rem2, ctx.max_seg_res - cur.len()) {
                let new_prefix = abs_prefix + r.mass;
                dfs(rem2, new_prefix, score + ctx.internal_delta(new_prefix), seg_win, ctx, cur, best);
            }
            cur.pop();
        }
    }

    dfs(seg_mass, n_off, 0.0, REFINE_SUM_WIN, ctx, &mut cur, &mut best);
    best.map(|(_, _, seq)| {
        seq.iter()
            .map(|&i| dn_core::ResidueLabel::from(&ctx.alphabet.residues[i as usize]))
            .collect()
    })
}

/// Re-spell the ambiguous mass segments of a peptide. Cleavage sites with
/// spectral support anchor the sequence; spans of ≥2 residues between anchors
/// are re-enumerated by [`best_arrangement`]. Returns the refined residue
/// sequence iff it differs from the input.
pub(crate) fn refine_peptide(
    residues: &[dn_core::ResidueLabel],
    ctx: &RefineCtx,
) -> Option<Vec<dn_core::ResidueLabel>> {
    let n = residues.len();
    if n < 2 {
        return None;
    }
    // Cut positions (residue index where a segment ends): 0, n, plus every
    // internal site that anchors (confident cleavage). A cut after residue i
    // sits at i+1.
    let mut prefix = 0.0;
    let mut cuts = vec![0usize];
    for (i, r) in residues.iter().enumerate().take(n - 1) {
        prefix += r.mass;
        if ctx.is_anchor(prefix) {
            cuts.push(i + 1);
        }
    }
    cuts.push(n);
    cuts.dedup();

    let mut out: Vec<dn_core::ResidueLabel> = Vec::with_capacity(n);
    let mut left_prefix = 0.0;
    let mut changed = false;
    for w in cuts.windows(2) {
        let (a, b) = (w[0], w[1]);
        let span = &residues[a..b];
        let seg_mass: f64 = span.iter().map(|r| r.mass).sum();
        let span_len = b - a;
        if span_len >= 2 && span_len <= ctx.max_seg_res && seg_mass <= ctx.max_seg_mass {
            if let Some(best) = best_arrangement(seg_mass, left_prefix, ctx) {
                if best.len() != span_len || best.iter().zip(span).any(|(x, y)| x.symbol != y.symbol) {
                    changed = true;
                }
                out.extend(best);
            } else {
                out.extend_from_slice(span);
            }
        } else {
            out.extend_from_slice(span);
        }
        left_prefix += seg_mass;
    }
    if changed {
        Some(out)
    } else {
        None
    }
}

/// Synthetic single-edge-per-residue path from a residue list, for reusing the
/// reranker's feature extraction on a refined sequence (the feature functions
/// only read `edges[].residues`, never the graph nodes). `score` carries the
/// originating candidate's DP score.
pub(crate) fn path_from_residues(residues: &[dn_core::ResidueLabel], score: f64) -> Path {
    Path {
        nodes: Vec::new(),
        edges: residues.iter().map(|r| PathEdge { residues: vec![r.clone()], bridged: false }).collect(),
        score,
    }
}

/// Iterate [`refine_peptide`] to a fixpoint (≤3 passes; a re-spell can expose
/// new anchors). Each pass is accepted only if it does not lower the whole-
/// peptide spectral match (safety net). Returns the final residue sequence and
/// its spectral-match `linear()` score (for cross-candidate selection).
pub(crate) fn refine_to_fixpoint(
    mut cur: Vec<dn_core::ResidueLabel>,
    ctx: &RefineCtx,
    model: &IonModel,
    total: f64,
    tol: dn_core::Tolerance,
    accuracy_ppm: f64,
) -> (Vec<dn_core::ResidueLabel>, f64) {
    let masses = |rs: &[dn_core::ResidueLabel]| rs.iter().map(|r| r.mass).collect::<Vec<_>>();
    let mut cur_lin = spectral_match(ctx.peaks, &masses(&cur), model, total, tol, accuracy_ppm).linear();
    for _ in 0..3 {
        let Some(refined) = refine_peptide(&cur, ctx) else {
            break;
        };
        let ref_lin = spectral_match(ctx.peaks, &masses(&refined), model, total, tol, accuracy_ppm).linear();
        if ref_lin >= cur_lin - 1e-9 {
            cur = refined;
            cur_lin = ref_lin;
        } else {
            break;
        }
    }
    (cur, cur_lin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sum_table_never_rules_out_a_possible_sum() {
        let a = Alphabet::standard();
        let t = SumTable::of(&a);
        let m: Vec<f64> = a.residues.iter().map(|r| r.mass).collect();
        for x in &m {
            for y in &m {
                for off in [-REFINE_SUM_WIN, 0.0, REFINE_SUM_WIN] {
                    assert!(t.reachable(x + off, 1));
                    assert!(t.reachable(x + y + off, 2));
                }
            }
        }
        assert!(!t.reachable(60.0, 4)); // between glycine and alanine
        assert!(!t.reachable(m[0], 0));
        assert!(!t.reachable(2.0 * m[0], 1) || m.iter().any(|x| (x - 2.0 * m[0]).abs() < 0.05));
    }
}
