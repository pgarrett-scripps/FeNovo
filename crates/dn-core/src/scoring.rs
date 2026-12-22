//! Scoring parameters shared by graph construction and path scoring. Kept in
//! `dn-core` so both `dn-graph` and `dn-score` can use them without a dependency
//! cycle. All weights are configurable, keeping the engine instrument-agnostic.

use crate::{EnzymeSpec, Tolerance};

#[derive(Debug, Clone)]
pub struct ScoringConfig {
    /// Protease that produced the sample. Drives the digest priors (virtual
    /// terminal anchor nodes here; terminal-site bonus / missed-cleavage penalty
    /// in the reranker) so they work for any enzyme, not just trypsin. The priors
    /// only fire when their weights are non-zero, so a wrong enzyme is harmless
    /// when the digest terms are off. Default: trypsin.
    pub enzyme: EnzymeSpec,
    /// Fragment mass tolerance used when matching peaks to node masses.
    pub tolerance: Tolerance,
    /// The instrument's *actual* fragment mass accuracy in ppm — the tight window
    /// inside which a true ion's mass error falls (Orbitrap ≈ 5 ppm). This is a
    /// physical property of the instrument, **independent of the search
    /// [`tolerance`](Self::tolerance)** (which is just how wide a window the search
    /// considers). It sets the `tight_frac` reranker feature's sub-window. Default
    /// 5.0 (the value the shipped models were trained at); raise it for a
    /// lower-accuracy analyzer (e.g. ~50 for a TOF) — and retrain the reranker, as
    /// the absolute-ppm error features then live on that instrument's scale.
    pub fragment_accuracy_ppm: f64,
    /// Tolerance for merging nearby candidate nodes into one.
    pub node_merge_tolerance: Tolerance,
    /// Multiplier on a peak's normalized intensity contribution to a node.
    pub intensity_weight: f64,
    /// Flat reward added to every peak-supported node — rewards paths that
    /// explain more fragments (the matched-peak-count term). Too high rewards
    /// noise nodes; benchmark to tune.
    pub peak_bonus: f64,
    /// Weight on a node's *ladder support*: how strongly it connects to other
    /// nodes via single amino-acid edges (intensity-weighted).
    ///
    /// **Empirically harmful — leave 0.** The idea (real cleavage nodes sit in a
    /// consecutive ion ladder, noise is isolated) fails because the amino-acid
    /// alphabet is dense: with 20 residues spanning 57–186 Da, almost every node
    /// has coincidental AA-gap neighbours, so "ladder support" tracks local node
    /// density, not realness, and pulls paths toward dense (often noisy) regions.
    /// On nine-species, weight 0→3 dropped top-1 13.9→11.9% and even top-k
    /// 20.4→14.8%. Same root cause as `prune_ion_type`. Kept as a toggle so the
    /// result is reproducible.
    pub ladder_weight: f64,
    /// Hops of ladder-support propagation (power iteration).
    pub ladder_hops: usize,
    /// Bonus added to a node supported by *both* an N- and a C-terminal series
    /// (i.e. a complementary ion pair — strong evidence of a true cleavage).
    pub complementary_bonus: f64,
    /// Penalty subtracted from an edge that bridges a missing peak with a
    /// residue *pair* instead of a single residue.
    pub pair_penalty: f64,
    /// Whether to generate residue-pair (gap-bridging) edges at all.
    pub allow_pair_edges: bool,
    /// Whether to also generate residue-*triple* edges, bridging two consecutive
    /// missing cleavage nodes (a 3-residue gap). Raises the reconstructability
    /// ceiling at the cost of many more candidate edges; pair with a trained node
    /// scorer to suppress the extra decoy paths.
    pub allow_triple_edges: bool,
    /// Penalty subtracted from a triple (3-residue bridge) edge.
    pub triple_penalty: f64,
    /// Emit *all residue orderings* of a bridged gap (both ways for a pair, all
    /// permutations for a triple) as competing edges, instead of one arbitrary
    /// order. The order within a bridge is spectrally unobservable (the bridge
    /// exists *because* the intermediate peak is missing), so this lets the
    /// reranker choose. Off by default (regresses the plain pipeline with
    /// decoys); enabled automatically by the organism-aware `--proteome` mode,
    /// which is the only signal that can actually pick between the orderings.
    pub branch_gap_orderings: bool,
    /// **Diagnostic control, not a production setting.** Emit *every* bridge
    /// candidate inside the mass tolerance window instead of the single
    /// closest one, and do not let a matched single residue suppress pair and
    /// triple edges for the same gap. Production builds keep only the closest
    /// pair and short-circuit on a single match, which means a gap such as
    /// 114.043 yields an `N` edge and never `GG`, and 128.059 yields `Q` and
    /// never `GA`. That makes some true sequences unspellable for reasons of
    /// edge-selection policy rather than missing cleavage nodes. Turning this
    /// on separates the two in the force-the-true-path diagnostic. It floods
    /// the graph with decoy paths, so it is never on in a reported
    /// configuration.
    pub keep_all_bridge_candidates: bool,
    /// Tier-1 node/edge scoring features (additive, DP-compatible; 0 = off).
    /// Reward on edges whose mass gap *tightly* matches an amino-acid mass
    /// (real fragments match within ppm; coincidences spread to the tolerance
    /// edge). Reward = weight·(1 − err/window).
    pub mass_error_weight: f64,
    /// Down-weight a peak's node contribution by its local peak density (a match
    /// in a crowded region is more likely coincidental). factor = 1/(1+w·count).
    pub density_weight: f64,
    /// Use a peak's local intensity *rank* (1/(1+rank) within a window) instead
    /// of its raw normalized intensity as the node-evidence term.
    pub rank_intensity: bool,
    /// If set, keep only the single best-connected ion-series interpretation per
    /// peak (the ion-type analogue of charge resolution).
    ///
    /// **Empirically harmful — leave `false`.** Unlike charge (where a wrong
    /// interpretation scatters to a random mass), the *whole y-ion ladder read as
    /// b ions is itself an amino-acid-spaced ladder* (the reversed sequence), so
    /// connectivity cannot tell b from y — pruning fragments the real ladder.
    /// On nine-species this collapsed coverage 98%→30% and AA precision 44%→17%.
    /// Kept as a toggle only so the result is reproducible; the correct approach
    /// is to enumerate both types and let the path search disambiguate globally.
    pub prune_ion_type: bool,
    /// Constant added to every internal node's score (a "reward per explained
    /// cleavage"). With a trained node scorer the per-node log-odds are mostly
    /// negative (cleavages are rare), which biases the k-best *beam* toward
    /// shorter prefixes and can prune the true (longer) path mid-DP. A positive
    /// offset counteracts that length bias. 0 = off.
    pub node_score_offset: f64,
    /// Score given to peakless virtual C-terminal K/R anchor nodes (tryptic
    /// digest prior). >0 inserts those nodes so the DP can spell a terminal K/R
    /// even when its ions are missing. 0 = off (no virtual nodes).
    pub cterm_digest_score: f64,
}

impl Default for ScoringConfig {
    fn default() -> Self {
        Self {
            enzyme: EnzymeSpec::trypsin(),
            tolerance: Tolerance::Ppm(20.0),
            fragment_accuracy_ppm: 5.0,
            node_merge_tolerance: Tolerance::Ppm(20.0),
            intensity_weight: 1.0,
            peak_bonus: 0.0,
            ladder_weight: 0.0,
            ladder_hops: 1,
            complementary_bonus: 1.0,
            pair_penalty: 1.0,
            allow_pair_edges: true,
            allow_triple_edges: false,
            triple_penalty: 2.0,
            branch_gap_orderings: false,
            keep_all_bridge_candidates: false,
            mass_error_weight: 0.0,
            density_weight: 0.0,
            rank_intensity: false,
            prune_ion_type: false,
            node_score_offset: 0.0,
            cterm_digest_score: 0.0,
        }
    }
}
