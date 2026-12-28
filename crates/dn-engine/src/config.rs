//! engine configuration and its validation

use super::*;

/// Full engine configuration.
#[derive(Clone)]
pub struct EngineConfig {
    pub alphabet: Alphabet,
    pub model: IonModel,
    pub prep: PrepConfig,
    pub scoring: ScoringConfig,
    /// Number of candidate peptides (and tags) to report per spectrum.
    pub k: usize,
    /// If the best full peptide's confidence is below this, also emit tags.
    pub min_peptide_confidence: f64,
    /// Emit sequence tags as a fallback / supplement.
    pub emit_tags: bool,
    /// Minimum tag length (residues).
    pub tag_min_len: usize,
    /// Rerank k-best candidates by spectral match instead of raw DP score.
    pub rerank: bool,
    /// Score candidates against the RAW m/z spectrum (theoretical ions at each
    /// charge + neutral losses) instead of the decharged neutral peaks.
    ///
    /// **Empirically worse — leave false.** Matching the unfiltered raw peaks
    /// (isotopes, noise, all charges) with extra theoretical ions saturates
    /// coverage for right *and* wrong candidates, destroying discrimination
    /// (nine-species: top-1 15.6%→7.9%). Preprocessing's denoise/deisotope/
    /// decharge is essential for scoring, not just graph construction.
    pub raw_rerank: bool,
    /// Weight on the unigram amino-acid background prior (sum of log-frequencies)
    /// in the rerank score. Favours proteome-typical sequences; naturally
    /// penalises long / rare-residue decoys. 0 = off.
    pub aa_prior_weight: f64,
    /// Bonus if the produced terminus is a cleavage-site residue for the
    /// configured enzyme (e.g. C-terminal K/R for trypsin). 0 = off. The enzyme
    /// itself lives in [`ScoringConfig::enzyme`].
    pub tryptic_cterm_bonus: f64,
    /// Penalty per internal missed cleavage (a cleavage site not at the produced
    /// terminus, respecting the enzyme's restriction residue). 0 = off.
    pub tryptic_internal_penalty: f64,
    /// Trained node scorer (gradient-boosted trees). When set, graph node
    /// scores become the model's log-odds of a real cleavage site instead of the
    /// hand-tuned intensity sum. `None` = hand-tuned scoring.
    pub node_model: Option<Arc<GbdtModel>>,
    /// Trained edge scorer (gradient-boosted trees). When set, single-edge
    /// weights become the model's log-odds of a correct residue assignment.
    pub edge_model: Option<Arc<GbdtModel>>,
    /// Trained peptide reranker (Percolator-style). When set, k-best candidates
    /// are ordered by the model's log-odds of being the exact peptide, over
    /// path-level features, instead of the hand-tuned rerank score.
    pub rerank_model: Option<Arc<GbdtModel>>,
    /// Whole-path (CRF) scorer. When set it supplies the k-best candidates.
    pub crf: Option<Arc<crf::Crf>>,
    /// Node evidence from related spectra, used by the whole-path scorer and its reranker.
    pub groups: Option<Arc<group::GroupDb>>,
    /// Nodes borrowed from relatives: least weighted support and most per spectrum.
    pub borrow_min: f64,
    pub borrow_max: usize,
    /// Diverse k-best: max beam entries sharing one predecessor (0 = plain top-K).
    /// Forces structurally distinct candidates so the true path isn't crowded out
    /// by near-duplicates of a dominant high-scoring path.
    pub diversity_cap: usize,
    /// Trained fragment-intensity predictor (sequence → relative b/y intensity).
    /// When set, the reranker gains predicted-vs-observed intensity-correlation
    /// features, capturing local-sequence fragmentation effects that the
    /// node/edge scorers cannot (they have no sequence context).
    pub intensity_model: Option<Arc<GbdtModel>>,
    /// Two-stage rerank: cheaply pre-rank all k candidates by spectral score and
    /// run the (expensive) full reranker — including the intensity model — on only
    /// the top `rerank_topm`. Defaults to 32; 0 = rerank all. Smaller cuts trade
    /// candidate coverage for throughput.
    pub rerank_topm: usize,
    /// Novor-style refinement: after the reranker picks the top peptide, re-spell
    /// its ambiguous mass segments (spans between spectrally-supported cleavages)
    /// by local fragment evidence, fixing mass-equivalent near-misses the global
    /// reranker cannot separate (GA<->Q, adjacent transpositions).
    pub refine: bool,
    /// Refinement breadth: number of top candidates re-spelled + re-ranked.
    /// Defaults to 10. Increasing the breadth trades throughput for additional
    /// candidate refinement.
    pub refine_m: usize,
    /// Refinement gate: if the top-1/top-2 rerank margin ≥ this, refine only the
    /// top-1 (skip the multi-candidate pass). Defaults to 1.0;
    /// ∞ = always refine all `refine_m`.
    pub refine_gate: f64,
    /// Keep the unrefined top answer when the trained reranker scores it at least
    /// this much above the best refined one. `None`: always report the refined
    /// answer. Ignored without a reranker.
    pub refine_keep_margin: Option<f64>,
    /// Opt-in organism-aware reranking: k-mer set of a reference proteome.
    /// Candidates are penalized by `proteome_weight × (k-mers absent from the
    /// proteome)`, applied to the rerank score. Database-lookup-flavored — helps
    /// only when the sample is from (a homolog of) this proteome; off by default.
    pub proteome_kmers: Option<Arc<KmerSet>>,
    /// Penalty per proteome-absent k-mer (0 = off even if a set is supplied).
    pub proteome_weight: f64,
    /// How many of the internal-fragment and immonium features
    /// ([`crate::fragments::NAMES`]) the reranker reads, from the front. 0 = none.
    pub fragment_features: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            alphabet: Alphabet::standard(),
            model: IonModel::agnostic(),
            prep: PrepConfig::default(),
            scoring: ScoringConfig::default(),
            k: 5,
            min_peptide_confidence: 0.5,
            emit_tags: true,
            tag_min_len: 3,
            rerank: true,
            raw_rerank: false,
            aa_prior_weight: 0.0,
            tryptic_cterm_bonus: 0.0,
            tryptic_internal_penalty: 0.0,
            node_model: None,
            edge_model: None,
            rerank_model: None,
            crf: None,
            groups: None,
            borrow_min: 0.2,
            borrow_max: 30,
            diversity_cap: 0,
            intensity_model: None,
            rerank_topm: 32,
            refine: false,
            refine_m: 10,
            refine_gate: 1.0,
            refine_keep_margin: None,
            proteome_kmers: None,
            proteome_weight: 0.0,
            fragment_features: 0,
        }
    }
}

impl EngineConfig {
    /// Names of the reranker features this configuration produces, in order.
    pub fn rerank_feature_names(&self) -> Vec<String> {
        let mut names = rerank_feature_names(self.intensity_model.is_some());
        names.extend(crate::fragments::NAMES[..self.fragment_features].iter().map(|s| s.to_string()));
        names
    }

    /// Verify that the active feature configuration produces a feature vector the
    /// attached reranker can index. [`candidate_feature_vec`] appends the two
    /// intensity-correlation features only when an intensity model is set, so a
    /// model trained *with* that model but run *without* it yields a short vector
    /// and the GBDT indexes out of bounds — a panic on every spectrum. Catch it
    /// once, up front, with a message that names the mismatch.
    pub fn validate_rerank_features(&self) -> Result<(), String> {
        let Some(m) = self.rerank_model.as_deref() else {
            return Ok(());
        };
        let mut expected = self.rerank_feature_names();
        if self.groups.is_some() && m.feature_names.iter().any(|n| n.starts_with("group_")) {
            expected.extend(group_feature_names());
        }
        // Prefer an exact layout check when the model carries its training names
        // (also catches a same-length-but-reordered mismatch). Fall back to a
        // length check for older models without names.
        if !m.feature_names.is_empty() {
            if m.feature_names != expected {
                return Err(format!(
                    "reranker feature layout does not match this run: model trained on [{}] \
                     but this run produces [{}] (intensity_model={}); pass the \
                     matching --intensity-model (or the model it was trained for)",
                    m.feature_names.join(", "),
                    expected.join(", "),
                    self.intensity_model.is_some(),
                ));
            }
        } else if expected.len() < m.n_features {
            return Err(format!(
                "reranker expects {} features but this run produces only {} \
                 (intensity_model={}); the model was trained with an intensity model this \
                 run is missing — pass the matching --intensity-model",
                m.n_features,
                expected.len(),
                self.intensity_model.is_some(),
            ));
        }
        Ok(())
    }
}
