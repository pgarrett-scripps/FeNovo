//! Shared output vocabulary: what a de novo run produces per spectrum.

/// Whether a candidate spans the whole peptide or is a partial tag.
#[derive(Debug, Clone, PartialEq)]
pub enum ResultKind {
    /// A full-length candidate from N- to C-terminus.
    FullPeptide,
    /// A partial sequence tag, with the unexplained residue-mass gaps flanking
    /// it on the N- and C-terminal sides.
    Tag { n_term_gap: f64, c_term_gap: f64 },
}

/// One candidate sequence for a spectrum.
#[derive(Debug, Clone)]
pub struct Candidate {
    /// Sequence in N->C order (I/L not disambiguated).
    pub peptide: String,
    /// Combined score (higher is better).
    pub score: f64,
    /// Normalized confidence in [0, 1].
    pub confidence: f64,
    /// Per-residue local confidence in [0, 1], aligned to `peptide`.
    pub residue_confidence: Vec<f32>,
    pub kind: ResultKind,
}

/// All candidates for a single spectrum.
#[derive(Debug, Clone)]
pub struct SequencingResult {
    pub spectrum_id: String,
    pub precursor_mz: f64,
    pub precursor_charge: u8,
    /// Candidates, best first.
    pub candidates: Vec<Candidate>,
}

impl SequencingResult {
    pub fn best(&self) -> Option<&Candidate> {
        self.candidates.first()
    }
}
