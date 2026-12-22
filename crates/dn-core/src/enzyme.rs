//! Protease cleavage specification — drives the digest priors so they generalize
//! to any enzyme instead of being hard-wired to trypsin.
//!
//! FeNovo's digest priors (the reranker's terminal-site bonus / internal-missed-
//! cleavage penalty, and the peakless C-terminal anchor nodes) encode the
//! expectation that a peptide ends in a cleavage residue and rarely contains an
//! uncleaved internal site. Those rules are *enzyme-specific*: trypsin cleaves
//! C-terminal to K/R (unless followed by P), Lys-C only at K, Asp-N N-terminal to
//! D. An [`EnzymeSpec`] captures (sites, side, restriction) so the same priors
//! work for whichever protease produced the sample.
//!
//! Setting the prior weights to 0 (or passing a non-specific enzyme) disables the
//! digest assumption entirely — the correct mode for non-enzymatic / unknown
//! digests.

/// Which terminus the enzyme's cut produces in the resulting peptides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CleavageSide {
    /// Cleave C-terminal to the site residue (trypsin, Lys-C, Arg-C, Glu-C).
    C,
    /// Cleave N-terminal to the site residue (Asp-N, Lys-N).
    N,
}

/// A protease's cleavage rule.
#[derive(Debug, Clone, PartialEq)]
pub struct EnzymeSpec {
    /// Residues the enzyme cleaves at (e.g. `['K','R']` for trypsin).
    pub sites: Vec<char>,
    /// Terminus produced by the cut.
    pub side: CleavageSide,
    /// Residue that blocks cleavage when it sits on the cut side of a site
    /// (trypsin: a `P` immediately after K/R suppresses the cut). `None` = no
    /// restriction.
    pub restrict: Option<char>,
}

impl Default for EnzymeSpec {
    fn default() -> Self {
        Self::trypsin()
    }
}

impl EnzymeSpec {
    /// Non-specific digest: no cleavage sites, so every digest prior is inert
    /// (terminal/missed-cleavage counts are 0 and no anchor nodes are inserted),
    /// regardless of the configured prior weights. The correct setting for
    /// non-enzymatic or unknown-digest samples.
    pub fn nonspecific() -> Self {
        Self { sites: Vec::new(), side: CleavageSide::C, restrict: None }
    }

    /// Trypsin: cleave C-terminal to K/R, not before P.
    pub fn trypsin() -> Self {
        Self { sites: vec!['K', 'R'], side: CleavageSide::C, restrict: Some('P') }
    }

    /// Trypsin/P: cleave C-terminal to K/R *including* before proline (no
    /// restriction) — the setting used when the sample was digested with a
    /// trypsin that ignores the classic K/R-P suppression rule.
    pub fn trypsin_p() -> Self {
        Self { sites: vec!['K', 'R'], side: CleavageSide::C, restrict: None }
    }

    /// Lys-C: cleave C-terminal to K.
    pub fn lys_c() -> Self {
        Self { sites: vec!['K'], side: CleavageSide::C, restrict: None }
    }

    /// Glu-C (V8, ammonium bicarbonate): cleave C-terminal to E.
    pub fn glu_c() -> Self {
        Self { sites: vec!['E'], side: CleavageSide::C, restrict: None }
    }

    /// Asp-N: cleave N-terminal to D.
    pub fn asp_n() -> Self {
        Self { sites: vec!['D'], side: CleavageSide::N, restrict: None }
    }

    /// Chymotrypsin (high specificity): cleave C-terminal to F/Y/W, not before P.
    pub fn chymotrypsin() -> Self {
        Self { sites: vec!['F', 'Y', 'W'], side: CleavageSide::C, restrict: Some('P') }
    }

    /// Look up a named enzyme (case-insensitive). Accepts common aliases.
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "trypsin" => Some(Self::trypsin()),
            "trypsin/p" | "trypsin_p" | "trypsinp" => Some(Self::trypsin_p()),
            "lys-c" | "lysc" | "lys_c" => Some(Self::lys_c()),
            "glu-c" | "gluc" | "glu_c" | "v8" => Some(Self::glu_c()),
            "asp-n" | "aspn" | "asp_n" => Some(Self::asp_n()),
            "chymotrypsin" | "chymo" => Some(Self::chymotrypsin()),
            "none" | "nonspecific" | "non-specific" | "unspecific" => None,
            _ => None,
        }
    }

    /// Build from an explicit residue string (e.g. `"KR"`) cleaving on `side`,
    /// with an optional restriction residue. Empty `cleave_at` yields `None`
    /// (non-specific). Mirrors Sage's `enzyme.cleave_at` / `enzyme.restrict`.
    pub fn from_sites(cleave_at: &str, side: CleavageSide, restrict: Option<char>) -> Option<Self> {
        let sites: Vec<char> = cleave_at.chars().filter(|c| c.is_ascii_alphabetic()).collect();
        if sites.is_empty() {
            return None;
        }
        Some(Self { sites, side, restrict })
    }

    /// Is `c` one of this enzyme's cleavage-site residues?
    #[inline]
    pub fn is_site(&self, c: char) -> bool {
        self.sites.contains(&c)
    }

    /// Digest-consistency counts over a sequence of base residues, generalizing
    /// the old tryptic `(cterm_is_KR, internal_KR_not_before_P)`:
    ///
    /// * `terminal`: 1 if the residue at the enzyme's produced terminus is a
    ///   cleavage site (the expected, "fully cleaved" ending), else 0.
    /// * `internal`: number of *internal* cleavage sites that were not cut
    ///   (missed cleavages), respecting the restriction residue.
    ///
    /// For a C-side enzyme the produced terminus is the C-terminus (last residue)
    /// and an internal site at position `i` is uncut unless the next residue is
    /// the restriction residue. For an N-side enzyme it is the N-terminus (first
    /// residue) and the restriction residue is checked on the preceding position.
    pub fn cleavage_counts(&self, residues: &[char]) -> (usize, usize) {
        if residues.is_empty() {
            return (0, 0);
        }
        let n = residues.len();
        match self.side {
            CleavageSide::C => {
                let terminal = usize::from(self.is_site(residues[n - 1]));
                let mut internal = 0;
                for i in 0..n - 1 {
                    if self.is_site(residues[i]) && Some(residues[i + 1]) != self.restrict {
                        internal += 1;
                    }
                }
                (terminal, internal)
            }
            CleavageSide::N => {
                let terminal = usize::from(self.is_site(residues[0]));
                let mut internal = 0;
                for i in 1..n {
                    if self.is_site(residues[i]) && Some(residues[i - 1]) != self.restrict {
                        internal += 1;
                    }
                }
                (terminal, internal)
            }
        }
    }
}
