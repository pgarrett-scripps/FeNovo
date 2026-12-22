//! Post-translational modification model.
//!
//! Mirrors Sage's configuration: `static_mods` (always applied) and
//! `variable_mods` (optional, expand the residue alphabet). Modification targets
//! use Sage's position syntax:
//!
//! - `"X"`   — residue X (anywhere)
//! - `"^"`   — peptide N-terminus (any residue);   `"^X"` — residue X at peptide N-term
//! - `"$"`   — peptide C-terminus (any residue);   `"$X"` — residue X at peptide C-term
//! - `"["`   — protein N-terminus;                 `"[X"` — residue X at protein N-term
//! - `"]"`   — protein C-terminus;                 `"]X"` — residue X at protein C-term
//!
//! In *de novo* mode there is no protein context, so protein-terminal targets
//! are treated like peptide-terminal ones. Residue-specific terminal variable
//! mods are parsed but not yet applied (see [`ModConfig::warnings`]).

/// Where a modification applies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModTarget {
    Residue(char),
    PeptideNTerm(Option<char>),
    PeptideCTerm(Option<char>),
    ProteinNTerm(Option<char>),
    ProteinCTerm(Option<char>),
}

impl ModTarget {
    /// Parse a Sage-style modification key.
    pub fn parse(key: &str) -> Option<ModTarget> {
        let mut chars = key.chars();
        let first = chars.next()?;
        let rest: String = chars.collect();
        let res = rest.chars().next();
        match first {
            '^' => Some(ModTarget::PeptideNTerm(res)),
            '$' => Some(ModTarget::PeptideCTerm(res)),
            '[' => Some(ModTarget::ProteinNTerm(res)),
            ']' => Some(ModTarget::ProteinCTerm(res)),
            c if c.is_ascii_alphabetic() && rest.is_empty() => Some(ModTarget::Residue(c)),
            _ => None,
        }
    }

    /// True for any N-terminal target (peptide or protein).
    pub fn is_nterm(&self) -> bool {
        matches!(self, ModTarget::PeptideNTerm(_) | ModTarget::ProteinNTerm(_))
    }
    /// True for any C-terminal target (peptide or protein).
    pub fn is_cterm(&self) -> bool {
        matches!(self, ModTarget::PeptideCTerm(_) | ModTarget::ProteinCTerm(_))
    }
    /// The residue this target is restricted to, if any.
    pub fn residue(&self) -> Option<char> {
        match *self {
            ModTarget::Residue(c) => Some(c),
            ModTarget::PeptideNTerm(c)
            | ModTarget::PeptideCTerm(c)
            | ModTarget::ProteinNTerm(c)
            | ModTarget::ProteinCTerm(c) => c,
        }
    }
}

/// A single modification: a target and a mass delta (Da).
#[derive(Debug, Clone, Copy)]
pub struct ModSpec {
    pub target: ModTarget,
    pub mass: f64,
}

/// The complete modification configuration.
#[derive(Debug, Clone, Default)]
pub struct ModConfig {
    pub static_mods: Vec<ModSpec>,
    pub variable_mods: Vec<ModSpec>,
    /// Upper bound on simultaneous variable mods (kept for config parity; not
    /// enforced in de novo, where each position is decided independently).
    pub max_variable_mods: usize,
}

impl ModConfig {
    /// Net fixed mass added at the peptide N-terminus (sum of any-residue static
    /// N-terminal mods). Applied as a coordinate shift during sequencing.
    pub fn static_nterm_shift(&self) -> f64 {
        self.static_mods
            .iter()
            .filter(|m| m.target.is_nterm() && m.target.residue().is_none())
            .map(|m| m.mass)
            .sum()
    }

    /// Net fixed mass added at the peptide C-terminus.
    pub fn static_cterm_shift(&self) -> f64 {
        self.static_mods
            .iter()
            .filter(|m| m.target.is_cterm() && m.target.residue().is_none())
            .map(|m| m.mass)
            .sum()
    }

    /// Residue static mods as (residue, summed delta).
    pub fn residue_static(&self) -> Vec<(char, f64)> {
        sum_by_residue(self.static_mods.iter().filter_map(|m| match m.target {
            ModTarget::Residue(c) => Some((c, m.mass)),
            _ => None,
        }))
    }

    /// Residue variable mods as (residue, delta) — each becomes a new alphabet
    /// entry. Duplicate (residue, delta) pairs are de-duplicated.
    pub fn residue_variable(&self) -> Vec<(char, f64)> {
        let mut v: Vec<(char, f64)> = self
            .variable_mods
            .iter()
            .filter_map(|m| match m.target {
                ModTarget::Residue(c) => Some((c, m.mass)),
                _ => None,
            })
            .collect();
        v.dedup_by(|a, b| a.0 == b.0 && (a.1 - b.1).abs() < 1e-9);
        v
    }

    /// Human-readable warnings about config features not fully applied in de
    /// novo mode (e.g. residue-specific terminal variable mods).
    pub fn warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        for m in &self.variable_mods {
            if m.target.is_nterm() || m.target.is_cterm() {
                out.push(format!(
                    "terminal variable mod {:?} (+{:.4}) is parsed but not applied in de novo mode (only fixed terminal mods shift fragment masses)",
                    m.target, m.mass
                ));
            }
        }
        out
    }
}

fn sum_by_residue(it: impl Iterator<Item = (char, f64)>) -> Vec<(char, f64)> {
    let mut acc: Vec<(char, f64)> = Vec::new();
    for (c, m) in it {
        if let Some(e) = acc.iter_mut().find(|e| e.0 == c) {
            e.1 += m;
        } else {
            acc.push((c, m));
        }
    }
    acc
}
