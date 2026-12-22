//! Amino-acid residue masses and the residue alphabet used to build edges.
//!
//! With PTMs, the alphabet is no longer just 20 characters: static mods shift a
//! residue's mass in place, and each variable mod adds an extra entry (e.g. an
//! oxidized methionine `M[+15.9949]` alongside the unmodified `M`). Edges in the
//! spectrum graph reference alphabet entries by index, so a path can spell
//! modified residues.

use crate::mods::ModConfig;

/// Base (unmodified) monoisotopic residue masses for the 20 standard residues.
const BASE: &[(char, f64)] = &[
    ('G', 57.021_463_724),
    ('A', 71.037_113_787),
    ('S', 87.032_028_409),
    ('P', 97.052_763_851),
    ('V', 99.068_413_915),
    ('T', 101.047_678_473),
    ('C', 103.009_184_785),
    ('L', 113.084_064_015),
    ('I', 113.084_064_015),
    ('N', 114.042_927_446),
    ('D', 115.026_943_031),
    ('Q', 128.058_577_510),
    ('K', 128.094_963_016),
    ('E', 129.042_593_095),
    ('M', 131.040_484_605),
    ('H', 137.058_911_861),
    ('F', 147.068_413_915),
    ('R', 156.101_111_026),
    ('Y', 163.063_328_537),
    ('W', 186.079_312_952),
];

/// One alphabet entry: a (possibly modified) residue.
#[derive(Debug, Clone, PartialEq)]
pub struct Residue {
    /// Display symbol, e.g. `"A"`, `"C"` (static-modded), `"M[+15.9949]"`.
    pub symbol: String,
    /// Monoisotopic residue mass *including* any modification, Da.
    pub mass: f64,
    /// Underlying amino acid.
    pub base: char,
    /// Variable-modification delta, if this entry is a variable mod.
    pub modification: Option<f64>,
}

impl Residue {
    fn unmodified(base: char, mass: f64) -> Self {
        Residue { symbol: base.to_string(), mass, base, modification: None }
    }
    fn variable(base: char, base_mass: f64, delta: f64) -> Self {
        Residue {
            symbol: format!("{base}[{delta:+.4}]"),
            mass: base_mass + delta,
            base,
            modification: Some(delta),
        }
    }
}

/// Background amino-acid frequencies (UniProt/SwissProt averages, ~vertebrate
/// proteomes), as fractions summing to ≈1. Used as a unigram sequence prior.
const BACKGROUND_FREQ: &[(char, f64)] = &[
    ('A', 0.0825), ('R', 0.0553), ('N', 0.0406), ('D', 0.0546), ('C', 0.0138),
    ('Q', 0.0393), ('E', 0.0672), ('G', 0.0707), ('H', 0.0227), ('I', 0.0591),
    ('L', 0.0966), ('K', 0.0580), ('M', 0.0241), ('F', 0.0386), ('P', 0.0474),
    ('S', 0.0665), ('T', 0.0536), ('W', 0.0110), ('Y', 0.0292), ('V', 0.0687),
];

/// Natural log of a residue's background frequency (a unigram prior term).
/// Unknown characters get a small default (treated as rare).
pub fn background_log_prob(base: char) -> f64 {
    BACKGROUND_FREQ
        .iter()
        .find(|(c, _)| *c == base)
        .map(|(_, f)| f.ln())
        .unwrap_or((0.005f64).ln())
}

/// A residue as spelled along a search path: its display symbol and mass.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidueLabel {
    pub symbol: String,
    pub mass: f64,
}

impl From<&Residue> for ResidueLabel {
    fn from(r: &Residue) -> Self {
        ResidueLabel { symbol: r.symbol.clone(), mass: r.mass }
    }
}

/// The residue alphabet used during search.
#[derive(Debug, Clone)]
pub struct Alphabet {
    /// Entries sorted ascending by mass.
    pub residues: Vec<Residue>,
    pub min_mass: f64,
    pub max_mass: f64,
}

impl Alphabet {
    fn finalize(mut residues: Vec<Residue>) -> Self {
        residues.sort_by(|a, b| a.mass.partial_cmp(&b.mass).unwrap());
        let min_mass = residues.first().map(|r| r.mass).unwrap_or(0.0);
        let max_mass = residues.last().map(|r| r.mass).unwrap_or(0.0);
        Self { residues, min_mass, max_mass }
    }

    /// The standard, unmodified 20-residue alphabet.
    pub fn standard() -> Self {
        let residues = BASE.iter().map(|&(c, m)| Residue::unmodified(c, m)).collect();
        Self::finalize(residues)
    }

    /// Build an alphabet from a [`ModConfig`]: static mods shift base masses,
    /// variable mods add extra entries.
    pub fn from_mods(mods: &ModConfig) -> Self {
        let static_shifts = mods.residue_static();
        // Base residues with static shifts folded in.
        let mut base_mass: Vec<(char, f64)> = BASE.to_vec();
        for (c, delta) in &static_shifts {
            for e in base_mass.iter_mut().filter(|e| e.0 == *c) {
                e.1 += delta;
            }
        }
        let mut residues: Vec<Residue> =
            base_mass.iter().map(|&(c, m)| Residue::unmodified(c, m)).collect();

        // Variable mods: one extra entry per (residue, delta), stacked on the
        // (already static-shifted) base mass.
        for (c, delta) in mods.residue_variable() {
            if let Some(&(_, base_m)) = base_mass.iter().find(|e| e.0 == c) {
                residues.push(Residue::variable(c, base_m, delta));
            }
        }
        Self::finalize(residues)
    }

    /// The unmodified entry for a base residue character (for synth / tests).
    pub fn base_residue(&self, c: char) -> Option<&Residue> {
        self.residues.iter().find(|r| r.base == c && r.modification.is_none())
    }

    /// Total *unmodified* residue mass of a peptide string (sum of base residue
    /// masses, no water). `None` if any character is unknown.
    pub fn residue_sum(&self, peptide: &str) -> Option<f64> {
        peptide.chars().map(|c| self.base_residue(c).map(|r| r.mass)).sum()
    }
}
