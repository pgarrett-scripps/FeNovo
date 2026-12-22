//! Properties the refinement stage must hold.
//!
//! Refinement re-spells the ambiguous mass segments of an already-chosen
//! peptide. It is the largest post-tolerance accuracy lever, and it is the one
//! stage that can emit a sequence the k-best search never produced — so it is
//! also the one that can silently invent a mass-unbalanced peptide. These tests
//! pin the two things it must never do: break mass balance, and degrade a
//! spectrum that was already sequenced correctly.

use dn_core::{Alphabet, IonModel};
use dn_engine::{sequence_one, EngineConfig};

const PEPTIDES: [&str; 6] =
    ["PEPTIDER", "SAMPLERGK", "ELVISLIVESK", "AGGQTVSK", "LNQDGAVLR", "YFDSTMPK"];

fn config(refine: bool) -> EngineConfig {
    EngineConfig { model: IonModel::hcd(), refine, ..Default::default() }
}

fn il_norm(s: &str) -> String {
    s.chars().map(|c| if c == 'I' { 'L' } else { c }).collect()
}

/// Sum the residue masses of a reported peptide, resolving `X[+mass]` mods.
fn residue_sum(peptide: &str, alphabet: &Alphabet) -> f64 {
    let mut total = 0.0;
    let mut chars = peptide.chars().peekable();
    while let Some(c) = chars.next() {
        let mut base = alphabet.base_residue(c).map(|r| r.mass).unwrap_or(0.0);
        if chars.peek() == Some(&'[') {
            let mut num = String::new();
            for m in chars.by_ref() {
                if m == ']' {
                    break;
                }
                num.push(m);
            }
            base += num.trim_start_matches('+').parse::<f64>().unwrap_or(0.0);
        }
        total += base;
    }
    total
}

/// Whatever refinement re-spells must still sum to the precursor's residue mass.
/// A segment re-speller that drops or duplicates mass would otherwise produce a
/// confident, plausible, and impossible peptide.
#[test]
fn refined_peptides_stay_mass_balanced() {
    let alphabet = Alphabet::standard();
    let cfg = config(true);
    for pep in PEPTIDES {
        let spec = dn_core::synth::theoretical_spectrum(pep, &alphabet, &cfg.model, 2).unwrap();
        let expected = cfg.model.total_residue_mass(spec.precursor_neutral_mass());
        let res = sequence_one(&spec, &cfg);
        let best = res.best().unwrap_or_else(|| panic!("no candidate for {pep}"));
        let got = residue_sum(&best.peptide, &alphabet);
        assert!(
            (got - expected).abs() < 0.05,
            "{pep}: refined to {} summing to {got:.4}, precursor wants {expected:.4}",
            best.peptide
        );
    }
}

/// On clean spectra the search is already right, so refinement must be a no-op.
/// If it starts "fixing" correct answers, accuracy falls without any config
/// change to point at.
#[test]
fn refinement_does_not_degrade_clean_spectra() {
    let alphabet = Alphabet::standard();
    for pep in PEPTIDES {
        let off = config(false);
        let spec = dn_core::synth::theoretical_spectrum(pep, &alphabet, &off.model, 2).unwrap();
        let plain = sequence_one(&spec, &off).best().map(|c| il_norm(&c.peptide));
        let refined = sequence_one(&spec, &config(true)).best().map(|c| il_norm(&c.peptide));
        assert_eq!(plain, refined, "refinement changed the call for the clean spectrum {pep}");
        assert_eq!(refined.as_deref(), Some(il_norm(pep).as_str()), "{pep} not recovered");
    }
}

/// Refinement breadth is a speed/accuracy dial, not a correctness knob: varying
/// it must not break mass balance or lose an already-correct clean call.
#[test]
fn refinement_breadth_is_a_dial_not_a_correctness_knob() {
    let alphabet = Alphabet::standard();
    for m in [1usize, 5, 10, 20] {
        let cfg = EngineConfig { refine_m: m, refine_gate: f64::INFINITY, ..config(true) };
        for pep in PEPTIDES {
            let spec = dn_core::synth::theoretical_spectrum(pep, &alphabet, &cfg.model, 2).unwrap();
            let res = sequence_one(&spec, &cfg);
            let best = res.best().expect("a candidate");
            assert_eq!(il_norm(&best.peptide), il_norm(pep), "refine_m={m} lost {pep}");
        }
    }
}

/// Every reported candidate carries a confidence in [0, 1]; downstream
/// thresholding (the precision-coverage curve) depends on it.
#[test]
fn confidences_are_probabilities() {
    let alphabet = Alphabet::standard();
    let cfg = config(true);
    for pep in PEPTIDES {
        let spec = dn_core::synth::theoretical_spectrum(pep, &alphabet, &cfg.model, 2).unwrap();
        for c in &sequence_one(&spec, &cfg).candidates {
            assert!(
                (0.0..=1.0).contains(&c.confidence),
                "{pep}: confidence {} out of range",
                c.confidence
            );
        }
    }
}
