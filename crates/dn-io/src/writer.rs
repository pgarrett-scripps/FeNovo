//! Tab-separated results writer.

use std::io::{self, Write};

use dn_core::{ResultKind, SequencingResult};

/// Write a TSV header for de novo results.
pub fn write_header<W: Write>(w: &mut W) -> io::Result<()> {
    writeln!(
        w,
        "spectrum_id\tprecursor_mz\tprecursor_z\trank\tkind\tpeptide\tscore\tconfidence\tn_gap\tc_gap\tresidue_confidence"
    )
}

/// Write all candidates of one spectrum as TSV rows.
pub fn write_result<W: Write>(w: &mut W, r: &SequencingResult) -> io::Result<()> {
    for (rank, c) in r.candidates.iter().enumerate() {
        let (kind, n_gap, c_gap) = match c.kind {
            ResultKind::FullPeptide => ("peptide", 0.0, 0.0),
            ResultKind::Tag { n_term_gap, c_term_gap } => ("tag", n_term_gap, c_term_gap),
        };
        // Per-residue confidence aligned to the peptide's residues (N->C),
        // comma-separated; empty when none was computed (e.g. tags).
        let rc = c
            .residue_confidence
            .iter()
            .map(|v| format!("{v:.3}"))
            .collect::<Vec<_>>()
            .join(",");
        writeln!(
            w,
            "{}\t{:.5}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}",
            r.spectrum_id,
            r.precursor_mz,
            r.precursor_charge,
            rank + 1,
            kind,
            c.peptide,
            c.score,
            c.confidence,
            n_gap,
            c_gap,
            rc,
        )?;
    }
    Ok(())
}
