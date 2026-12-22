//! Streaming MGF (Mascot Generic Format) reader. No external dependencies — MGF
//! is line-oriented and trivial to parse, so we keep the core build lean.

use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

use dn_core::{Peak, Spectrum};

/// An iterator that yields one [`Spectrum`] per `BEGIN IONS`/`END IONS` block.
pub struct MgfReader<R: BufRead> {
    lines: io::Lines<R>,
}

impl MgfReader<BufReader<File>> {
    /// Open an MGF file for streaming.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        Ok(Self::new(BufReader::new(file)))
    }
}

impl<R: BufRead> MgfReader<R> {
    pub fn new(reader: R) -> Self {
        Self { lines: reader.lines() }
    }
}

impl<R: BufRead> Iterator for MgfReader<R> {
    type Item = io::Result<Spectrum>;

    fn next(&mut self) -> Option<Self::Item> {
        // Seek the next BEGIN IONS.
        loop {
            match self.lines.next()? {
                Ok(l) if l.trim().eq_ignore_ascii_case("BEGIN IONS") => break,
                Ok(_) => continue,
                Err(e) => return Some(Err(e)),
            }
        }

        let mut title = String::new();
        let mut precursor_mz = 0.0f64;
        let mut charge: u8 = 0;
        let mut seq: Option<String> = None;
        let mut peaks: Vec<Peak> = Vec::new();

        loop {
            let line = match self.lines.next() {
                Some(Ok(l)) => l,
                Some(Err(e)) => return Some(Err(e)),
                None => break, // truncated block; emit what we have
            };
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if t.eq_ignore_ascii_case("END IONS") {
                break;
            }
            if let Some(rest) = t.strip_prefix("TITLE=") {
                title = rest.to_string();
            } else if let Some(rest) = t.strip_prefix("PEPMASS=") {
                // "mz [intensity]"
                if let Some(tok) = rest.split_whitespace().next() {
                    precursor_mz = tok.parse().unwrap_or(0.0);
                }
            } else if let Some(rest) = t.strip_prefix("CHARGE=") {
                charge = parse_charge(rest);
            } else if let Some(rest) = t.strip_prefix("SEQ=") {
                seq = Some(rest.to_string());
            } else if t.starts_with(|c: char| c.is_ascii_digit() || c == '.' || c == '-' || c == '+') {
                let mut it = t.split_whitespace();
                if let (Some(mz), inten) = (it.next(), it.next()) {
                    if let Ok(mz) = mz.parse::<f64>() {
                        let intensity = inten.and_then(|s| s.parse::<f32>().ok()).unwrap_or(1.0);
                        peaks.push(Peak { mz, intensity });
                    }
                }
            }
            // Unknown header lines (RTINSECONDS, SCANS, etc.) are ignored.
        }

        if charge == 0 {
            charge = 2; // common default when CHARGE is absent
        }
        if title.is_empty() {
            title = format!("mz{precursor_mz:.4}");
        }
        let mut spectrum = Spectrum::new(title, precursor_mz, charge, peaks);
        spectrum.ground_truth = seq;
        Some(Ok(spectrum))
    }
}

/// Parse a charge token like "2+", "+2", "3", "-1".
fn parse_charge(s: &str) -> u8 {
    let s = s.trim();
    let digits: String = s.chars().filter(|c| c.is_ascii_digit()).collect();
    digits.parse::<u8>().unwrap_or(0)
}

/// Read all spectra from an MGF file into memory (convenience for small inputs).
pub fn read_mgf(path: impl AsRef<Path>) -> io::Result<Vec<Spectrum>> {
    MgfReader::open(path)?.collect()
}
