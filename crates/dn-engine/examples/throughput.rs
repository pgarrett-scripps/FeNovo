//! Throughput + accuracy smoke test on synthetic noisy spectra.
//!
//! Generates random tryptic-ish peptides, synthesizes their HCD spectra, adds
//! noise peaks and removes some signal, then sequences them in parallel and
//! reports spectra/s and top-1 (I/L-insensitive) recovery.
//!
//! Run with: `cargo run --release -p dn-engine --example throughput`

use std::time::Instant;

use dn_core::{Alphabet, IonModel, Peak};
use dn_engine::{sequence_all, EngineConfig};

/// Tiny deterministic LCG so the benchmark needs no `rand` dependency.
struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() >> 33) as usize % n
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn random_peptide(rng: &mut Lcg, alphabet: &Alphabet, len: usize) -> String {
    // Bias the terminus toward K/R to mimic tryptic peptides.
    let mut s: String = (0..len - 1)
        .map(|_| alphabet.residues[rng.below(alphabet.residues.len())].base)
        .collect();
    s.push(if rng.unit() < 0.5 { 'K' } else { 'R' });
    s
}

fn norm_il(s: &str) -> String {
    s.chars().map(|c| if c == 'I' { 'L' } else { c }).collect()
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(20_000);

    let alphabet = Alphabet::standard();
    let model = IonModel::hcd();
    let mut rng = Lcg(0x1234_5678_9abc_def0);

    println!("Generating {n} synthetic noisy spectra ...");
    let mut spectra = Vec::with_capacity(n);
    let mut truth = Vec::with_capacity(n);
    for _ in 0..n {
        let len = 7 + rng.below(8); // peptides of length 7..14
        let pep = random_peptide(&mut rng, &alphabet, len);
        let mut spec = match dn_core::synth::theoretical_spectrum(&pep, &alphabet, &model, 2) {
            Some(s) => s,
            None => continue,
        };
        // Drop ~15% of signal peaks (missing fragments).
        spec.peaks.retain(|_| rng.unit() > 0.15);
        // Add ~30% noise peaks uniformly across the m/z range.
        let n_noise = (spec.peaks.len() as f64 * 0.3) as usize;
        let max_mz = spec.precursor_mz * 2.0;
        for _ in 0..n_noise {
            spec.peaks.push(Peak { mz: 50.0 + rng.unit() * max_mz, intensity: 0.2 + rng.unit() as f32 * 0.5 });
        }
        spec.peaks.sort_by(|a, b| a.mz.partial_cmp(&b.mz).unwrap());
        spectra.push(spec);
        truth.push(pep);
    }

    let cfg = EngineConfig { model: IonModel::hcd(), k: 5, ..Default::default() };

    println!("Sequencing on {} threads ...", rayon::current_num_threads());
    let t0 = Instant::now();
    let results = sequence_all(&spectra, &cfg);
    let dt = t0.elapsed();

    let mut correct = 0usize;
    let mut any_candidate = 0usize;
    for (r, t) in results.iter().zip(&truth) {
        if let Some(b) = r.best() {
            any_candidate += 1;
            if norm_il(&b.peptide) == norm_il(t) {
                correct += 1;
            }
        }
    }

    let total = spectra.len();
    let rate = total as f64 / dt.as_secs_f64();
    println!("--------------------------------------------------");
    println!("spectra              : {total}");
    println!("time                 : {:.3}s", dt.as_secs_f64());
    println!("throughput           : {rate:.0} spectra/s");
    println!("with a candidate     : {any_candidate} ({:.1}%)", 100.0 * any_candidate as f64 / total as f64);
    println!("top-1 exact (I/L=)   : {correct} ({:.1}%)", 100.0 * correct as f64 / total as f64);
}
