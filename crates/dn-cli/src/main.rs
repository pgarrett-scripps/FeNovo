//! `fenovo` — command-line interface for FeNovo.

// mimalloc: the pipeline is allocation-heavy (per-spectrum graph/candidate/feature
// Vecs); a multi-thread-friendly allocator cuts cross-core allocator contention.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand};
use dn_core::Alphabet;
use dn_engine::{sequence_all, sequence_one, EngineConfig};
use dn_io::{read_mgf, write_header, write_result};

mod args;
mod bench;

use args::{EngineArgs, ModelArgs, Preset, PriorArgs};

#[derive(Parser)]
#[command(name = "denovo", version, about = "Ultra-fast non-ML de novo peptide sequencing")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Sequence spectra from an MGF file.
    Run(RunArgs),
    /// Sequence a synthetic spectrum from a known peptide (no input file).
    Demo(DemoArgs),
    /// Write synthetic spectra to an MGF file (for testing / demos).
    GenMgf(GenMgfArgs),
    /// Benchmark accuracy against an annotated MGF (SEQ= ground truth).
    Bench(BenchArgs),
    /// Convert any supported input (.raw / .d / .mzML / .mgf) to MGF, preserving the
    /// spectrum id as the TITLE (e.g. `index=N` for Bruker .d).
    Convert(ConvertArgs),
    /// Score supplied sequences on each spectrum beside its own candidates.
    Exchange(ExchangeArgs),
    /// Dump labelled node-scorer training data (CSV) from an annotated MGF.
    TrainDump(TrainDumpArgs),
}


#[derive(Parser)]
struct RunArgs {
    /// Input files: MGF, Thermo .raw, Bruker .d folders or mzML.
    /// Runs given together can share evidence with --related, so give replicates and
    /// fractions of one sample together. With several, ids become `file|id`.
    #[arg(short, long, num_args = 1.., required = true)]
    input: Vec<PathBuf>,
    /// Output TSV file (stdout if omitted).
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Folder of models that use related spectra (crf.txt, rerank.json, confidence.txt,
    /// optional share.txt): spectra of the same peptide share fragment evidence and vote.
    #[arg(long)]
    related: Option<PathBuf>,
    /// With --related: share fragment evidence, but let every spectrum answer for itself.
    #[arg(long, requires = "related", default_value_t = false)]
    no_voting: bool,
    /// Correct precursor masses first, per input file and without labels: the m/z drift, and
    /// for Bruker .d input also wrong isotope picks, checked against MS1. For timsTOF data.
    #[arg(long, default_value_t = false)]
    fix_precursor: bool,
    #[command(flatten)]
    engine: EngineArgs,
    #[command(flatten)]
    models: ModelArgs,
    #[command(flatten)]
    priors: PriorArgs,
}

#[derive(Parser)]
struct DemoArgs {
    /// Peptide to synthesize and re-sequence.
    #[arg(long, default_value = "PEPTIDER")]
    peptide: String,
    /// Fragmentation preset.
    #[arg(long, value_enum, default_value = "hcd")]
    preset: Preset,
    /// Precursor charge for the synthetic spectrum.
    #[arg(long, default_value_t = 2)]
    charge: u8,
}

#[derive(Parser)]
struct GenMgfArgs {
    /// Output MGF path.
    #[arg(short, long)]
    output: PathBuf,
    /// Peptides to synthesize (repeat the flag, or comma-separate).
    #[arg(long, value_delimiter = ',', default_value = "PEPTIDER,SAMPLERGK,ELVISLIVESK")]
    peptides: Vec<String>,
    /// Fragmentation preset.
    #[arg(long, value_enum, default_value = "hcd")]
    preset: Preset,
    /// Precursor charge.
    #[arg(long, default_value_t = 2)]
    charge: u8,
}

#[derive(Parser)]
struct BenchArgs {
    /// Annotated MGF (each spectrum has a SEQ= ground-truth line).
    #[arg(short, long)]
    input: PathBuf,
    /// Only benchmark the first N spectra (0 = all).
    #[arg(long, default_value_t = 0)]
    limit: usize,
    /// Also compute the (expensive) graph-reconstructability ceiling.
    #[arg(long, default_value_t = false)]
    reconstruct: bool,
    /// Also break down top-1 path node provenance (complementary vs single-hyp).
    #[arg(long, default_value_t = false)]
    provenance: bool,
    /// Also measure neutral-loss recovery of missing cleavages.
    #[arg(long, default_value_t = false)]
    neutral_loss: bool,
    /// Also calibrate per-residue bidirectional consensus (AA accuracy by
    /// two-ladder support bucket: both / single / neither).
    #[arg(long, default_value_t = false)]
    consensus: bool,
    /// Also split beam-loss spectra by why the true path missed the top-k
    /// (evicted / outranked / not-formable). Implies --reconstruct.
    #[arg(long, default_value_t = false)]
    true_path: bool,
    /// Diagnostic control for --true-path: emit every bridge candidate inside
    /// the tolerance window and do not let a matched single residue suppress
    /// pair/triple edges for the same gap. Separates "no cleavage node" from
    /// "the builder discarded the edge" in the not-formable bucket. Floods the
    /// graph with decoys; never use for a reported accuracy number.
    #[arg(long, default_value_t = false)]
    keep_all_bridges: bool,
    /// Diagnostic for --true-path: exhaustively enumerate graph paths on a
    /// seeded sample of this many not-formable (and, as a control, formable)
    /// beam-loss spectra, checking the formability test's not-formable calls.
    #[arg(long, default_value_t = 0)]
    enum_check: usize,
    /// Seed for the --enum-check sample.
    #[arg(long, default_value_t = 26)]
    enum_seed: u64,
    /// JSON output for --enum-check.
    #[arg(long, default_value = "enum_check.json")]
    enum_out: PathBuf,
    /// Run target-decoy FDR analysis (validated against ground truth).
    #[arg(long, default_value_t = false)]
    fdr: bool,
    /// Oracle diagnostic: score nodes by ground truth, measure graph+DP ceiling.
    #[arg(long, default_value_t = false)]
    oracle: bool,
    /// Decoy spectra per target for --fdr (best-of-N).
    #[arg(long, default_value_t = 1)]
    decoys: usize,
    /// Fraction of peaks to remove/replace when building a decoy spectrum.
    #[arg(long, default_value_t = 0.4)]
    decoy_removal: f64,
    #[command(flatten)]
    engine: EngineArgs,
    #[command(flatten)]
    models: ModelArgs,
    #[command(flatten)]
    priors: PriorArgs,
}

#[derive(Parser)]
struct TrainDumpArgs {
    /// Annotated MGF (each spectrum has a SEQ= ground-truth line).
    #[arg(short, long)]
    input: PathBuf,
    /// Output CSV path (label + feature columns).
    #[arg(short, long)]
    output: PathBuf,
    /// Only use the first N spectra (0 = all).
    #[arg(long, default_value_t = 0)]
    limit: usize,
    /// Dump edge (residue) features instead of node (cleavage-site) features.
    #[arg(long, default_value_t = false)]
    edges: bool,
    /// Dump candidate (peptide reranker) features. Needs --model (node scorer)
    /// so candidates match inference.
    #[arg(long, default_value_t = false)]
    candidates: bool,
    /// With --candidates: also dump the internal-fragment and immonium features.
    #[arg(long, default_value_t = false)]
    fragments: bool,
    /// Dump fragment-intensity training rows (local sequence → observed intensity).
    #[arg(long, default_value_t = false)]
    intensity: bool,
    /// Keep this fraction of negative (label=0) rows; positives always kept.
    /// Bounds CSV size on large training sets. 1.0 = keep all.
    #[arg(long, default_value_t = 1.0)]
    neg_frac: f64,
    #[command(flatten)]
    engine: EngineArgs,
    #[command(flatten)]
    models: ModelArgs,
    #[command(flatten)]
    priors: PriorArgs,
}




/// Read spectra from an input path: MGF by its extension, anything else by content.
fn read_spectra(input: &Path) -> io::Result<Vec<dn_core::Spectrum>> {
    if input.extension().is_some_and(|e| e.eq_ignore_ascii_case("mgf")) { read_mgf(input) } else { read_raw(input) }
}

#[cfg(feature = "raw")]
fn read_raw(input: &Path) -> io::Result<Vec<dn_core::Spectrum>> {
    dn_io::read_raw(input).map_err(io::Error::other)
}
#[cfg(not(feature = "raw"))]
fn read_raw(_: &Path) -> io::Result<Vec<dn_core::Spectrum>> {
    Err(io::Error::new(io::ErrorKind::Unsupported, "input other than .mgf requires building with `--features raw`"))
}

/// Second precursor masses of a Bruker run as (position in `spectra`, m/z, score gap).
#[cfg(feature = "raw")]
fn second_masses(input: &Path, spectra: &[dn_core::Spectrum]) -> io::Result<Vec<(usize, f64, f64)>> {
    if !input.join("analysis.tdf").is_file() { return Ok(Vec::new()); }
    let m = dn_io::ms1::second_masses(input).map_err(io::Error::other)?;
    // The reader names a spectrum by its precursor's position.
    let at = |s: &dn_core::Spectrum| s.id.rsplit_once("index=")?.1.parse::<usize>().ok();
    Ok(spectra.iter().enumerate().filter_map(|(i, s)| { let x = m.get(at(s)?).copied()??; Some((i, x.mz, x.gap)) }).collect())
}
#[cfg(not(feature = "raw"))]
fn second_masses(_: &Path, _: &[dn_core::Spectrum]) -> io::Result<Vec<(usize, f64, f64)>> {
    Ok(Vec::new())
}

fn run(args: RunArgs) -> io::Result<()> {
    let mut cfg = args.engine.build(Preset::Agnostic)?;
    if let Some(p) = &args.engine.config {
        eprintln!("Loaded config from {}", p.display());
    }
    args.models.attach(&mut cfg)?;
    args.priors.apply(&mut cfg)?;
    let related = args.related.as_deref().map(|d| dn_engine::related::RelatedModels::load(d, &cfg)).transpose()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;

    let mut runs = Vec::new();
    for p in &args.input {
        eprintln!("Reading {} ...", p.display());
        runs.push(read_spectra(p)?);
    }
    if runs.len() > 1 {
        let name = |p: &PathBuf| p.file_stem().unwrap_or(p.as_os_str()).to_string_lossy().into_owned();
        let names: Vec<String> = args.input.iter().map(name).collect();
        if (1..names.len()).any(|i| names[..i].contains(&names[i])) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "input files need different names"));
        }
        for (r, n) in runs.iter_mut().zip(&names) { for s in r { s.id = format!("{n}|{}", s.id); } }
    }
    eprintln!("Loaded {} spectra; sequencing on {} threads ...", runs.iter().map(Vec::len).sum::<usize>(), rayon::current_num_threads());

    let t0 = Instant::now();
    if args.fix_precursor {
        if cfg.crf.is_none() || cfg.rerank_model.is_none() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "--fix-precursor needs --crf-model and --rerank-model"));
        }
        for (r, p) in runs.iter_mut().zip(&args.input) {
            let drift = dn_engine::drift::precursor_drift(r, &cfg);
            match &drift {
                Some(d) => {
                    eprintln!("{}: precursor drift from {} answers: {:.2} ppm at m/z 400, {:.2} at 1000; corrected", p.display(), d.n, d.ppm(400.0), d.ppm(1000.0));
                    d.apply(r);
                }
                None => eprintln!("{}: too few confident answers to fit the precursor drift; left as is", p.display()),
            }
            let mut second = second_masses(p, r)?;
            for x in &mut second { if let Some(d) = &drift { x.1 = d.correct(x.1); } }
            if !second.is_empty() {
                let n = dn_engine::monoisotope::choose_masses(r, &second, &cfg);
                eprintln!("{}: MS1 suggests another monoisotopic mass for {} spectra; {n} taken", p.display(), second.len());
            }
        }
    }
    let spectra: Vec<dn_core::Spectrum> = runs.into_iter().flatten().collect();
    let results = match &related {
        Some(m) => dn_engine::related::sequence_related(&spectra, &cfg, m, !args.no_voting),
        None => sequence_all(&spectra, &cfg),
    };
    let dt = t0.elapsed();

    let mut out: Box<dyn Write> = match &args.output {
        Some(p) => Box::new(BufWriter::new(File::create(p)?)),
        None => Box::new(BufWriter::new(io::stdout())),
    };
    write_header(&mut out)?;
    for r in &results {
        write_result(&mut out, r)?;
    }
    out.flush()?;

    let rate = spectra.len() as f64 / dt.as_secs_f64().max(1e-9);
    eprintln!(
        "Done: {} spectra in {:.3}s ({:.0} spectra/s)",
        spectra.len(),
        dt.as_secs_f64(),
        rate
    );
    if std::env::var("DN_PROFILE").is_ok() {
        dn_engine::prof::dump();
    }
    Ok(())
}

#[derive(Parser)]
struct ExchangeArgs {
    #[arg(short, long)]
    input: PathBuf,
    #[arg(short, long)]
    output: PathBuf,
    /// Lines of `spectrum id<TAB>peptide peptide ...`. With it, only the supplied
    /// sequences are written, and spectra without any are skipped.
    #[arg(long)]
    supplied: Option<PathBuf>,
    /// Own candidates written per spectrum, best first.
    #[arg(long, default_value_t = 40)]
    top: usize,
    #[command(flatten)]
    engine: EngineArgs,
    #[command(flatten)]
    models: ModelArgs,
    #[command(flatten)]
    priors: PriorArgs,
}

/// One line per spectrum: id, then `peptide:reranker score:path score:path rank:flag`
/// with flag s (searched), r (refined), p (supplied, on the graph) or u (supplied, not).
fn exchange(args: ExchangeArgs) -> io::Result<()> {
    use dn_engine::exchange::{score_candidates, Source};
    use rayon::prelude::*;
    let mut cfg = args.engine.build(Preset::Agnostic)?;
    args.models.attach(&mut cfg)?;
    args.priors.apply(&mut cfg)?;
    if cfg.crf.is_none() || cfg.rerank_model.is_none() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "exchange needs --crf-model and --rerank-model"));
    }
    let text = args.supplied.as_ref().map(std::fs::read_to_string).transpose()?;
    let supplied: Option<std::collections::HashMap<&str, Vec<&str>>> = text.as_ref().map(|t| {
        t.lines().filter_map(|l| l.split_once('\t')).map(|(id, p)| (id, p.split(' ').collect())).collect()
    });
    let spectra = read_spectra(&args.input)?;
    let t0 = Instant::now();
    let lines: Vec<String> = spectra.par_iter().filter_map(|s| {
        let offers = match &supplied { Some(m) => m.get(s.id.as_str())?.as_slice(), None => &[] };
        let mut c = score_candidates(s, &cfg, offers);
        if supplied.is_some() { c.retain(|x| x.source == Source::Supplied); }
        c.sort_by(|a, b| b.score.total_cmp(&a.score));
        if supplied.is_none() { c.truncate(args.top); }
        let mut l = s.id.clone();
        for x in &c {
            let f = match x.source { Source::Search => 's', Source::Refined => 'r', Source::Supplied if x.spelled => 'p', _ => 'u' };
            l += &format!("\t{}:{:.4}:{:.3}:{}:{f}", x.peptide, x.score, x.path_score, x.path_rank);
        }
        Some(l)
    }).collect();
    let mut out = BufWriter::new(File::create(&args.output)?);
    for l in &lines { writeln!(out, "{l}")?; }
    out.flush()?;
    eprintln!("Done: {} spectra in {:.1}s", lines.len(), t0.elapsed().as_secs_f64());
    Ok(())
}

fn demo(args: DemoArgs) -> io::Result<()> {
    let alphabet = Alphabet::standard();
    let model = args.preset.model();
    let spec = dn_core::synth::theoretical_spectrum(&args.peptide, &alphabet, &model, args.charge)
        .unwrap_or_else(|| {
            eprintln!("Peptide contains residues outside the standard alphabet.");
            std::process::exit(2);
        });
    let cfg = EngineConfig { model, ..Default::default() };
    let res = sequence_one(&spec, &cfg);

    println!("Input peptide : {}", args.peptide);
    println!("Spectrum peaks: {}", spec.peaks.len());
    println!("Candidates:");
    let mut out = BufWriter::new(io::stdout());
    write_header(&mut out)?;
    write_result(&mut out, &res)?;
    out.flush()?;
    Ok(())
}

#[derive(Parser)]
struct ConvertArgs {
    /// Input file: MGF, Thermo .raw, Bruker .d folder or mzML.
    #[arg(short, long)]
    input: PathBuf,
    /// Output MGF path.
    #[arg(short, long)]
    output: PathBuf,
}

fn convert(args: ConvertArgs) -> io::Result<()> {
    eprintln!("Reading {} ...", args.input.display());
    let spectra = read_spectra(&args.input)?;
    let mut out = BufWriter::new(File::create(&args.output)?);
    for spec in &spectra {
        // SCANS = the numeric spectrum index (from an `index=N` id), so engines
        // that drop spectra (e.g. Novor) still emit a stable join key.
        let scan = spec.id.rsplit('=').next().unwrap_or(spec.id.as_str());
        writeln!(out, "BEGIN IONS")?;
        writeln!(out, "TITLE={}", spec.id)?;
        writeln!(out, "SCANS={scan}")?;
        writeln!(out, "PEPMASS={:.6}", spec.precursor_mz)?;
        writeln!(out, "CHARGE={}+", spec.precursor_charge)?;
        for p in &spec.peaks {
            writeln!(out, "{:.6} {:.1}", p.mz, p.intensity)?;
        }
        writeln!(out, "END IONS")?;
    }
    out.flush()?;
    eprintln!("Wrote {} spectra to {}", spectra.len(), args.output.display());
    Ok(())
}

fn gen_mgf(args: GenMgfArgs) -> io::Result<()> {
    let alphabet = Alphabet::standard();
    let model = args.preset.model();
    let mut out = BufWriter::new(File::create(&args.output)?);
    let mut written = 0;
    for pep in &args.peptides {
        let Some(spec) = dn_core::synth::theoretical_spectrum(pep, &alphabet, &model, args.charge)
        else {
            eprintln!("skipping {pep}: non-standard residue");
            continue;
        };
        writeln!(out, "BEGIN IONS")?;
        writeln!(out, "TITLE={pep}")?;
        writeln!(out, "PEPMASS={:.6}", spec.precursor_mz)?;
        writeln!(out, "CHARGE={}+", spec.precursor_charge)?;
        for p in &spec.peaks {
            writeln!(out, "{:.6} {:.1}", p.mz, p.intensity)?;
        }
        writeln!(out, "END IONS")?;
        written += 1;
    }
    out.flush()?;
    eprintln!("Wrote {written} spectra to {}", args.output.display());
    Ok(())
}

fn bench(args: BenchArgs) -> io::Result<()> {
    let mut cfg = args.engine.build(Preset::Hcd)?;
    args.models.attach(&mut cfg)?;
    args.priors.apply(&mut cfg)?;
    if args.keep_all_bridges {
        cfg.scoring.keep_all_bridge_candidates = true;
        eprintln!(
            "DIAGNOSTIC: keeping every bridge candidate in the tolerance window; accuracy from this run is not comparable to a shipped configuration."
        );
    }

    eprintln!("Reading {} ...", args.input.display());
    let mut spectra = read_mgf(&args.input)?;
    if args.limit > 0 {
        spectra.truncate(args.limit);
    }
    let annotated = spectra.iter().filter(|s| s.ground_truth.is_some()).count();
    eprintln!(
        "Benchmarking {annotated} annotated spectra on {} threads ...",
        rayon::current_num_threads()
    );

    let t0 = Instant::now();
    if args.oracle {
        bench::run_oracle(&spectra, &cfg);
    }
    let enum_opts = (args.enum_check > 0).then(|| bench::EnumCheckOpts {
        n: args.enum_check,
        seed: args.enum_seed,
        out: args.enum_out.clone(),
        keep_all_bridges: args.keep_all_bridges,
    });
    bench::run_benchmark(
        &spectra,
        &cfg,
        args.reconstruct || args.true_path,
        args.provenance,
        args.neutral_loss,
        args.consensus,
        args.true_path,
        enum_opts.as_ref(),
    );
    if args.fdr {
        bench::run_fdr(&spectra, &cfg, args.decoys, args.decoy_removal);
    }
    let dt = t0.elapsed();
    eprintln!(
        "\nsequenced {} spectra in {:.2}s ({:.0} spectra/s)",
        spectra.len(),
        dt.as_secs_f64(),
        spectra.len() as f64 / dt.as_secs_f64().max(1e-9)
    );
    Ok(())
}

fn train_dump(args: TrainDumpArgs) -> io::Result<()> {
    let mut cfg = args.engine.build(Preset::Hcd)?;
    // Node/edge/intensity scorers are needed so dumped candidates match inference.
    args.models.attach(&mut cfg)?;
    if args.fragments {
        cfg.fragment_features = dn_engine::fragments::NAMES.len();
    }
    args.priors.apply(&mut cfg)?;

    eprintln!("Reading {} ...", args.input.display());
    let mut spectra = read_mgf(&args.input)?;
    if args.limit > 0 {
        spectra.truncate(args.limit);
    }
    let kind = if args.intensity {
        bench::DumpKind::Intensity
    } else if args.candidates {
        bench::DumpKind::Candidate
    } else if args.edges {
        bench::DumpKind::Edge
    } else {
        bench::DumpKind::Node
    };
    let annotated = spectra.iter().filter(|s| s.ground_truth.is_some()).count();
    eprintln!("Dumping training rows from {annotated} annotated spectra on {} threads ...", rayon::current_num_threads());
    bench::run_train_dump(&spectra, &cfg, &args.output, kind, args.neg_frac)
}

fn main() {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Run(a) => run(a),
        Command::Demo(a) => demo(a),
        Command::GenMgf(a) => gen_mgf(a),
        Command::Bench(a) => bench(a),
        Command::Convert(a) => convert(a),
        Command::TrainDump(a) => train_dump(a),
        Command::Exchange(a) => exchange(a),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
