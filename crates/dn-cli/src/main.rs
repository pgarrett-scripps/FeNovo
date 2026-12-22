//! `fenovo` — command-line interface for FeNovo.

// mimalloc: the pipeline is allocation-heavy (per-spectrum graph/candidate/feature
// Vecs); a multi-thread-friendly allocator cuts cross-core allocator contention.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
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
    /// Convert any supported input (.d / .mzML / .mgf) to MGF, preserving the
    /// spectrum id as the TITLE (e.g. `index=N` for Bruker .d).
    Convert(ConvertArgs),
    /// Dump labelled node-scorer training data (CSV) from an annotated MGF.
    TrainDump(TrainDumpArgs),
}


#[derive(Parser)]
struct RunArgs {
    /// Input file: MGF, mzML (feature `mzml`), or Bruker .d folder (feature `bruker`).
    #[arg(short, long)]
    input: PathBuf,
    /// Output TSV file (stdout if omitted).
    #[arg(short, long)]
    output: Option<PathBuf>,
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




/// Read spectra from an input path, dispatching on extension. mzML and Bruker
/// require the `mzml` / `bruker` build features respectively.
fn read_spectra(input: &PathBuf) -> io::Result<Vec<dn_core::Spectrum>> {
    let ext = input
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "mgf" => read_mgf(input),
        "d" => read_bruker_dispatch(input),
        "mzml" => read_mzml_dispatch(input),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("unsupported input extension {other:?}; use .mgf, .mzML, or a Bruker .d folder"),
        )),
    }
}

#[cfg(feature = "bruker")]
fn read_bruker_dispatch(input: &PathBuf) -> io::Result<Vec<dn_core::Spectrum>> {
    dn_io::read_bruker(input).map_err(|e| io::Error::new(io::ErrorKind::Other, e))
}
#[cfg(not(feature = "bruker"))]
fn read_bruker_dispatch(_: &PathBuf) -> io::Result<Vec<dn_core::Spectrum>> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "Bruker .d input requires building with `--features bruker`",
    ))
}

#[cfg(feature = "mzml")]
fn read_mzml_dispatch(input: &PathBuf) -> io::Result<Vec<dn_core::Spectrum>> {
    dn_io::read_mzml(input)
}
#[cfg(not(feature = "mzml"))]
fn read_mzml_dispatch(_: &PathBuf) -> io::Result<Vec<dn_core::Spectrum>> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "mzML input requires building with `--features mzml`",
    ))
}

fn run(args: RunArgs) -> io::Result<()> {
    let mut cfg = args.engine.build(Preset::Agnostic)?;
    if let Some(p) = &args.engine.config {
        eprintln!("Loaded config from {}", p.display());
    }
    args.models.attach(&mut cfg)?;
    args.priors.apply(&mut cfg)?;

    eprintln!("Reading {} ...", args.input.display());
    let spectra = read_spectra(&args.input)?;
    eprintln!("Loaded {} spectra; sequencing on {} threads ...", spectra.len(), rayon::current_num_threads());

    let t0 = Instant::now();
    let results = sequence_all(&spectra, &cfg);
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
    /// Input file: MGF, mzML (feature `mzml`), or Bruker .d folder (feature `bruker`).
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
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
