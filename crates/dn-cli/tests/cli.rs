//! CLI surface tests.
//!
//! The shared arg groups (EngineArgs / ModelArgs / PriorArgs) are flattened into
//! three subcommands, so a duplicate flag or a clashing short option is a
//! runtime panic inside clap rather than a compile error. These tests exercise
//! the parser for every subcommand, and run one real end-to-end sequencing pass
//! over a spectrum the test itself generates.

use std::process::Command;

fn fenovo() -> Command {
    Command::new(env!("CARGO_BIN_EXE_fenovo"))
}

fn stdout_of(args: &[&str]) -> String {
    let out = fenovo().args(args).output().expect("fenovo runs");
    assert!(
        out.status.success(),
        "`fenovo {}` failed: {}",
        args.join(" "),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// clap validates a subcommand's flag set when it builds the help, so this
/// catches a duplicate or clashing flag introduced by the flattened groups.
#[test]
fn every_subcommand_builds_its_parser() {
    for sub in ["run", "demo", "gen-mgf", "bench", "convert", "train-dump"] {
        let help = stdout_of(&[sub, "--help"]);
        assert!(!help.is_empty(), "{sub} --help was empty");
    }
}

/// The three model flags must be spelled the same everywhere they appear.
/// train-dump used to be missing --rerank-model.
#[test]
fn shared_flags_reach_every_engine_subcommand() {
    for sub in ["run", "bench", "train-dump"] {
        let help = stdout_of(&[sub, "--help"]);
        for flag in [
            "--config", "--preset", "--tolerance-ppm", "--threads", "--model", "--edge-model",
            "--rerank-model", "--intensity-model", "--proteome",
        ] {
            assert!(help.contains(flag), "`{sub} --help` is missing {flag}");
        }
    }
}

/// An unknown flag must be rejected, not ignored.
#[test]
fn unknown_flags_are_rejected() {
    let out = fenovo().args(["run", "--not-a-real-flag"]).output().unwrap();
    assert!(!out.status.success(), "an unknown flag was accepted");
}

/// End-to-end: generate spectra, sequence them, and check the TSV is well formed
/// and recovers the peptide it was generated from.
#[test]
fn gen_mgf_then_run_round_trips() {
    let dir = std::env::temp_dir().join(format!("fenovo-cli-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mgf = dir.join("synthetic.mgf");
    let tsv = dir.join("out.tsv");

    let mgf_s = mgf.to_str().unwrap();
    let out = fenovo()
        .args(["gen-mgf", "-o", mgf_s, "--peptides", "PEPTIDER,SAMPLERGK"])
        .output()
        .unwrap();
    assert!(out.status.success(), "gen-mgf failed");
    assert!(std::fs::read_to_string(&mgf).unwrap().contains("BEGIN IONS"));

    let out = fenovo()
        .args(["run", "-i", mgf_s, "-o", tsv.to_str().unwrap(), "--preset", "hcd"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let tsv_text = std::fs::read_to_string(&tsv).unwrap();
    let lines: Vec<&str> = tsv_text.lines().collect();
    assert!(lines.len() > 1, "expected a header and at least one result row");
    let ncol = lines[0].matches('\t').count();
    for (i, line) in lines.iter().enumerate().skip(1) {
        assert_eq!(line.matches('\t').count(), ncol, "row {i} has the wrong column count");
    }
    // I/L are isobaric, so the engine may report either.
    let normalized = tsv_text.replace('I', "L");
    assert!(normalized.contains("PEPTLDER"), "PEPTIDER not recovered:\n{tsv_text}");

    std::fs::remove_dir_all(&dir).ok();
}

/// `demo` needs no input file, so it is the cheapest check that the whole
/// pipeline is wired together.
#[test]
fn demo_sequences_a_synthetic_peptide() {
    let out = stdout_of(&["demo", "--peptide", "SAMPLERGK"]);
    assert!(out.contains("SAMPLERGK") || out.replace('I', "L").contains("SAMPLERGK"));
}

/// Explicit ground-truth CAM must be counted once in both accuracy and graph
/// diagnostics, even though the prediction alphabet already includes fixed CAM.
#[test]
fn graph_diagnostic_does_not_double_count_fixed_modifications() {
    let dir = std::env::temp_dir().join(format!("fenovo-mod-truth-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = r#"{"database":{"static_mods":{"C":57.02146}},
        "report_psms":100,"denovo":{"fragmentation":"hcd","refine":false,
        "min_peptide_confidence":0.0,"emit_tags":false}}"#;
    let cfg = dn_config::from_str(config).unwrap().engine;
    let spectrum = dn_core::synth::theoretical_spectrum("PEPCIDER", &cfg.alphabet, &cfg.model, 2).unwrap();
    let mut mgf = format!("BEGIN IONS\nTITLE=cam\nPEPMASS={}\nCHARGE=2+\nSEQ=PEPC(+57.02146)IDER\n", spectrum.precursor_mz);
    for peak in spectrum.peaks {
        mgf.push_str(&format!("{} {}\n", peak.mz, peak.intensity));
    }
    mgf.push_str("END IONS\n");
    std::fs::write(dir.join("input.mgf"), mgf).unwrap();
    std::fs::write(dir.join("config.json"), config).unwrap();
    let out = stdout_of(&["bench", "-i", dir.join("input.mgf").to_str().unwrap(),
        "-c", dir.join("config.json").to_str().unwrap(), "--true-path", "--threads", "1"]);
    let correct = out.lines().find(|line| line.contains("correct (top-1 exact)")).unwrap();
    assert!(correct.contains("100.0%"), "modified truth was not counted correctly: {out}");
    let check = out.lines().find(|line| line.contains("correct spectra NotFormable")).unwrap();
    assert!(check.contains("0.00%"), "correct modified peptide should be formable: {out}");
    std::fs::remove_dir_all(dir).unwrap();
}
