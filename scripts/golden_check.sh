#!/usr/bin/env bash
# Behaviour-preservation harness for refactors.
#
#   scripts/golden_check.sh record DIR   # capture current outputs as the oracle
#   scripts/golden_check.sh verify DIR   # re-run into DIR/.verify and diff
#
# Covers every CLI mode that touches the engine, so a refactor that changes any
# observable output fails loudly. Outputs are deterministic (verified: repeated
# runs are byte-identical despite rayon parallelism), so a plain diff is a valid
# equivalence check.
set -uo pipefail

MODE=${1:?usage: golden_check.sh record|verify DIR}
DIR=${2:?usage: golden_check.sh record|verify DIR}
BIN=./target/release/fenovo
MGF=${FENOVO_GOLDEN_MGF:?set FENOVO_GOLDEN_MGF to an annotated MGF}

MODELS="--model models/node_model.json \
        --rerank-model models/rerank_model.json \
        --intensity-model models/intensity_model.json"
# train-dump takes no reranker (it produces the reranker's training rows).
DUMP_MODELS="--model models/node_model.json --intensity-model models/intensity_model.json"

case "$MODE" in
  record) OUT=$DIR ;;
  verify) OUT=$DIR/.verify; rm -rf "$OUT" ;;
  *) echo "usage: golden_check.sh record|verify DIR" >&2; exit 2 ;;
esac
mkdir -p "$OUT"
fail=0

# run NAME CMD...  — CMD may reference $OUT for its own output file.
run() {
  local name=$1; shift
  "$@" >"$OUT/$name.log" 2>&1
  # Timing, throughput, and the output directory vary run to run: not behaviour.
  sed -i -E 's/[0-9.]+s \([0-9]+ spectra\/s\)/TIME/; s/in [0-9.]+ *(ms|s)\b/in TIME/g' "$OUT/$name.log"
  sed -i "s|$OUT|OUTDIR|g" "$OUT/$name.log"
  if [ "$MODE" = record ]; then echo "recorded $name"; return; fi
  for f in "$OUT/$name" "$OUT/$name.log"; do
    [ -e "$f" ] || continue
    if diff -q "$DIR/$(basename "$f")" "$f" >/dev/null 2>&1; then
      echo "ok    $(basename "$f")"
    else
      echo "FAIL  $(basename "$f")"
      diff "$DIR/$(basename "$f")" "$f" 2>&1 | head -15
      fail=1
    fi
  done
}

# --- sequencing: each shipped config, with and without trained models --------
for cfg in nine_species_ml nine_species nonenz_ml; do
  run "run_$cfg" $BIN run -i "$MGF" -o "$OUT/run_$cfg" -c "configs/$cfg.json" $MODELS
done
run run_untrained $BIN run -i "$MGF" -o "$OUT/run_untrained" -c configs/nine_species.json
run run_tags      $BIN run -i "$MGF" -o "$OUT/run_tags"      -c configs/example.json
# No --config: pins each subcommand's *flag* defaults (preset, tolerance, k),
# which differ between run and bench and are invisible to the config-driven runs.
run run_noconfig  $BIN run -i "$MGF" -o "$OUT/run_noconfig"
run run_preset_hcd $BIN run -i "$MGF" -o "$OUT/run_preset_hcd" --preset hcd --tolerance-ppm 30 -k 3

# --- benchmark + diagnostics --------------------------------------------------
run bench_noconfig $BIN bench -i "$MGF"
run bench_ml          $BIN bench -i "$MGF" -c configs/nine_species_ml.json $MODELS
run bench_norefine    $BIN bench -i "$MGF" -c configs/nine_species.json    $MODELS
run bench_reconstruct $BIN bench -i "$MGF" -c configs/nine_species_ml.json $MODELS --reconstruct
run bench_truepath    $BIN bench -i "$MGF" -c configs/nine_species.json    $MODELS --true-path
run bench_provenance  $BIN bench -i "$MGF" -c configs/nine_species_ml.json $MODELS --provenance
run bench_consensus   $BIN bench -i "$MGF" -c configs/nine_species_ml.json $MODELS --consensus
run bench_neutral     $BIN bench -i "$MGF" -c configs/nine_species_ml.json $MODELS --neutral-loss

# --- training-row dumps (feature vectors must not drift) ---------------------
run dump_candidates $BIN train-dump -i "$MGF" -o "$OUT/dump_candidates" -c configs/nine_species_ml.json $DUMP_MODELS --candidates --limit 100
run dump_nodes      $BIN train-dump -i "$MGF" -o "$OUT/dump_nodes"      -c configs/nine_species_ml.json --limit 100
run dump_edges      $BIN train-dump -i "$MGF" -o "$OUT/dump_edges"      -c configs/nine_species_ml.json --edges --limit 100
run dump_noconfig   $BIN train-dump -i "$MGF" -o "$OUT/dump_noconfig"   --limit 50
run dump_intensity  $BIN train-dump -i "$MGF" -o "$OUT/dump_intensity"  -c configs/nine_species_ml.json $DUMP_MODELS --intensity --limit 100

# --- synthetic paths (no data dependency) -----------------------------------
run demo   $BIN demo --peptide PEPTIDER
run genmgf $BIN gen-mgf -o "$OUT/genmgf"

if [ "$MODE" = verify ]; then
  if [ $fail -eq 0 ]; then echo "ALL GOLDEN OUTPUTS MATCH"; else echo "GOLDEN MISMATCH — refactor changed behaviour"; fi
  exit $fail
fi
echo "baseline recorded in $DIR"
