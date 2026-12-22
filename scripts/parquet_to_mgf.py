#!/usr/bin/env python3
"""Convert a NovoBench parquet split to an annotated MGF.

NovoBench (https://huggingface.co/datasets/jingbo02/NovoBench) stores spectra as
parquet with columns: sequence, modified_sequence, precursor_mz,
precursor_charge, mz_array, intensity_array. We emit one MGF block per row with a
`SEQ=` line carrying the (faithful) modified_sequence as ground truth — the
benchmark harness canonicalizes both sides for comparison.

Usage:
    python3 scripts/parquet_to_mgf.py IN.parquet OUT.mgf [--limit N]
"""
import argparse
import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--limit", type=int, default=0, help="max spectra (0 = all)")
    args = ap.parse_args()

    pf = pq.ParquetFile(args.input)
    written = 0
    with open(args.output, "w") as out:
        for batch in pf.iter_batches(batch_size=4096):
            cols = batch.to_pydict()
            n = len(cols["precursor_mz"])
            for i in range(n):
                if args.limit and written >= args.limit:
                    print(f"wrote {written} spectra to {args.output}")
                    return
                mz = cols["mz_array"][i]
                inten = cols["intensity_array"][i]
                out.write("BEGIN IONS\n")
                out.write(f"TITLE=idx={cols['index'][i]}\n")
                out.write(f"SEQ={cols['modified_sequence'][i]}\n")
                out.write(f"PEPMASS={cols['precursor_mz'][i]:.6f}\n")
                out.write(f"CHARGE={cols['precursor_charge'][i]}+\n")
                for m, it in zip(mz, inten):
                    out.write(f"{m:.5f} {it:.2f}\n")
                out.write("END IONS\n")
                written += 1
    print(f"wrote {written} spectra to {args.output}")


if __name__ == "__main__":
    main()
