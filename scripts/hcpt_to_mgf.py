#!/usr/bin/env python3
"""Convert the NovoBench ProteomeTools (`hc_pt`) parquet split to an annotated MGF.

The hc_pt schema differs from nine_species: it has `experiment_name` (no `index`)
and encodes oxidized methionine as `M(ox)` rather than `M(+15.99)`. We synthesize a
`TITLE` from the row position and rewrite `(ox)` -> `(+15.99)` so the SEQ matches the
modification notation every scorer in this repo expects. Fixed carbamidomethyl-C is
implicit (bare `C`), as in NovoBench.

Usage: python3 scripts/hcpt_to_mgf.py IN.parquet OUT.mgf
"""
import sys
import pyarrow.parquet as pq

def main():
    inp, out = sys.argv[1], sys.argv[2]
    pf = pq.ParquetFile(inp)
    w = 0
    with open(out, "w") as fh:
        for b in pf.iter_batches(batch_size=4096):
            c = b.to_pydict()
            for i in range(len(c["precursor_mz"])):
                seq = c["modified_sequence"][i].replace("(ox)", "(+15.99)")
                fh.write("BEGIN IONS\n")
                fh.write(f"TITLE=hcpt_{w} exp={c['experiment_name'][i]}\n")
                fh.write(f"SEQ={seq}\n")
                fh.write(f"PEPMASS={c['precursor_mz'][i]:.6f}\n")
                fh.write(f"CHARGE={c['precursor_charge'][i]}+\n")
                for m, it in zip(c["mz_array"][i], c["intensity_array"][i]):
                    fh.write(f"{m:.5f} {it:.2f}\n")
                fh.write("END IONS\n")
                w += 1
    print(f"wrote {w} spectra to {out}")

if __name__ == "__main__":
    main()
