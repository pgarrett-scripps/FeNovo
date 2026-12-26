#!/usr/bin/env python3
"""Score `fenovo run` output against an MGF with SEQ= lines, with the metric of
`fenovo bench`: residue masses within 0.1 Da, prefix masses within 0.5 Da, so I
and L are the same residue.

Usage: score_run.py TRUTH.mgf RESULTS.tsv
"""
import re
import sys

MASS = dict(G=57.021464, A=71.037114, S=87.032028, P=97.052764, V=99.068414, T=101.047678,
            C=103.009185, L=113.084064, I=113.084064, N=114.042927, D=115.026943, Q=128.058578,
            K=128.094963, E=129.042593, M=131.040485, H=137.058912, F=147.068414, R=156.101111,
            Y=163.063329, W=186.079313)


def masses(peptide, fixed_c=0.0):
    """Residue masses of `PEPC(+57.02)M[+15.99]`; `fixed_c` is added to every C."""
    parts = re.findall(r"([A-Z])(?:[\[(]([-+.\d]+)[\])])?", peptide)
    return [MASS[r] + float(m or 0) + (fixed_c if r == "C" else 0) for r, m in parts]


def matched(a, b):
    """Number of residues of `a` that agree with `b` in mass and position."""
    i = j = n = 0
    x, y = a[0], b[0]
    while True:
        same = abs(x - y) < 0.5 and abs(a[i] - b[j]) < 0.1
        n += same
        step_a, step_b = same or x < y, same or x >= y
        i, j = i + step_a, j + step_b
        if i == len(a) or j == len(b):
            return n
        x, y = x + a[i] * step_a, y + b[j] * step_b


truth, title = {}, None
for line in open(sys.argv[1]):
    if line.startswith("TITLE="):
        title = line[6:].strip()
    elif line.startswith("SEQ="):
        truth[title] = masses(line[4:].strip())
answers = {}
for line in open(sys.argv[2]):
    f = line.split("\t")
    if f[3] == "1" and f[4] == "peptide":
        answers[f[0]] = masses(f[5], fixed_c=57.02146)

correct = residues = predicted = 0
for title, t in truth.items():
    p = answers.get(title)
    if p:
        m = matched(p, t)
        correct += m == len(p) == len(t)
        residues += m
        predicted += len(p)
print(f"spectra {len(truth)}, answered {sum(t in answers for t in truth)}")
print(f"peptide accuracy {100 * correct / len(truth):.2f}%")
print(f"amino-acid precision {100 * residues / predicted:.2f}%, recall {100 * residues / sum(map(len, truth.values())):.2f}%")
