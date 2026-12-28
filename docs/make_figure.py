#!/usr/bin/env python3
"""Draw docs/how-it-works.svg (standard library only): a schematic, not real data."""
W, H = 1200, 470
INK, MUTE, LINE, BLUE, ORANGE, PALE = "#1f2933", "#5f6c7b", "#d5dbe3", "#2f6fb3", "#d9731a", "#f6f8fa"
out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif" role="img" '
       'aria-label="FeNovo: find spectra of the same peptide, share their fragments, search and rank paths, then vote">',
       f'<rect width="{W}" height="{H}" rx="10" fill="#ffffff"/>']


def text(x, y, s, size=15, fill=INK, anchor="start", weight="normal", family=""):
    fam = f' font-family="{family}"' if family else ""
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}"{fam}>{s}</text>')


def line(x1, y1, x2, y2, c=LINE, w=1.5, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"{d}/>')


MONO = "Menlo, Consolas, monospace"
X = [20, 315, 610, 905]
TITLES = ["1  Find related spectra", "2  Share fragments", "3  Search and rank", "4  Vote"]
NOTES = [("Same precursor mass, similar", "peaks. No labels are used."),
         ("Each spectrum borrows the", "fragments its relatives saw."),
         ("Keep the 25 best paths, rerank", "and refine them."),
         ("Related spectra pool their", "answers and set a confidence.")]
for i, x in enumerate(X):
    out.append(f'<rect x="{x}" y="20" width="275" height="430" rx="8" fill="{PALE}" stroke="{LINE}"/>')
    text(x + 18, 52, TITLES[i], 18, weight="bold")
    for k, s in enumerate(NOTES[i]):
        text(x + 18, 78 + 20 * k, s, 14.5, MUTE)
    if i:
        ax = x - 10
        out.append(f'<path d="M{ax-7} 226 L{ax+7} 235 L{ax-7} 244 Z" fill="{MUTE}"/>')

# The same seven cleavage sites in every panel; each spectrum misses some of them.
SITES = [24, 55, 90, 118, 152, 186, 220]
HEIGHT = [30, 46, 38, 62, 52, 40, 28]
NOISE = [[40, 104, 200], [72, 136, 210], [34, 170, 205]]
MISSING = [{2, 4}, {0, 5}, {3}]
for r in range(3):
    base = 205 + 100 * r
    x0 = X[0] + 16
    line(x0, base, x0 + 243, base, MUTE, 1.2)
    for n in NOISE[r]:
        line(x0 + n, base, x0 + n, base - 11, "#b4bdc9", 2.5)
    for k, s in enumerate(SITES):
        if k not in MISSING[r]:
            line(x0 + s, base, x0 + s, base - HEIGHT[k], BLUE if r == 0 else ORANGE, 3.5)
    text(x0, base + 20, ["spectrum A", "relative B", "relative C"][r], 13.5, MUTE)

# Spectrum graph of A: own nodes blue, borrowed nodes orange.
x0, y0 = X[1] + 16, 255
nodes = [6] + SITES + [241]
for a, b in zip(range(8), range(1, 9)):
    borrowed = {a - 1, b - 1} & MISSING[0]
    line(x0 + nodes[a], y0, x0 + nodes[b], y0, ORANGE if borrowed else BLUE, 3)
for a, b, up in ((1, 3, 1), (3, 5, 1), (4, 6, -1), (6, 8, -1), (0, 2, -1)):
    xa, xb = x0 + nodes[a], x0 + nodes[b]
    out.append(f'<path d="M{xa} {y0} Q{(xa+xb)/2} {y0-58*up} {xb} {y0}" fill="none" stroke="#aeb8c4" stroke-width="1.5" stroke-dasharray="4 4"/>')
for k, n in enumerate(nodes):
    c = ORANGE if k - 1 in MISSING[0] else BLUE
    out.append(f'<circle cx="{x0+n}" cy="{y0}" r="8.5" fill="{c}" stroke="#ffffff" stroke-width="2"/>')
text(X[1] + 137, 178, "graph of spectrum A", 14, MUTE, "middle")
for y, c, s in ((345, BLUE, "seen in spectrum A"), (371, ORANGE, "borrowed from B and C")):
    out.append(f'<circle cx="{X[1]+34}" cy="{y-5}" r="6.5" fill="{c}"/>')
    text(X[1] + 50, y, s, 14)
line(X[1] + 26, 392, X[1] + 43, 392, "#aeb8c4", 2, "4 4")
text(X[1] + 50, 397, "other residue paths", 14)

x0 = X[2] + 18
rows = [("SAVELTDK", 1.0), ("ASVELTDK", .62), ("SAVETLDK", .40), ("TGVELTDK", .27), ("SAVDLTEK", .16)]
for k, (p, s) in enumerate(rows):
    y = 178 + 44 * k
    text(x0, y, p, 17, INK if k == 0 else MUTE, weight="bold" if k == 0 else "normal", family=MONO)
    out.append(f'<rect x="{x0+112}" y="{y-13}" width="{125*s:.0f}" height="14" rx="3" fill="{BLUE if k == 0 else "#a9c3df"}"/>')
text(x0, 404, "Boosted trees score each path on", 13.5, MUTE)
text(x0, 423, "matched and predicted fragments.", 13.5, MUTE)

x0 = X[3] + 18
for k, (n, p, good) in enumerate((("A", "SAVELTDK", 1), ("B", "SAVELTDK", 1), ("C", "ASVELTDK", 0))):
    y = 172 + 30 * k
    text(x0, y, n, 15, MUTE)
    text(x0 + 28, y, p, 17, INK if good else MUTE, family=MONO)
line(x0, 250, x0 + 239, 250, LINE, 1.5)
text(x0, 276, "Answer for A, B and C", 14, MUTE)
conf = [.62, .66, .95, .97, .96, .93, .90, .97]
for k, (aa, c) in enumerate(zip("SAVELTDK", conf)):
    x = x0 + 4 + 29.5 * k
    out.append(f'<rect x="{x:.1f}" y="{372-74*c:.1f}" width="21" height="{74*c:.1f}" rx="2.5" fill="{BLUE}" fill-opacity="{.35+.65*(c-.6)/.4:.2f}"/>')
    text(round(x + 10.5, 1), 394, aa, 18, anchor="middle", weight="bold", family=MONO)
text(x0, 423, "Confidence per residue and peptide", 13.5, MUTE)
out.append("</svg>")
open(__file__.replace("make_figure.py", "how-it-works.svg"), "w").write("\n".join(out) + "\n")
