#!/usr/bin/env python3
"""Truncate a gradient-boosted node-scorer to its first N trees.

A GBDT is additive (`raw = base + Σ lr·tree_i`), so keeping the first N trees is
exactly the model an early-stopped run at N iterations would produce. The node
scorer is evaluated once per graph node (~321×/spectrum) and is the dominant
runtime cost; a tree sweep showed accuracy is flat from ~100 trees up (−0.13 pt
top-1 at N=100 vs the full 400) while node scoring gets ~4× cheaper.

Usage: truncate_node_model.py IN.json OUT.json N
"""
import json
import sys

src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = json.load(open(src))
full = len(m["trees"])
m["trees"] = m["trees"][:n]
json.dump(m, open(dst, "w"))
print(f"{src}: {full} trees -> {dst}: {len(m['trees'])} trees")
