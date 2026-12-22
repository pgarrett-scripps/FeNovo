#!/usr/bin/env python3
"""Split an MGF into two disjoint subsets by zero-based spectrum position. Every
`eval_every`-th spectrum goes to eval, the rest to the remainder named train.
This does not establish species composition or authorize training on test data.

Usage: split_mgf.py IN.mgf TRAIN.mgf EVAL.mgf [eval_every=5]
"""
import sys

inp, train_path, eval_path = sys.argv[1], sys.argv[2], sys.argv[3]
eval_every = int(sys.argv[4]) if len(sys.argv) > 4 else 5

block, idx = [], 0
ntrain = neval = 0
with open(inp) as f, open(train_path, "w") as ftr, open(eval_path, "w") as fev:
    for line in f:
        block.append(line)
        if line.startswith("END IONS"):
            out = fev if (idx % eval_every == 0) else ftr
            out.writelines(block)
            if out is fev:
                neval += 1
            else:
                ntrain += 1
            block, idx = [], idx + 1
print(f"train={ntrain} eval={neval} (eval_every={eval_every})")
