"""Headroom for a defence selector (dev, static defences, per-example BODEGA; lower = better).
best1   = best single defence for the cell (chosen with hindsight per cell)
sel8    = per-example best of the 8 MACABEU actions (optimistic upper bound for a selector)
sel10   = same with the 2 candidate defences added (char_masking, unicode_mv)"""
import csv, glob, os, re, sys
import numpy as np
R = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/projects/acl2027/dev/s0/static8")
ACT8 = ["none_0", "spellcheck_0", "unicode_0", "majority_vote_3", "majority_vote_7",
        "discretize_0", "spellcheck_mv_3", "char_noise_0.10"]
EXTRA = ["char_masking_0.10", "unicode_mv_3"]
rx = re.compile(r"perex_(\w+?)_False_(\w+?)_(BiLSTM|BERT|GEMMA)")
data = {}
for f in glob.glob(f"{R}/*/perex_*.tsv"):
    d = os.path.basename(os.path.dirname(f)); m = rx.search(os.path.basename(f))
    cell = (m.group(1), m.group(2))
    rows = list(csv.DictReader(open(f), delimiter="\t"))
    data.setdefault(cell, {})[d] = np.array([float(r["bodega"]) for r in rows])
print(f"{'cell':22s}{'scmv3':>7s}{'best1':>7s} {'(which)':16s}{'sel8':>7s}{'sel10':>7s}  wins-of-8 (share of examples where each action is uniquely best)")
agg = {k: [] for k in ("scmv3", "best1", "sel8", "sel10")}
for cell in sorted(data, key=lambda c: (c[1], c[0])):
    D = data[cell]
    if not all(a in D for a in ACT8):
        print(cell, "incomplete:", sorted(set(ACT8) - set(D))); continue
    M8 = np.stack([D[a] for a in ACT8]); means = M8.mean(1)
    b = int(means.argmin()); sel8 = M8.min(0).mean()
    allk = ACT8 + [e for e in EXTRA if e in D]
    M10 = np.stack([D[a] for a in allk]); sel10 = M10.min(0).mean()
    best_all = allk[int(M10.mean(1).argmin())]
    uniq = [(M8[i] < np.delete(M8, i, 0).min(0)).mean() for i in range(8)]
    top = sorted(zip(uniq, ACT8), reverse=True)[:3]
    sc = D["spellcheck_mv_3"].mean()
    for k, v in (("scmv3", sc), ("best1", M10.mean(1).min()), ("sel8", sel8), ("sel10", sel10)):
        agg[k].append(v)
    print(f"{cell[0]+'/'+cell[1]:22s}{sc:7.3f}{M10.mean(1).min():7.3f} {best_all[:16]:16s}{sel8:7.3f}{sel10:7.3f}  "
          + ", ".join(f"{n[:10]} {u:.0%}" for u, n in top))
print("\nmean over cells: " + "  ".join(f"{k} {np.mean(v):.3f}" for k, v in agg.items()) + f"  (n={len(agg['scmv3'])})")
