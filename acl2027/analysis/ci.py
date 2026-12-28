"""Paired bootstrap CIs vs a reference row (attack split, v2, per-example files).
For each (seed, task, victim, attack) cell both rows score the same examples, so the per-example
difference is paired. Resample examples within each cell (stratified), average over cells.
usage: python ci.py [ATTACKS...]   (default: the four standard attackers)"""
import glob, os, re, sys, csv
import numpy as np
from collections import defaultdict
H = os.path.expanduser("~/projects/acl2027/table1")
ATT = sys.argv[1:] or ["DeepWordBug", "BERTattack", "PWWS", "Genetic"]
REF = "spellcheck_mv_3"
rx = re.compile(r"perex_(\w+?)_False_(\w+?)_(BiLSTM|BERT|GEMMA)")
P = defaultdict(dict)
for f in glob.glob(f"{H}/s*/static/*/perex_*.tsv") + glob.glob(f"{H}/s*/macabeu/*/perex_*.tsv"):
    row = os.path.basename(os.path.dirname(f)).replace("char_noise_0.10", "char_noise_0.1")
    seed = f.split("/")[-4]; m = rx.search(os.path.basename(f))
    if not m or m.group(2) not in ATT: continue
    r = list(csv.DictReader(open(f), delimiter="\t"))
    P[row][(seed,) + m.groups()] = (np.array([float(x["bodega"]) for x in r]), np.array([float(x["success"]) for x in r]))
rng = np.random.default_rng(0); NB = 2000
print(f"attacks: {ATT}; reference: {REF}; 95% paired bootstrap ({NB} resamples, stratified by cell)")
print(f"{'row':16s}{'cells':>6s}  {'dBODEGA':>8s} {'95% CI':>18s}  {'dASR':>7s} {'95% CI':>18s}")
for row in sorted(P):
    if row == REF: continue
    cells = [k for k in P[row] if k in P[REF] and len(P[row][k][0]) == len(P[REF][k][0])]
    if not cells: continue
    D = [(P[row][k][0] - P[REF][k][0], P[row][k][1] - P[REF][k][1]) for k in cells]
    est_b = np.mean([d[0].mean() for d in D]); est_s = np.mean([d[1].mean() for d in D])
    bb, bs = np.empty(NB), np.empty(NB)
    for i in range(NB):
        mb, ms = [], []
        for db, ds in D:
            idx = rng.integers(0, len(db), len(db)); mb.append(db[idx].mean()); ms.append(ds[idx].mean())
        bb[i], bs[i] = np.mean(mb), np.mean(ms)
    lo_b, hi_b = np.percentile(bb, [2.5, 97.5]); lo_s, hi_s = np.percentile(bs, [2.5, 97.5])
    print(f"{row:16s}{len(cells):6d}  {est_b:+8.3f} [{lo_b:+.3f}, {hi_b:+.3f}]  {est_s:+7.3f} [{lo_s:+.3f}, {hi_s:+.3f}]")
