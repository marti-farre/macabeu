"""Accuracy-robustness trade-off for the ACL 2027 revision (attack split, v2 protocol).
Per row: clean accuracy and consistency (clean_v2/*.json) and mean BODEGA over the standard
attackers (table1/s*/{static,macabeu}). Means over the (task, victim, seed) cells available
for that row; 'n' says how many. Pareto: no other row has higher accuracy AND lower BODEGA."""
import glob, json, os, re, sys
from collections import defaultdict
import numpy as np
H = os.path.expanduser("~/projects/acl2027")
ATTACKS = ["DeepWordBug", "BERTattack", "PWWS", "Genetic"]
norm = lambda r: r.replace("char_noise_0.10", "char_noise_0.1")
clean = defaultdict(list); cons = defaultdict(list)
for f in glob.glob(f"{H}/clean_v2/clean_*_attack_s*.json"):
    for r in json.load(open(f)):
        clean[norm(r["row"])].append(r["acc"]); cons[norm(r["row"])].append(r["consistency"])
bod = defaultdict(list)
rx = re.compile(r"results_(\w+?)_False_(\w+?)_(BiLSTM|BERT|GEMMA)")
for f in glob.glob(f"{H}/table1/s*/static/*/results_*.txt") + glob.glob(f"{H}/table1/s*/macabeu/*/results_*.txt"):
    row = norm(os.path.basename(os.path.dirname(f))); m = rx.search(os.path.basename(f))
    if not m or m.group(2) not in ATTACKS: continue
    v = re.search(r"BODEGA score:\s*(\S+)", open(f).read())
    if v: bod[row].append(float(v.group(1)))
rows = sorted(set(clean) | set(bod), key=lambda r: (r not in ("none_0",), r))
tab = []
for r in rows:
    a = np.mean(clean[r]) if clean[r] else np.nan; c = np.mean(cons[r]) if cons[r] else np.nan
    b = np.mean(bod[r]) if bod[r] else np.nan
    tab.append((r, a, c, b, len(clean[r]), len(bod[r])))
ok = [t for t in tab if not np.isnan(t[1]) and not np.isnan(t[3])]
front = {t[0] for t in ok if not any(u[1] >= t[1] and u[3] <= t[3] and (u[1] > t[1] or u[3] < t[3]) for u in ok)}
print(f"{'row':18s}{'clean acc':>10s}{'consist.':>9s}{'BODEGA':>8s}  {'n_clean':>7s}{'n_bodega':>9s}  pareto")
for r, a, c, b, nc, nb in tab:
    print(f"{r:18s}{a:10.3f}{c:9.3f}{b:8.3f}  {nc:7d}{nb:9d}  {'*' if r in front else ''}")
