import glob, re, os, json, numpy as np
from collections import defaultdict
os.chdir(os.path.expanduser("~/projects/acl2027"))
rx = re.compile(r"results_(\w+?)_False_(\w+?)_(BiLSTM|BERT)")
B = defaultdict(dict)
for root in ["sweep/dev", "adapt/dev"]:
    for f in glob.glob(root + "/*/results_*.txt"):
        pt = f.split("/")[-2]; m = rx.search(os.path.basename(f)); v = re.search(r"BODEGA score:\s*(\S+)", open(f).read())
        if m and v: B[pt][m.groups()] = float(v.group(1))
for row in ["scmv3", "none"]:
    for f in glob.glob(f"dev_trainpol/s0/{row}/results_*.txt"):
        m = rx.search(os.path.basename(f)); v = re.search(r"BODEGA score:\s*(\S+)", open(f).read())
        if m and v and m.group(2) in ("DeepWordBug", "BERTattack", "PWWS", "Genetic"): B["static_" + row][m.groups()] = float(v.group(1))
C = defaultdict(list); K = defaultdict(list)
for f in glob.glob("sweep/dev/clean/*.json") + glob.glob("adapt/dev/clean/*.json"):
    for r in json.load(open(f)): C[r["point"]].append(r["acc"]); K[r["point"]].append(r["consistency"])
ref = B["cw1_cs1"]
print(f"{'point':16s}{'BODEGA':>8s}{'vs base':>9s}{'clean':>8s}{'consist':>9s}  n")
for p in sorted(B, key=lambda p: (not p.startswith("static"), p)):
    ks = [k for k in B[p] if k in ref]
    if not ks: continue
    b = np.mean([B[p][k] for k in ks]); d = np.mean([B[p][k] - ref[k] for k in ks])
    c = np.mean(C[p]) if C[p] else np.nan; q = np.mean(K[p]) if K[p] else np.nan
    print(f"{p:16s}{b:8.3f}{d:+9.3f}{c:8.3f}{q:9.3f}  {len(ks)}")
print("models_train clean", round(np.mean(C["models_train"]), 3), "consist", round(np.mean(K["models_train"]), 3))
for v in ["BiLSTM", "BERT"]:
    print(v, {p: round(np.mean([B[p][k] for k in B[p] if k[2] == v and k in ref]), 3) for p in ["static_scmv3", "cw1_cs1", "models_adapt1"]})
