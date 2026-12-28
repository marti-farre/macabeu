import glob, re, os, numpy as np
from collections import defaultdict
os.chdir(os.path.expanduser("~/projects/acl2027"))
B = defaultdict(dict)
for f in glob.glob("table1/s*/static/*/results_*Mixed*.txt") + glob.glob("table1/s*/macabeu/*/results_*Mixed*.txt"):
    row = f.split("/")[-2]; t = open(f).read(); m = re.search(r"results_(\w+?)_False_Mixed_(\w+?)[_.]", os.path.basename(f))
    B[row][(f.split("/")[1],) + m.groups()] = (float(re.search(r"BODEGA score:\s*(\S+)", t).group(1)), float(re.search(r"Success score:\s*(\S+)", t).group(1)))
print("Mixed column, absolute (BODEGA / ASR):")
for r in ["none_0", "spellcheck_mv_3", "off", "oracle_g", "mv7_g", "oracle_q", "mv7_q"]:
    v = list(B[r].values()); print(f"  {r:16s} n={len(v)} {np.mean([x[0] for x in v]):.3f} / {np.mean([x[1] for x in v]):.3f}")
D = defaultdict(dict)
for f in glob.glob("table1/s*/decider/*/results_*.txt"):
    row = f.split("/")[-2]; t = open(f).read(); m = re.search(r"results_(\w+?)_False_(\w+?)_DECIDER", os.path.basename(f))
    D[row][(f.split("/")[1],) + m.groups()] = float(re.search(r"BODEGA score:\s*(\S+)", t).group(1))
ref = D["scmv3"]
print("Decider (cells matched to sc_mv@3):")
for r in ["none", "scmv3", "off", "mv7_g", "mv7_q"]:
    ks = [k for k in D[r] if k in ref]
    if ks:
        print(f"  {r:8s} n={len(ks):2d} {np.mean([D[r][k] for k in ks]):.3f} vs scmv3 {np.mean([D[r][k] - ref[k] for k in ks]):+.3f}  tasks={sorted({k[1] for k in ks})} seeds={sorted({k[0] for k in ks})}")
