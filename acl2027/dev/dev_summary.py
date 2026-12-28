"""Summarise the dev-split study: BODEGA per variant x cell (lower = better).
usage: python dev_summary.py [seed_dir ...]   (default ~/projects/acl2027/dev/s0)"""
import glob, os, re, sys
import numpy as np

dirs = sys.argv[1:] or [os.path.expanduser("~/projects/acl2027/dev/s0")]
rx = re.compile(r"results_(\w+?)_(?:False|True)_(\w+?)_(BiLSTM|BERT|GEMMA)")
res = {}   # (variant, cell) -> list of (bodega, pseudo)
for d in dirs:
    for f in glob.glob(f"{d}/*/results_*.txt"):
        var = os.path.basename(os.path.dirname(f))
        m = rx.search(os.path.basename(f))
        kv = dict(re.findall(r"^([A-Za-z .-]+):\s*(\S+)", open(f).read(), re.M))
        cell = (m.group(1), m.group(3), m.group(2))
        res.setdefault((var, cell), []).append(
            (float(kv["BODEGA score"]), float(kv.get("Pseudo-label accuracy", "nan"))))
cells = sorted({c for _, c in res})
order = ["none", "scmv3", "off"] + sorted({v for v, _ in res} - {"none", "scmv3", "off"})
vars_ = [v for v in order if any((v, c) in res for c in cells)]
mean = lambda v, c: np.mean([b for b, _ in res[(v, c)]]) if (v, c) in res else np.nan
ref = {c: mean("scmv3", c) for c in cells}
print(f"{len(cells)} cells, {len(dirs)} seed dir(s)\n")
print(f"{'variant':12s} {'n':>3s} {'mean':>6s} {'Δ vs scmv3':>10s} {'wins':>6s} {'pseudo':>6s}")
for v in vars_:
    have = [c for c in cells if (v, c) in res and not np.isnan(ref[c])]
    if not have:
        continue
    b = np.array([mean(v, c) for c in have]); r = np.array([ref[c] for c in have])
    ps = [p for c in have for _, p in res[(v, c)] if not np.isnan(p)]
    print(f"{v:12s} {len(have):3d} {b.mean():6.3f} {np.mean(b - r):+10.3f} "
          f"{int((b < r).sum()):3d}/{len(have):<2d} {np.mean(ps) if ps else float('nan'):6.3f}")
print("\nper cell (BODEGA):")
print(f"{'cell':28s}" + "".join(f"{v[:8]:>9s}" for v in vars_))
for c in cells:
    print(f"{'/'.join(c):28s}" + "".join(f"{mean(v, c):9.3f}" for v in vars_))
