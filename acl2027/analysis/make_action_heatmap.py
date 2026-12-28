"""Action-selection frequency of MACABEU (v2 runs, attack split): defence x attacker, pooled over
tasks, victims and seeds. Panels: offline, estimated without exploration, estimated with exploration."""
import glob, os, re
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.expanduser("~/projects/acl2027/table1")
ACT = ["none", "spellcheck", "unicode", "majority_vote@3", "majority_vote@7", "discretize", "spellcheck_mv@3", "char_noise@0.1"]
LAB = ["none", "spellcheck", "unicode", "MV@3", "MV@7", "discretize", "sc_mv@3", "char_noise"]
ATK = ["BERTattack", "PWWS", "DeepWordBug", "Genetic", "XARELLO"]
ROWS = [("MACABEU-off", "off"), ("estimated (no expl.)", "mv7_g"), ("estimated", "mv7_q")]
def parse(f):
    c = {}
    t = open(f).read()
    if "# Defense Action Distribution" not in t: return None
    for a in ACT:
        m = re.search(rf"^{re.escape(a)}:\s*(\d+)", t.split("# Defense Action Distribution")[1], re.M)
        c[a] = int(m.group(1)) if m else 0
    return c
C = {r: {a: defaultdict(int) for a in ATK} for _, r in ROWS}; N = defaultdict(int)
for _, r in ROWS:
    for f in glob.glob(f"{H}/s*/macabeu/{r}/results_*.txt"):
        m = re.search(r"results_\w+?_False_(\w+?)_(BiLSTM|BERT|GEMMA)", os.path.basename(f))
        if not m or m.group(1) not in ATK: continue
        c = parse(f)
        if c:
            for a in ACT: C[r][m.group(1)][a] += c[a]
            N[(r, m.group(1))] += 1
    for f in glob.glob(f"{H}/s*/xarello/{r}/online_stats_*_XARELLO.txt"):
        c = parse(f)
        if c:
            for a in ACT: C[r]["XARELLO"][a] += c[a]
            N[(r, "XARELLO")] += 1
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)
for ax, (title, r) in zip(axes, ROWS):
    M = np.full((len(ACT), len(ATK)), np.nan)
    for j, a in enumerate(ATK):
        tot = sum(C[r][a].values())
        if tot: M[:, j] = [100 * C[r][a][x] / tot for x in ACT]
    ax.imshow(np.nan_to_num(M, nan=0), cmap="Blues", vmin=0, vmax=60, aspect="auto")
    for i in range(len(ACT)):
        for j in range(len(ATK)):
            ax.text(j, i, "--" if np.isnan(M[i, j]) else f"{M[i, j]:.0f}", ha="center", va="center", fontsize=5.5,
                    color="white" if (not np.isnan(M[i, j]) and M[i, j] > 35) else "black")
    ax.set_xticks(range(len(ATK))); ax.set_xticklabels(["BERT-A.", "PWWS", "DWB", "Genetic", "XARELLO"], rotation=45, ha="right", fontsize=6)
    ax.set_yticks(range(len(ACT))); ax.set_yticklabels(LAB, fontsize=6); ax.set_title(title, fontsize=7)
fig.tight_layout(pad=0.3)
out = os.path.expanduser("~/projects/acl2027/paper_tables/fig_actions.pdf"); fig.savefig(out)
print({k: v for k, v in N.items()})
