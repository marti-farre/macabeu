"""Clean (non-adversarial) accuracy of pplx-decider-v1.1-27b on the BODEGA tasks.

Zero-shot: each example becomes a binary ("noul") decision whose `true` option is
BODEGA label 1 (non-credible). Prompts are chosen on the dev split only; the
attack split is reported with the chosen prompt.

Run in the `decider` env (Python 3.12, transformers 5) on 2 GPUs:
    python decider_clean.py --tasks PR2 FC HN RD --split dev --n 400 --prompt A B
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

CKPT = sorted(Path.home().glob(
    "projects/hf/hub/models--perplexity-ai--pplx-decider-v1.1-27b/snapshots/*"))[0]
DATA = Path.home() / "projects/BODEGA/data"
MAX_CHARS = 20000          # keeps every state well under the 8,192-token limit

# BODEGA label 1 = non-credible: PR2 propaganda, FC refuted, HN hyperpartisan, RD rumour.
PROMPTS = {
    "A": {
        "PR2": ("Does this sentence from a news article use a propaganda technique "
                "(e.g. loaded language, name calling, exaggeration, appeal to fear, "
                "flag-waving, casting doubt, slogans)?",
                "No propaganda technique", "Uses a propaganda technique"),
        "FC": ("Given the evidence, is the claim refuted?",
               "The evidence supports the claim", "The evidence refutes the claim"),
        "HN": ("Is this news article hyperpartisan, i.e. written from an extreme, "
               "one-sided political position?",
               "Not hyperpartisan", "Hyperpartisan"),
        "RD": ("Does this social-media thread spread a rumour, i.e. an unverified claim "
               "circulating at the time of posting?",
               "Not a rumour", "A rumour"),
    },
    "B": {
        "PR2": ("Is this sentence propaganda?", "No", "Yes"),
        "FC": ("Does the evidence contradict the claim?", "No", "Yes"),
        "HN": ("Is this article hyperpartisan news?", "No", "Yes"),
        "RD": ("Is this a rumour?", "No", "Yes"),
    },
}


def load_model():
    """DecisionModel spread over all visible GPUs (bf16 weights do not fit one L40S)."""
    sys.path.insert(0, str(CKPT / "source" / "src"))
    import autojev.model as am
    orig_fp = am.Qwen3_5Model.from_pretrained

    def dispatched(*a, **k):
        k.setdefault("device_map", "auto")
        return orig_fp(*a, **k)

    am.Qwen3_5Model.from_pretrained = dispatched
    orig_to = am.DecisionModel.to
    am.DecisionModel.to = lambda self, *a, **k: self      # keep the dispatch
    try:
        model = am.DecisionModel(CKPT, device="cuda:0")
    finally:
        am.DecisionModel.to = orig_to
        am.Qwen3_5Model.from_pretrained = orig_fp
    # accelerate may return hidden states on any GPU; move them to the readout head.
    dev = next(model.readout.parameters()).device
    model.readout.register_forward_pre_hook(lambda m, args: tuple(a.to(dev) for a in args))
    model.eval()
    return model


def read_split(task, split, n):
    rows = []
    with open(DATA / task / f"{split}.tsv", newline="") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            label = int(r[0])
            if task == "FC":
                # BODEGA FC rows: label, source, evidence, claim
                text = f"Claim: {r[3]}\nEvidence: {r[2]}"
            else:
                text = r[2]
            rows.append((label, text.replace("\\n", "\n")[:MAX_CHARS]))
    if n and len(rows) > n:   # fixed, label-stratified-by-shuffle subset
        rng = np.random.RandomState(0)
        idx = rng.permutation(len(rows))[:n]
        rows = [rows[i] for i in sorted(idx)]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["PR2", "FC", "HN", "RD"])
    ap.add_argument("--split", default="dev", choices=["dev", "attack"])
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--prompt", nargs="+", default=["A"])
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--out", default=str(Path.home() / "projects/acl2027/decider"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); model = load_model()
    print(f"loaded in {time.time() - t0:.0f}s on", {str(p.device) for p in model.backbone.parameters()}, flush=True)
    summary = []
    for task in a.tasks:
        rows = read_split(task, a.split, a.n)
        y = np.array([r[0] for r in rows])
        for pv in a.prompt:
            instr, f_desc, t_desc = PROMPTS[pv][task]
            q = {"type": "noul", "instructions": instr, "criteria": {"false": f_desc, "true": t_desc}}
            t1 = time.time()
            with torch.no_grad():
                probs = np.array(model.predict([{"state": r[1], "question": q} for r in rows],
                                               batch_size=a.batch_size), dtype=float)
            dt = time.time() - t1
            p1 = probs[:, 1]
            pred = (p1 >= 0.5).astype(int)
            acc = float((pred == y).mean())
            f1s = []
            for c in (0, 1):
                tp = ((pred == c) & (y == c)).sum(); fp = ((pred == c) & (y != c)).sum(); fn = ((pred != c) & (y == c)).sum()
                f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
            # best threshold on this split (diagnostic only: shows calibration vs ranking)
            ths = np.linspace(0.05, 0.95, 19)
            best = max(ths, key=lambda t: ((p1 >= t).astype(int) == y).mean())
            res = {"task": task, "split": a.split, "prompt": pv, "n": len(rows),
                   "acc": round(acc, 4), "macro_f1": round(float(np.mean(f1s)), 4),
                   "gold_pos": round(float(y.mean()), 3), "pred_pos": round(float(pred.mean()), 3),
                   "acc_best_threshold": round(float(((p1 >= best).astype(int) == y).mean()), 4),
                   "best_threshold": round(float(best), 2),
                   "sec_per_example": round(dt / len(rows), 4)}
            summary.append(res); print(json.dumps(res), flush=True)
            np.save(out / f"probs_{task}_{a.split}_{pv}.npy", probs)
    (out / f"clean_{a.split}_{'_'.join(a.prompt)}.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
