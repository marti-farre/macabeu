"""Clean accuracy AND consistency of every defence row (ACL 2027 revision of tab:clean-accuracy).

accuracy    = mean over R independent passes of accuracy on unattacked inputs
consistency = fraction of texts that get the same decision in two queries in a row
              (1.0 for deterministic defences; randomised defences can answer differently)
Rows: the 8 static actions (+2 candidates), MACABEU-off (frozen policy), and online MACABEU
(oracle / estimated mv7; exploration as in the paper 'q' or none 'g'), adapting on clean
traffic exactly as runs/eval_clean_accuracy_online.py does.
usage: python runs/eval_clean_v2.py TASK VICTIM DATA MODEL POLICY OUT [--split attack] [--seed 0]
"""
import argparse, json, pathlib, sys
import numpy as np
from datasets import Dataset

from runs.eval_online import load_victim
from agent.defense_selector import RLDefenseSelector
from agent.online_selector import OnlineRLDefenseSelector
from defenses.preprocessing import get_defense
from victims.transformer import readfromfile_generator
from utils.data_mappings import dataset_mapping, dataset_mapping_pairs
from utils.per_example import set_global_seeds, subset_indices

STATIC = [("none", 0), ("spellcheck", 0), ("unicode", 0), ("majority_vote", 3), ("majority_vote", 7),
          ("discretize", 0), ("spellcheck_mv", 3), ("char_noise", 0.10), ("char_masking", 0.10), ("unicode_mv", 3)]
ONLINE = {"oracle_q": ("oracle", 1.0, 0.05), "oracle_g": ("oracle", 0.0, 0.0),
          "mv7_q": ("mv7", 1.0, 0.05), "mv7_g": ("mv7", 0.0, 0.0)}


def batched(victim, X, bs=32):
    return np.concatenate([victim.get_pred(X[i:i + bs]) for i in range(0, len(X), bs)])


def main():
    ap = argparse.ArgumentParser()
    for a in ("task", "victim_model", "data_path", "model_path", "policy_path", "out"):
        ap.add_argument(a)
    ap.add_argument("--split", default="attack")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--statics", nargs="*", default=None, help="subset of static rows, e.g. none_0 spellcheck_mv_3")
    ap.add_argument("--online", nargs="*", default=None, help="subset of online rows, e.g. mv7_g mv7_q")
    ap.add_argument("--no_off", action="store_true")
    a = ap.parse_args()
    import torch
    dev = torch.device("cuda")
    set_global_seeds(a.seed)
    base, pretrained = load_victim(a.victim_model, pathlib.Path(a.model_path), a.task, dev)
    pairs = a.task == "FC"
    ds = Dataset.from_generator(readfromfile_generator, gen_kwargs={"subset": a.split, "dir": pathlib.Path(a.data_path),
         "pretrained_model": pretrained, "trim_text": True, "with_pairs": pairs})
    ds = ds.map(dataset_mapping_pairs if pairs else dataset_mapping)
    keep = subset_indices(len(ds), a.split, a.limit)
    if keep is not None:
        ds = ds.select(keep)
    X = list(ds["x"]); y = np.array(ds["y"])
    rows = []

    def record(name, passes, consistency, extra=None):
        accs = [float((p == y).mean()) for p in passes]
        r = {"task": a.task, "victim": a.victim_model, "split": a.split, "seed": a.seed, "row": name,
             "n": len(y), "acc": round(float(np.mean(accs)), 4), "acc_sd": round(float(np.std(accs)), 4),
             "consistency": round(float(consistency), 4)}
        if extra: r.update(extra)
        rows.append(r); print(json.dumps(r), flush=True)

    s = 42 + a.seed
    for name, p in STATIC:
        if a.statics is not None and f"{name}_{p}" not in a.statics:
            continue
        d = get_defense(name, base, param=p, seed=s, verbose=False)
        P = [batched(d, X) for _ in range(a.passes)]
        record(f"{name}_{p}", P, (P[0] == P[1]).mean())
    if not a.no_off:
        off = RLDefenseSelector(base, policy_path=a.policy_path, seed=s, verbose=False)
        P = [batched(off, X) for _ in range(a.passes)]
        record("off", P, (P[0] == P[1]).mean())
    for name, (ls, mx, mn) in ONLINE.items():
        if a.online is not None and name not in a.online:
            continue
        set_global_seeds(a.seed)
        on = OnlineRLDefenseSelector(base, seed=s, max_eps=mx, min_eps=mn, warmup_examples=50,
                                     pretrained_path=a.policy_path, label_source=ls, reward_mode="hard",
                                     verbose=False)
        p1, p2 = [], []
        for i, x in enumerate(X):          # stream: two queries of the same text, then learn
            q1 = int(on.get_pred([x])[0]); q2 = int(on.get_pred([x])[0])
            p1.append(q1); p2.append(q2)
            on.observe_result(int(y[i]), q2)   # reward for the last served decision
        p1, p2 = np.array(p1), np.array(p2)
        hits = getattr(on, "pseudo_hits", [])
        record(name, [p1, p2], (p1 == p2).mean(),
               {"pseudo_acc": round(float(np.mean(hits)), 4)} if hits else None)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"clean_{a.task}_{a.victim_model}_{a.split}_s{a.seed}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
