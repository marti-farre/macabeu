"""Clean accuracy and consistency of MACABEU-off for every sweep policy (one task/victim)."""
import argparse, glob, json, os, pathlib, sys
sys.path.insert(0, os.getcwd())   # macabeu/runs, not BODEGA/runs
import numpy as np, torch
from datasets import Dataset
from runs.eval_online import load_victim
from agent.defense_selector import RLDefenseSelector
from victims.transformer import readfromfile_generator
from utils.data_mappings import dataset_mapping, dataset_mapping_pairs
from utils.per_example import set_global_seeds, subset_indices
ap = argparse.ArgumentParser()
for a in ("task", "victim_model", "data_path", "model_path"): ap.add_argument(a)
ap.add_argument("--split", default="dev"); ap.add_argument("--limit", type=int, default=400)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
ap.add_argument("--glob", default="models_sweep/*")
a = ap.parse_args()
set_global_seeds(a.seed)
base, pre = load_victim(a.victim_model, pathlib.Path(a.model_path), a.task, torch.device("cuda"))
pairs = a.task == "FC"
ds = Dataset.from_generator(readfromfile_generator, gen_kwargs={"subset": a.split, "dir": pathlib.Path(a.data_path),
     "pretrained_model": pre, "trim_text": True, "with_pairs": pairs})
ds = ds.map(dataset_mapping_pairs if pairs else dataset_mapping)
keep = subset_indices(len(ds), a.split, a.limit)
if keep is not None: ds = ds.select(keep)
X = list(ds["x"]); y = np.array(ds["y"]); rows = []
pols = sorted(glob.glob(f"{a.glob}/{a.task}_{a.victim_model}.pth")) + [f"models_train/{a.task}_{a.victim_model}.pth"]
for pol in pols:
    sel = RLDefenseSelector(base, policy_path=pol, seed=42 + a.seed, verbose=False)
    P = [np.concatenate([sel.get_pred(X[i:i + 32]) for i in range(0, len(X), 32)]) for _ in range(2)]
    point = pathlib.Path(pol).parent.name
    r = {"task": a.task, "victim": a.victim_model, "split": a.split, "point": point,
         "acc": round(float(np.mean([(p == y).mean() for p in P])), 4), "consistency": round(float((P[0] == P[1]).mean()), 4)}
    rows.append(r); print(json.dumps(r), flush=True)
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
(out / f"clean_{a.task}_{a.victim_model}_{a.split}.json").write_text(json.dumps(rows, indent=1))
