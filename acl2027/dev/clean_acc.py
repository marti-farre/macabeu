"""Clean (no attack) accuracy of the BiLSTM victim under each candidate defence,
on the same dev subset (and the attack split). Repeated draws show how random a defence is."""
import json, pathlib, sys
import numpy as np, torch
from datasets import Dataset
sys.path.insert(0, ".")
from victims.transformer import readfromfile_generator, PRETRAINED_BERT
from victims.bilstm import VictimBiLSTM
from defenses.preprocessing import get_defense
from utils.data_mappings import dataset_mapping, dataset_mapping_pairs
from utils.per_example import subset_indices

DEFS = [("none", 0), ("spellcheck", 0), ("unicode", 0), ("majority_vote", 3), ("majority_vote", 7),
        ("discretize", 0), ("spellcheck_mv", 3), ("char_noise", 0.10), ("char_masking", 0.10), ("unicode_mv", 3)]
dev = torch.device("cuda")
out = []
for task in ["PR2", "FC", "HN", "RD"]:
    D = pathlib.Path("data") / task; pairs = task == "FC"
    victim = VictimBiLSTM(D / "BiLSTM-512.pth", task, dev)
    for split, n in (("dev", 400), ("attack", None)):
        ds = Dataset.from_generator(readfromfile_generator, gen_kwargs={"subset": split, "dir": D,
             "pretrained_model": PRETRAINED_BERT, "trim_text": True, "with_pairs": pairs})
        ds = ds.map(dataset_mapping_pairs if pairs else dataset_mapping)
        keep = subset_indices(len(ds), split, n)
        if keep is not None: ds = ds.select(keep)
        X = list(ds["x"]); y = np.array(ds["y"])
        for name, p in DEFS:
            dv = get_defense(name, victim, param=p, seed=42, verbose=False)
            preds = [np.concatenate([dv.get_pred(X[i:i + 32]) for i in range(0, len(X), 32)]) for _ in range(3)]
            accs = [float((pr == y).mean()) for pr in preds]
            agree = float((preds[0] == preds[1]).mean())   # same text, two draws -> same answer?
            r = {"task": task, "split": split, "defense": f"{name}_{p}", "n": len(y),
                 "acc": round(np.mean(accs), 4), "acc_sd": round(float(np.std(accs)), 4),
                 "self_agreement": round(agree, 4)}
            out.append(r); print(json.dumps(r), flush=True)
pathlib.Path.home().joinpath("projects/acl2027/dev/clean_acc_BiLSTM.json").write_text(json.dumps(out, indent=1))
