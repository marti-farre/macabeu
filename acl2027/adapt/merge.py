"""Concatenate policy training data (NPZ): previous data + adaptive rows (types prefixed 'adapt<k>_')."""
import sys, numpy as np
prev, new, out, tag = sys.argv[1:5]
a, b = np.load(prev, allow_pickle=True), np.load(new, allow_pickle=True)
assert list(a["action_names"]) == list(b["action_names"])
np.savez(out, features=np.concatenate([a["features"], b["features"]]),
         rewards=np.concatenate([a["rewards"], b["rewards"]]),
         labels=np.concatenate([a["labels"], b["labels"]]),
         attack_types=np.concatenate([a["attack_types"], np.array([f"{tag}_{t}" for t in b["attack_types"]])]),
         action_names=a["action_names"])
print(f"merged {len(a['features'])} + {len(b['features'])} rows -> {out}")
