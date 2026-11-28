"""Progress of the resumable EACL cells, read from their checkpoints."""
import glob, os, sys, time
import torch
os.chdir(os.path.expanduser("~/macabeu"))
rows = []
for f in sorted(glob.glob("checkpoints/eacl/*.pt")):
    if f.endswith(".done.pt"):
        continue
    s = torch.load(f, map_location="cpu", weights_only=False)
    m = s["meta"]; n = s.get("next_i", s.get("next")); N = m["dataset_len"]
    mode = "offline" if m["script"] == "eval_defense_agent" else ("estimated" if m.get("label_source") == "mv7" else "oracle")
    el = s["elapsed"]; eta = el / n * (N - n) if n else float("nan")
    age = (time.time() - os.path.getmtime(f)) / 60
    rows.append(f"  {mode:9} {m['task']}-{m['attack']:12} {n:>4}/{N}  {100*n/N:5.1f}%  "
                f"{el/86400:5.2f} d fets  ~{eta/86400:5.1f} d restants  (desat fa {age:.0f} min)")
done = sorted(os.path.basename(f) for f in glob.glob("checkpoints/eacl/*.done.pt"))
print("\n".join(rows) if rows else "  (cap cel·la en curs amb checkpoint)")
if done:
    print("  acabades: " + ", ".join(done))
