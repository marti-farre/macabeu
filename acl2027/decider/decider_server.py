"""Serve pplx-decider-v1.1-27b as a BODEGA victim over localhost HTTP (decider env, py3.12).

OpenAttack/BODEGA run in py3.10, so the attack process talks to this server through
victims/decider_client.py. POST /prob {"task": T, "texts": [...]} -> {"probs": [[p0, p1], ...]}
(p1 = P(BODEGA label 1)). The model is deterministic, so answers are cached by (task, text).
Prompts chosen on dev (clean accuracy): PR2 A, FC A, HN B, RD A.
"""
import argparse, json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from decider_clean import PROMPTS, MAX_CHARS, load_model

SEP = " ~ "
CHOICE = {"PR2": "A", "FC": "A", "HN": "B", "RD": "A"}
model = None
cache = {}
stats = {"calls": 0, "texts": 0, "computed": 0, "t": 0.0}


def state(task, text):
    if task == "FC":     # BODEGA pairs arrive as "evidence ~ claim"
        ev, _, cl = text.partition(SEP) if SEP in text else text.partition("~")
        return f"Claim: {cl.strip()}\nEvidence: {ev.strip()}"[:MAX_CHARS]
    return text[:MAX_CHARS]


def probs(task, texts, bs):
    instr, f_desc, t_desc = PROMPTS[CHOICE[task]][task]
    q = {"type": "noul", "instructions": instr, "criteria": {"false": f_desc, "true": t_desc}}
    todo = [t for t in dict.fromkeys(texts) if (task, t) not in cache]
    if todo:
        t0 = time.time()
        with torch.no_grad():
            out = model.predict([{"state": state(task, t), "question": q} for t in todo], batch_size=bs)
        stats["t"] += time.time() - t0; stats["computed"] += len(todo)
        for t, p in zip(todo, out):
            cache[(task, t)] = [float(p[0]), float(p[1])]
    return [cache[(task, t)] for t in texts]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/stats":
            body = stats | {"cached": len(cache)}
        else:
            stats["calls"] += 1; stats["texts"] += len(req["texts"])
            body = {"probs": probs(req["task"], req["texts"], self.server.bs)}
        b = json.dumps(body).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time(); model = load_model()
    srv = HTTPServer(("127.0.0.1", a.port), H); srv.bs = a.batch_size
    print(f"READY port={a.port} loaded in {time.time() - t0:.0f}s", flush=True)
    srv.serve_forever()
