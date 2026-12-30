"""Resumable evaluation state for long MACABEU runs.

Long Gemma cells (HN, RD) can exceed the 14-day SLURM wall-clock limit and have
been lost to node failures twice. This module saves everything a run depends on
at example boundaries, so that a resumed run continues exactly as the
uninterrupted run would have:

  * loop position and running counters,
  * the BODEGA scorer's accumulated (original, adversarial) pairs,
  * the online agent (policy network, Adam state, epsilon schedule, replay buffer,
    statistics) when there is one,
  * every random-number generator: the global ones (random, numpy, torch, CUDA)
    and the private ones held by defence wrappers (``self.rng``,
    ``self.np_rng``), found by walking the object graph.

Nothing here changes behaviour when checkpointing is not requested.
"""

import os
import pathlib
import random
import types

import numpy as np
import torch

FORMAT_VERSION = 1

_SKIP_TYPES = (str, bytes, int, float, bool, type(None), complex,
               np.ndarray, torch.Tensor, torch.nn.Module,
               types.ModuleType, types.FunctionType, types.BuiltinFunctionType,
               types.MethodType, type)
_MAX_CONTAINER = 500
_MAX_DEPTH = 8


# ---------------------------------------------------------------- RNG handling

def _collect_rngs(obj, path, out, seen, depth):
    if depth > _MAX_DEPTH or id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, random.Random):          # includes SystemRandom subclasses
        out[path] = obj
        return
    if isinstance(obj, np.random.RandomState):
        out[path] = obj
        return
    if isinstance(obj, np.random.Generator):
        out[path] = obj
        return
    if isinstance(obj, torch.Generator):
        out[path] = obj
        return
    if isinstance(obj, _SKIP_TYPES):
        return
    if isinstance(obj, dict):
        if len(obj) > _MAX_CONTAINER:
            return
        for k, v in obj.items():
            _collect_rngs(v, f"{path}[{k!r}]", out, seen, depth + 1)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > _MAX_CONTAINER:
            return
        for i, v in enumerate(obj):
            _collect_rngs(v, f"{path}[{i}]", out, seen, depth + 1)
    elif hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            _collect_rngs(v, f"{path}.{k}", out, seen, depth + 1)


def find_rngs(roots: dict) -> dict:
    """Map a stable attribute path -> generator object, for every private RNG
    reachable from ``roots`` (e.g. {'victim': ..., 'attacker': ...})."""
    out, seen = {}, set()
    for name, obj in roots.items():
        _collect_rngs(obj, name, out, seen, 0)
    return out


def _rng_state(g):
    if isinstance(g, random.Random):
        return ("py", g.getstate())
    if isinstance(g, np.random.RandomState):
        return ("np", g.get_state())
    if isinstance(g, np.random.Generator):
        return ("npg", g.bit_generator.state)
    if isinstance(g, torch.Generator):
        return ("torch", g.get_state())
    raise TypeError(type(g))


def _set_rng_state(g, kind_state):
    kind, st = kind_state
    if kind == "py":
        g.setstate(st)
    elif kind == "np":
        g.set_state(st)
    elif kind == "npg":
        g.bit_generator.state = st
    elif kind == "torch":
        g.set_state(st)


def object_rng_states(roots: dict) -> dict:
    return {p: _rng_state(g) for p, g in find_rngs(roots).items()}


def restore_object_rng_states(roots: dict, saved: dict):
    live = find_rngs(roots)
    missing = sorted(set(saved) - set(live))
    extra = sorted(set(live) - set(saved))
    if missing or extra:
        raise RuntimeError(
            "RNG layout differs from the checkpoint, refusing to resume "
            f"(missing={missing[:5]}, unexpected={extra[:5]})")
    for p, st in saved.items():
        _set_rng_state(live[p], st)
    return len(saved)


def global_rng_state() -> dict:
    st = {"py": random.getstate(), "np": np.random.get_state(),
          "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_global_rng_state(st: dict):
    random.setstate(st["py"])
    np.random.set_state(st["np"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


# ------------------------------------------------------------- scorer handling

def scorer_pairs(scorer):
    return [(p.s1, p.s2) for p in scorer.promises]


def restore_scorer(scorer, pairs):
    assert not scorer.promises, "scorer must be fresh before restoring"
    for s1, s2 in pairs:
        scorer.after_attack({"x": s1}, s2)


# -------------------------------------------------------- online agent state

def online_agent_state(sel) -> dict:
    pol = sel.policy
    return {
        "net": {k: v.detach().cpu().clone() for k, v in pol.net.state_dict().items()},
        "optimizer": pol.optimizer.state_dict(),
        "eps": pol.eps, "max_eps": pol.max_eps, "min_eps": pol.min_eps,
        "warmup_steps": pol.warmup_steps, "step_count": pol.step_count,
        "replay_buffer": list(sel.replay_buffer.buffer),
        "replay_index": sel.replay_buffer.index,
        "replay_capacity": sel.replay_buffer.capacity,
        "action_counts": sel.action_counts.copy(),
        "example_count": sel.example_count,
        "total_reward": sel.total_reward,
        "reward_history": list(sel.reward_history),
        "current": (sel._current_features, sel._current_action, sel._current_text),
        "pseudo_hits": list(getattr(sel, "pseudo_hits", [])),
    }


def restore_online_agent(sel, st: dict):
    pol = sel.policy
    pol.net.load_state_dict(st["net"] if "net" in st else st["q_net"])  # "q_net": older checkpoints
    pol.optimizer.load_state_dict(st["optimizer"])
    pol.eps, pol.max_eps, pol.min_eps = st["eps"], st["max_eps"], st["min_eps"]
    pol.warmup_steps, pol.step_count = st["warmup_steps"], st["step_count"]
    if sel.replay_buffer.capacity != st["replay_capacity"]:
        raise RuntimeError("replay buffer capacity differs from checkpoint")
    sel.replay_buffer.buffer = list(st["replay_buffer"])
    sel.replay_buffer.index = st["replay_index"]
    sel.action_counts[:] = st["action_counts"]
    sel.example_count = st["example_count"]
    sel.total_reward = st["total_reward"]
    sel.reward_history = list(st["reward_history"])
    sel._current_features, sel._current_action, sel._current_text = st["current"]
    if hasattr(sel, "pseudo_hits"):          # absent in checkpoints made before 28/11
        sel.pseudo_hits = list(st.get("pseudo_hits", []))


# ------------------------------------------------------------------ file I/O

def save(path, state: dict):
    """Atomic write: a crash mid-save never leaves a truncated checkpoint."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    state = dict(state, format_version=FORMAT_VERSION)
    torch.save(state, tmp)
    with open(tmp, "rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load(path) -> dict:
    st = torch.load(path, map_location="cpu", weights_only=False)
    if st.get("format_version") != FORMAT_VERSION:
        raise RuntimeError(f"unsupported checkpoint format in {path}")
    return st


def check_meta(saved: dict, current: dict, path):
    diff = {k: (saved.get(k), v) for k, v in current.items() if saved.get(k) != v}
    if diff:
        raise RuntimeError(f"checkpoint {path} was made with different settings: {diff}")


def mark_done(path):
    """Keep the final checkpoint for audit, but out of the resume path."""
    path = pathlib.Path(path)
    if path.exists():
        os.replace(path, path.with_suffix(".done.pt"))
