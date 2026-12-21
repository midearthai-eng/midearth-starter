#!/usr/bin/env python3
"""Fine-tune a MidEarth Mega Pool base model without changing its architecture.

What it does, in plain terms:
  1. Loads the game's base.onnx (download it with examples/mega_pool_upload.py).
  2. Finds the policy's final linear layer (the "head") that produces the
     3 continuous actions: [0] forward/back, [1] strafe, [2] rotate.
  3. Generates synthetic 5x40x40 observations and asks a simple hand-written
     "teacher" what to do in each one.
  4. Refits only the head's weights so the network imitates the teacher
     (ridge regression on the layer's input features), and writes them back
     into the same initializers. Node graph, names and shapes stay identical.
  5. Runs training/check_architecture.py logic on the result.

This is a starting point, not a winning strategy. It gives you a model that
uploads cleanly and behaves sensibly, so you can iterate: improve the teacher,
swap in your own simulator data, or replace step 4 with RL.

ASSUMPTIONS to check against your game (see skill.md, section on Mega Pools):
  * The 40x40 grid is egocentric with the agent at the centre and "forward"
    toward row 0. If your agent drives the wrong way, flip FORWARD_SIGN.
  * Channel meanings follow the table in skill.md (green food = ch 0, etc.).

    python training/finetune_onnx.py --game foodcollector \
        --base models/foodcollector/base.onnx --out models/foodcollector/tuned.onnx
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_architecture import compare  # noqa: E402

GRID = 40
CENTER = (GRID - 1) / 2.0
FORWARD_SIGN = 1.0  # set to -1.0 if forward is toward row 39 in your game
ACTION_OUTPUT = "continuous_actions"

# ----------------------------------------------------------------- teachers
_ys, _xs = np.mgrid[0:GRID, 0:GRID].astype(np.float32)
_DY, _DX = (CENTER - _ys), (_xs - CENTER)          # +dy = ahead, +dx = right
_DIST = np.sqrt(_DY ** 2 + _DX ** 2) + 1.0


def _pull(channel: np.ndarray) -> tuple[float, float]:
    """Distance-weighted pull toward the mass in a channel (ahead, right)."""
    w = channel / (_DIST ** 2)
    return float((w * _DY).sum()), float((w * _DX).sum())


def _to_action(ahead: float, right: float) -> np.ndarray:
    norm = max(1e-6, (ahead ** 2 + right ** 2) ** 0.5)
    a, r = ahead / norm, right / norm
    return np.array([FORWARD_SIGN * max(a, 0.2), 0.6 * r, 0.8 * r], dtype=np.float32)


def teacher_foodcollector(obs):
    ga, gr = _pull(obs[0])           # good food
    ba, br = _pull(obs[3])           # bad food
    wa, wr = _pull(obs[2])           # walls
    return _to_action(ga - 1.5 * ba - 0.5 * wa, gr - 1.5 * br - 0.5 * wr)


def teacher_territorycontrol(obs):
    na, nr = _pull(obs[2])           # neutral tiles
    ea, er = _pull(obs[1])           # tiles other agents own
    wa, wr = _pull(obs[3])           # walls / out of bounds
    return _to_action(na + 0.7 * ea - 0.8 * wa, nr + 0.7 * er - 0.8 * wr)


def teacher_signal(obs):
    za, zr = _pull(obs[0])           # beacon zone + bearing gradient
    oa, orr = _pull(obs[2])          # arena boundary
    return _to_action(za - 0.6 * oa, zr - 0.6 * orr)


TEACHERS = {"foodcollector": teacher_foodcollector,
            "territorycontrol": teacher_territorycontrol,
            "signal": teacher_signal}

# channels that hold sparse "things" vs whole-channel scalars, per game
LAYOUT = {"foodcollector": {"sparse": [0, 1, 3], "walls": 2, "scalar": []},
          "territorycontrol": {"sparse": [0, 1, 2, 4], "walls": 3, "scalar": []},
          "signal": {"sparse": [0, 1], "walls": 2, "scalar": [3, 4]}}


def synthetic_obs(game: str, n: int, rng: np.random.Generator) -> np.ndarray:
    lay = LAYOUT[game]
    obs = np.zeros((n, 5, GRID, GRID), dtype=np.float32)
    for i in range(n):
        for ch in lay["sparse"]:
            for _ in range(rng.integers(0, 6)):
                y, x = rng.integers(0, GRID, size=2)
                r = rng.integers(1, 4)
                obs[i, ch, max(0, y - r):y + r, max(0, x - r):x + r] = 1.0
        if rng.random() < 0.5:                      # a wall segment
            side = rng.integers(0, 4)
            k = rng.integers(0, 8)
            sl = [slice(None)] * 2
            sl[side % 2] = slice(0, k) if side < 2 else slice(GRID - k, GRID)
            obs[i, lay["walls"]][tuple(sl)] = 1.0
        for ch in lay["scalar"]:
            obs[i, ch] = rng.random()
    return obs

# ------------------------------------------------------------ graph helpers


def _producers(graph):
    return {o: n for n in graph.node for o in n.output}


def _const(model, name):
    for t in model.graph.initializer:
        if t.name == name:
            return numpy_helper.to_array(t)
    for n in model.graph.node:
        if n.op_type == "Constant" and n.output[0] == name:
            return numpy_helper.to_array(n.attribute[0].t)
    return None


def _scalar(x) -> float:
    return float(np.asarray(x, dtype=np.float64).reshape(-1)[0])


def _has_random_ancestor(name, prod, seen=None):
    seen = set() if seen is None else seen
    n = prod.get(name)
    if n is None or name in seen:
        return False
    seen.add(name)
    if n.op_type.startswith("Random"):
        return True
    return any(_has_random_ancestor(i, prod, seen) for i in n.input)


def find_head(model):
    """Walk back from the action output to the last linear layer.

    Returns (head_input_name, weight_init, bias_init_or_None, transB, post_ops)
    where post_ops is the list of elementwise steps between the layer and the
    output, used to turn teacher actions into pre-activation targets."""
    g = model.graph
    prod = _producers(g)
    names = [o.name for o in g.output]
    out = ACTION_OUTPUT if ACTION_OUTPUT in names else names[0]
    post, cur, bias = [], out, None
    for _ in range(50):
        n = prod.get(cur)
        if n is None:
            break
        op = n.op_type
        if op in ("Identity", "Cast"):
            cur = n.input[0]
        elif op == "Tanh":
            post.append(("tanh",)); cur = n.input[0]
        elif op == "Clip":
            lo = _const(model, n.input[1]) if len(n.input) > 1 and n.input[1] else -np.inf
            hi = _const(model, n.input[2]) if len(n.input) > 2 and n.input[2] else np.inf
            post.append(("clip", _scalar(lo), _scalar(hi))); cur = n.input[0]
        elif op in ("Mul", "Div"):
            c0, c1 = _const(model, n.input[0]), _const(model, n.input[1])
            c, x = (c1, n.input[0]) if c1 is not None else (c0, n.input[1])
            if c is None or np.size(c) != 1:
                raise SystemExit(f"Unsupported {op} after the head ({n.name}); pass --help.")
            s = _scalar(c) if op == "Mul" else 1.0 / _scalar(c)
            post.append(("scale", s)); cur = x
        elif op == "Add":
            a, b = n.input
            bconst = _const(model, b) if _const(model, a) is None else _const(model, a)
            other = a if _const(model, b) is not None else b
            if bconst is not None and prod.get(other) is not None and \
                    prod[other].op_type in ("MatMul",):
                bias = b if _const(model, b) is not None else a
                cur = other
                continue
            if _has_random_ancestor(b, prod):
                post.append(("noise",)); cur = a          # mean + noise: ignore noise
            elif _has_random_ancestor(a, prod):
                post.append(("noise",)); cur = b
            else:
                raise SystemExit(f"Unsupported Add before the output ({n.name}).")
        elif op == "Gemm":
            tb = next((at.i for at in n.attribute if at.name == "transB"), 0)
            return n.input[0], n.input[1], (n.input[2] if len(n.input) > 2 else None), tb, post
        elif op == "MatMul":
            return n.input[0], n.input[1], bias, 0, post
        else:
            raise SystemExit(f"Stopped at {op} ({n.name}) before finding a linear head. "
                             "Edit find_head() for this graph.")
    raise SystemExit("Could not find the head layer.")


def to_preactivation(actions, post):
    y = actions.astype(np.float64)
    for step in post:                       # post is ordered output -> head
        if step[0] == "scale":
            y = y / step[1]
        elif step[0] == "clip":
            lo, hi = step[1], step[2]
            pad = 0.05 * (hi - lo) if np.isfinite(hi - lo) else 0.0
            y = np.clip(y, lo + pad, hi - pad)
        elif step[0] == "tanh":
            y = np.arctanh(np.clip(y, -0.95, 0.95))
    return y


def run_with_features(model, feat_name, obs):
    m = copy.deepcopy(model)
    m.graph.output.append(onnx.helper.make_empty_tensor_value_info(feat_name))
    sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    feats = []
    for i in range(0, len(obs), 256):
        feats.append(sess.run([feat_name], {inp.name: obs[i:i + 256]})[0])
    return np.concatenate(feats).reshape(len(obs), -1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", choices=sorted(TEACHERS), required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--samples", type=int, default=4000)
    ap.add_argument("--ridge", type=float, default=1e-2)
    ap.add_argument("--blend", type=float, default=1.0,
                    help="1.0 = use the fitted head; 0.5 = halfway from the base weights")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = args.out or args.base.with_name("tuned.onnx")

    model = onnx.load(str(args.base))
    feat, w_name, b_name, trans_b, post = find_head(model)
    print(f"Head: input={feat} weight={w_name} bias={b_name} transB={trans_b} post={post}")

    rng = np.random.default_rng(args.seed)
    obs = synthetic_obs(args.game, args.samples, rng)
    teacher = TEACHERS[args.game]
    acts = np.stack([teacher(o) for o in obs])
    H = run_with_features(model, feat, obs).astype(np.float64)
    Y = to_preactivation(acts, post)

    inits = {t.name: t for t in model.graph.initializer}
    W_old = numpy_helper.to_array(inits[w_name])
    W_old_k = W_old.T if trans_b else W_old                  # (d, 3)
    if W_old_k.shape != (H.shape[1], Y.shape[1]):
        raise SystemExit(f"Head shape {W_old_k.shape} does not match features "
                         f"{H.shape[1]} x actions {Y.shape[1]}.")
    Hb = np.hstack([H, np.ones((len(H), 1))])
    reg = args.ridge * np.eye(Hb.shape[1]); reg[-1, -1] = 0
    sol = np.linalg.solve(Hb.T @ Hb + reg, Hb.T @ Y)
    W_fit, b_fit = sol[:-1], sol[-1]
    W_new = (1 - args.blend) * W_old_k + args.blend * W_fit
    W_store = (W_new.T if trans_b else W_new).astype(W_old.dtype)
    inits[w_name].CopyFrom(numpy_helper.from_array(W_store, w_name))
    if b_name and b_name in inits:
        b_old = numpy_helper.to_array(inits[b_name])
        b_new = ((1 - args.blend) * b_old.reshape(-1) + args.blend * b_fit).reshape(b_old.shape)
        inits[b_name].CopyFrom(numpy_helper.from_array(b_new.astype(b_old.dtype), b_name))
    elif not b_name:
        print("Note: head has no bias; the fitted bias is dropped.")

    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out))
    problems = compare(args.base, out)
    if problems:
        print("Architecture check FAILED:\n  " + "\n  ".join(problems))
        return 1

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    test = synthetic_obs(args.game, 500, np.random.default_rng(args.seed + 1))
    want = np.stack([teacher(o) for o in test])
    got = sess.run([ACTION_OUTPUT if any(o.name == ACTION_OUTPUT for o in sess.get_outputs())
                    else sess.get_outputs()[0].name], {sess.get_inputs()[0].name: test})[0]
    sign_match = np.mean(np.sign(got[:, 1:]) == np.sign(want[:, 1:]))
    print(f"Saved {out}. Architecture check passed.")
    print(f"Held-out agreement with the teacher on turn direction: {sign_match:.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
