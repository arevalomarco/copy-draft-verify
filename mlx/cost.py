"""Pass costs of the laptop target and drafters, and the decoder's per-cycle overheads (docs/FORMATS.md section 2).

  uv run --python 3.11 --with mlx==0.32.5 --with mlx-lm --with numpy python cost.py --out out/superrun/cost_m3pro.json

verify: an r-row pass of the 4-bit 4B (argmax of every row, then the rows are forgotten) on L cached tokens.
drafter: the same for each drafter in 4-bit with the sliding-window cache of models.WindowCache (sink SINK, window
W, slack 1,024); L is the target context, and `slots` the keys the window cache holds there. plain: one plain
decoding step (one-row pass, sampler, read back) by context. Every cell is the median of REPS warm repetitions,
rows in random order within each repetition, all in one process. Sections already in --out are kept, so an
interrupted run resumes.
"""

import argparse
import json
import os
import random
import time

import mlx.core as mx
import numpy as np

import models as C

REPS = 30
SINK = 256  # about a prompt's length: the decoder's window cache keeps the whole prompt
ROWS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
CTX = (512, 1024, 2048, 4096, 8192, 16384, 24576, 32768)
DRAFT_ROWS = (1, 2, 4, 8, 16)
DRAFT_CTX = (512, 1024, 2048, 4096, 8192)  # the window caps the keys, so longer contexts cost the same as 8K


def extend(model, cache, toks, upto, have, chunk=512):
    while have < upto:
        j = min(have + chunk, upto)
        model(mx.array(toks[have:j])[None], cache=cache)
        mx.eval([c.keys for c in cache])
        mx.clear_cache()
        have = j
    return have


def timed(model, cache, toks, n):
    x = mx.array(toks[:n])[None]
    t0 = time.perf_counter()
    y = mx.argmax(model(x, cache=cache)[0], axis=-1)
    mx.eval(y, [c.keys for c in cache])
    dt = time.perf_counter() - t0
    for c in cache:
        c.trim(n)
    return dt * 1e3


def stats(xs):
    return {"ms": float(np.median(xs)), "p10": float(np.percentile(xs, 10)), "p90": float(np.percentile(xs, 90)), "n": len(xs)}


def rounds(fn, keys, reps=REPS):
    """{key: stats} over `reps` rounds, each timing every key once in random order."""
    for k in keys:
        fn(k)
    res = {k: [] for k in keys}
    for _ in range(reps):
        for k in random.sample(list(keys), len(keys)):
            res[k].append(fn(k))
    return {k: stats(v) for k, v in res.items()}


def grid(model, ctxs, rows, sink=0, window=0, plain=False):
    toks = [random.randrange(1000, 100000) for _ in range(max(ctxs) + max(rows))]
    cache = C.make_cache(model, sink=sink, window=window)
    have, out = 0, []
    for L in ctxs:
        have = extend(model, cache, toks, L, have)
        rt = toks[L:L + max(rows)]
        res = rounds(lambda n: timed(model, cache, rt, n), rows)
        slots = cache[0].n if window else L
        out += [{"r": n, "L": L, "slots": slots, **res[n]} for n in rows]
        line = f"   L={L:6d} slots={slots:6d} " + " ".join(f"{n}:{res[n]['ms']:.2f}" for n in rows)
        if plain:
            def step(_):
                t0 = time.perf_counter()
                lg = model(mx.array([[rt[0]]]), cache=cache)
                C.sample_rows(lg[0], [L], 0).tolist()
                dt = time.perf_counter() - t0
                for c in cache:
                    c.trim(1)
                return dt * 1e3
            p = rounds(step, [0])[0]
            out[-1]["plain"] = {"L": L, **p}
            line += f" | plain step {p['ms']:.2f}"
        print(line, flush=True)
    return out


def overheads(model):
    """Per-cycle costs outside the passes: sampler by rows, cache rollback by rows, a host round trip, and the
    copy lookup (match and index update) on the recorded 2,500-token laptop traces."""
    from lookup import Lookup
    from traces import load_traces

    out = []
    lg = mx.random.normal((max(ROWS), model.args.vocab_size)).astype(mx.bfloat16)
    mx.eval(lg)

    def sample(n):
        t0 = time.perf_counter()
        C.sample_rows(lg[:n], list(range(1000, 1000 + n)), 0).tolist()
        return (time.perf_counter() - t0) * 1e3

    out += [{"what": "sample", "r": n, **s} for n, s in rounds(sample, ROWS).items()]
    cache = C.make_cache(model)
    extend(model, cache, [random.randrange(1000, 100000) for _ in range(4096 + 64)], 4096, 0)

    def rollback(n):
        model(mx.array([[1] * n]), cache=cache)
        mx.eval([c.keys for c in cache])
        t0 = time.perf_counter()
        for c in cache:
            c.trim(n)
        return (time.perf_counter() - t0) * 1e3

    out += [{"what": "rollback", "r": n, **s} for n, s in rounds(rollback, ROWS).items()]

    def host(_):
        t0 = time.perf_counter()
        (mx.array([1, 2, 3])[None] + 1).tolist()
        return (time.perf_counter() - t0) * 1e3

    out.append({"what": "host_per_cycle", **rounds(host, [0], reps=300)[0], "note": "array from a list, one trivial kernel, read back"})
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(C.STUDENT)
    match, adv = [], []
    for t in load_traces(tok):
        ctx = list(t["prompt"]) + list(t["gen"])
        lk = Lookup(ctx, len(t["prompt"]))
        for pos in range(len(t["prompt"]) + 1, len(ctx)):
            t0 = time.perf_counter()
            lk.advance(pos)
            t1 = time.perf_counter()
            lk.match(pos, 1)
            t2 = time.perf_counter()
            adv.append((t1 - t0) * 1e3)
            match.append((t2 - t1) * 1e3)
    out.append({"what": "lookup", "L": 2500, **stats(match), "note": "every position of the 32 recorded 2,500-token traces"})
    out.append({"what": "index_update_per_token", **stats(adv)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="verify,drafter,overhead")
    ap.add_argument("--drafters", default="base,L10")
    ap.add_argument("--windows", default="256,1024,4096")
    ap.add_argument("--ctx", default=",".join(map(str, CTX)))
    ap.add_argument("--rows", default="", help="verify: add these row counts to an existing grid")
    ap.add_argument("--attn", default="auto", choices=["stock", "auto"])
    a = ap.parse_args()
    mx.set_cache_limit(int(1e9))
    random.seed(0)
    if a.attn == "auto":
        import attn_routing

        assert attn_routing.install(), "no attention table for this chip: run `python attn_routing.py tune` first"
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    out.update({"device": "m3pro", "node": "laptop", "chip": mx.device_info().get("device_name"), "attn": a.attn, "sink": SINK, "reps": REPS,
                "versions": {"mlx": mx.__version__, "mlx_lm": __import__("mlx_lm").__version__}})

    def save():
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)

    parts = a.parts.split(",")
    target = None
    if "verify" in parts and ("verify" not in out or a.rows):
        print("target", C.TARGET, flush=True)
        target, _ = C.load_model(C.TARGET)
        res = grid(target, [int(x) for x in a.ctx.split(",")], [int(x) for x in a.rows.split(",")] if a.rows else ROWS, plain=not a.rows)
        if a.rows:
            out["verify"] = sorted(out["verify"] + res, key=lambda r: (r["L"], r["r"]))
        else:
            out["plain"] = [r.pop("plain") for r in res if "plain" in r]
            out["verify"] = res
        save()
    if "drafter" in parts:
        out.setdefault("drafter", [])
        for name in a.drafters.split(","):
            model = C.load_model(name, 4)[0]
            for w in [int(x) for x in a.windows.split(",")]:
                if any(d["name"] == name and d["W"] == w for d in out["drafter"]):
                    continue
                print(f"drafter {name} W={w}", flush=True)
                res = grid(model, DRAFT_CTX, DRAFT_ROWS, sink=SINK, window=w)
                out["drafter"] += [{"name": name, "layers": len(model.layers), "W": w, **r} for r in res]
                save()
            del model
            mx.clear_cache()
    if "overhead" in parts and "overhead" not in out:
        target = target or C.load_model(C.TARGET)[0]
        out["overhead"] = overheads(target)
        save()
        for o in out["overhead"]:
            print(o["what"], o.get("r", ""), f"{o['ms']:.4f} ms", flush=True)


if __name__ == "__main__":
    main()
