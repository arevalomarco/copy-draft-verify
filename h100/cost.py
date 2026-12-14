"""Pass and overhead costs on one node (docs/FORMATS.md section 2): the target's pass by rows r and context
L, every drafter's pass by window W and rows r, plain steps by context, and a cycle's host overheads.

A timing is one Stepper call as the decoder makes it (ids to the device, the pass, tokens back to the host):
warm, `--reps` calls per setting taken in rounds over all settings in shuffled order, in one process. Verify
and drafter rows start at position L - 1, as in a cycle at context length L; `kv` is the number of keys the
pass reads (the target reads a whole --bucket, a drafter its whole window cache, whatever L is). Writes
cost_h100_<node>.json in --out.

  python cost.py --drafter base,L10 --problems data/split_prompts.json --ids aime2025-0000,... --engine graph --out runs/cap
"""

import argparse
import os
import random
import statistics
import time

import decoder as D
import engine
import torch
import transformers
from lookup import Lookup
from transformers import AutoTokenizer

R = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
L = [512, 1024, 2048, 4096, 8192, 16384, 24576, 32768]
DR = [1, 2, 3, 4, 6, 8, 12, 16, 18]  # drafter rows: head (1 or 2) + up to 16 copies


def summary(ms):
    q = statistics.quantiles(ms, n=10)
    return {"ms": statistics.median(ms), "p10": q[0], "p90": q[-1], "n": len(ms)}


def timed(calls, reps, seed=0):
    """{key: fn} -> {key: summary}: 3 warm-up calls each, then `reps` rounds calling every fn once, shuffled."""
    keys = list(calls)
    for k in keys:
        for _ in range(3):
            calls[k]()
    rng, ms = random.Random(seed), {k: [] for k in keys}
    for _ in range(reps):
        rng.shuffle(keys)
        for k in keys:
            t = time.perf_counter()
            calls[k]()
            ms[k].append(1e3 * (time.perf_counter() - t))
    return {k: summary(v) for k, v in ms.items()}


def host_ms(cyc, parts):
    """Median per-cycle wall time not spent in the timed parts (the decoder's own bookkeeping)."""
    return statistics.median(c - sum(cyc[p][i] for p in parts) for i, c in enumerate(cyc["ms"]))


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen3-4B")
    ap.add_argument("--drafter", default="base,L10", help="comma-separated, as decoder.py --drafter")
    ap.add_argument("--windows", default="256,1024,4096")
    ap.add_argument("--dtype", default="bf16", choices=list(engine.DTYPES))
    ap.add_argument("--device", default=None)
    ap.add_argument("--problems", default=os.path.join(D.HERE, "data", "split_prompts.json"))
    ap.add_argument("--ids", required=True, help="the problems the measured runs use: they set the drafter's prompt slots")
    ap.add_argument("--L", default=",".join(map(str, L)), help="target contexts")
    ap.add_argument("--R", default=",".join(map(str, R)), help="target rows")
    ap.add_argument("--DR", default=",".join(map(str, DR)), help="drafter rows")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--host_tokens", type=int, default=512, help="tokens per run behind the host-overhead estimate")
    ap.add_argument("--host_drafter", default="L10", help="the drafter of the three-level host-overhead run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--engine", default="eager", choices=["eager", "graph"])
    ap.add_argument("--bucket", type=int, default=1024)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    engine.strict_fp32()
    dev = engine.pick_device(a.device)
    tok = AutoTokenizer.from_pretrained(a.repo)
    eos = engine.eos_ids(tok)
    items = D.load_items(tok, a.problems, a.ids.split(","))
    ls, rs, drs = ([int(x) for x in v.split(",")] for v in (a.L, a.R, a.DR))
    maxlen = engine.roundup(max(ls + [len(items[0][1]) + a.host_tokens]) + max(rs) + 16, a.bucket)
    graph = a.engine == "graph"
    tst = engine.Stepper(engine.Qwen3(engine.load_hf(a.repo, a.dtype, dev), maxlen), a.seed, a.engine, a.bucket, max_rows=max(rs))
    if graph:
        tst.capture_all([1], maxlen)
        for r in rs:
            for n in ls:
                tst.capture(r, tst.kv_len(n - 1, r))
        tst.capture_all(range(1, 17), len(items[0][1]) + a.host_tokens + 16)  # rows of the host-overhead runs
    ids = [1000 + i for i in range(max(rs) + max(drs))]
    res = {"device": "h100" if dev.type == "cuda" else dev.type, "node": os.uname().nodename,
           "gpu": torch.cuda.get_device_name() if dev.type == "cuda" else dev.type, "engine": a.engine,
           "bucket": a.bucket, "dtype": a.dtype, "reps": a.reps,
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
    calls = {(r, n): (lambda r=r, n=n: tst(ids[:r], n - 1)) for r in rs for n in ls}
    res["verify"] = [dict(r=r, L=n, kv=tst.kv_len(n - 1, r), **s) for (r, n), s in timed(calls, a.reps, a.seed).items()]
    print("verify done", flush=True)

    sinkcap = D.sinkcap_of(items)
    sink = max(len(it[1]) for it in items)
    dsts = {}
    for name, path in (D.resolve_drafter(s) for s in a.drafter.split(",")):
        dhf = D.load_student(path, dev, engine.DTYPES[a.dtype])
        for w in (int(x) for x in a.windows.split(",")):
            st = D.WindowStepper(D.WindowQwen3(dhf, maxlen, sinkcap, w), a.seed, a.engine, a.bucket, max_rows=max(drs))
            if graph:
                st.capture_rows(drs if w != 1024 else range(1, max(drs) + 1))
            st.e.reset(sink)
            dsts[name, w] = st
    calls = {(name, w, r, n): (lambda st=st, r=r, n=n: st(ids[:r], n - 1)) for (name, w), st in dsts.items() for r in drs for n in (ls[len(ls) // 2], ls[-1])}
    res["sinkcap"], res["prompt_len_max"] = sinkcap, sink
    res["drafter"] = [dict(name=name, layers=len(dsts[name, w].e.layers), W=w, r=r, L=n, kv=dsts[name, w].e.cap, **s)
                      for (name, w, r, n), s in timed(calls, a.reps, a.seed).items()]
    print("drafter done", flush=True)

    rng = random.Random(a.seed)
    res["plain"] = []
    for n in ls:
        prompt = [rng.randrange(1000, 100000) for _ in range(n)]
        _, _, cyc = D.plain(tst, prompt, a.reps + 8, set())
        res["plain"].append(dict(L=n, **summary(cyc["ms"][8:])))
    print("plain done", flush=True)

    ov = res["overhead"] = []
    for n in ls:  # host-side copy index on Zipf-like synthetic text: lookup at context n, and one token's update
        ctx = rng.choices(range(5000), weights=[1 / (k + 1) for k in range(5000)], k=n + 200)
        lk = Lookup(ctx, n)
        up, look = [], []
        for i in range(n, n + 200):
            t = time.perf_counter()
            lk.advance(i + 1)
            up.append(1e3 * (time.perf_counter() - t))
            t = time.perf_counter()
            lk.match(i + 1, 1)
            look.append(1e3 * (time.perf_counter() - t))
        ov += [dict(what="lookup", L=n, **summary(look)), dict(what="index_update_per_token", L=n, **summary(up))]
    ov += [dict(what="rollback", r=r, ms=0.0, note="none: rejected rows stay in the cache, masked, until overwritten") for r in rs]
    prob, prompt = items[0]
    hd = D.resolve_drafter(a.host_drafter)[0]
    _, _, _, cyc = D.drafted(tst, prompt, a.host_tokens, eos, 8, timers=True)
    ov.append(dict(what="host_per_cycle", arm="copy:m8", id=prob["id"], ms=host_ms(cyc, ["ms_lookup", "ms_verify"]), n=len(cyc["ms"])))
    _, _, _, cyc = D.three(tst, dsts[hd, 1024], prompt, a.host_tokens, eos, 8, 2, 15, timers=True)
    ov.append(dict(what="host_per_cycle", arm=f"three:{hd}:8:2:15", id=prob["id"],
                   ms=host_ms(cyc, ["ms_lookup", "ms_draft", "ms_verify"]), n=len(cyc["ms"])))
    path = os.path.join(a.out, f"cost_h100_{res['node']}.json" if dev.type == "cuda" else f"cost_{dev.type}.json")
    os.makedirs(a.out, exist_ok=True)
    D.save(res, path)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
