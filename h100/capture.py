"""Trace capture (docs/FORMATS.md section 1): per problem, plain decoding to the end of the answer or --cap
tokens with each step's wall time and noisy-score margin, then every drafter's teacher-forced samples.

The drafter sample for position P+i comes from the drafter row at position P+i-1 given the true prefix
(prompt + tokens[:i]), with the decoder's window cache (prompt + last W tokens, selected exactly by position,
so the ring buffer's phase does not matter) and the same per-position noise as decoder.three. On the path that
survives verification a real run's drafter sees that same prefix, so its tokens equal these samples except
where bf16 rounds differently: the real decoder fills the drafter cache in passes of 1 to m+2 rows, here
every pass has --chunk rows, and a near-tie can flip. One <id>.npz + <id>.json per problem, skipped if present.
With --plain_from, a problem whose plain run exists there (decoder.py --runs: <id>.tokens.npy, <id>.json) reuses
its tokens and step times instead of decoding again; its margin is then NaN. With --runs_from, the drafter arrays are computed on the texts of
measured runs instead (one npz per arm and problem, for model/heldout.py --drafts). A finished trace that lacks a
requested drafter array gets only that array (the target is loaded only if some trace is missing);
`computed_on` in the .json says where each array was computed (laptop fp32 margins differ slightly from the
H100's bf16 ones).

  python capture.py --problems data/split_prompts.json --ids aime2025-0000,lcb-abc387_a --cap 32000 \
      --drafter base,L10 --windows 256,1024,4096 --engine graph --out runs/cap/traces
"""

import argparse
import json
import os
import time

import decoder as D
import engine
import numpy as np
import torch
import transformers
from transformers import AutoTokenizer


def teacher_forced(dst, prompt, tokens, chunk):
    """The drafter's sample at every position of `tokens` given the true prefix, and (dst made with gap=True)
    its noisy-score margin there (else None)."""
    dst.e.reset(len(prompt))
    dst.e.prefill(prompt[:-1])
    seq = list(prompt) + list(tokens)
    out, gaps = [], []
    for s in range(len(prompt) - 1, len(seq) - 1, chunk):
        rows = seq[s:min(s + chunk, len(seq) - 1)]
        out += dst(rows, s)
        if dst.gap is not None:
            gaps.append(dst.gap[:len(rows)].clone())
    marg = torch.cat(gaps).cpu().numpy().astype(np.float16) if gaps else None
    return np.asarray(out, dtype=np.int32), marg


def run_drafts(a, tok, dev):
    """For every run in a.runs_from (<arm>/<id>.tokens.npy and .json, plain_after skipped): <out>/<arm>/<id>.npz with
    tokens, draft_<name>_w<W> and dmargin_<name>_w<W> on that run's tokens, under the run's own seed. A run whose
    tokens equal an earlier run's of the same problem gets that run's arrays."""
    runs = sorted((arm, f[:-len(".json")]) for arm in os.listdir(a.runs_from) if arm != "plain_after"
                  for f in os.listdir(os.path.join(a.runs_from, arm))
                  if f.endswith(".json") and os.path.exists(os.path.join(a.runs_from, arm, f[:-5] + ".tokens.npy")))
    specs = [D.resolve_drafter(s) for s in a.drafter.split(",")]
    keys = [f"{k}_{n}_w{w}" for n, _ in specs for w in a.windows.split(",") for k in ("draft", "dmargin")]

    def done(arm, pid):
        f = os.path.join(a.out, arm, pid + ".npz")
        if not os.path.exists(f):
            return False
        with np.load(f) as z:
            return all(k in z.files for k in keys)

    todo = [r for r in runs if not done(*r)]
    print(f"{len(runs)} runs, {len(runs) - len(todo)} already done", flush=True)
    if not todo:
        return
    items = {p["id"]: (p, prompt) for p, prompt in D.load_items(tok, a.problems, sorted({pid for _, pid in runs}))}
    longest = max(len(np.load(os.path.join(a.runs_from, arm, pid + ".tokens.npy"), mmap_mode="r")) for arm, pid in todo)
    maxlen = engine.roundup(max(len(pr) for _, pr in items.values()) + longest + 16, a.bucket)
    sinkcap = D.sinkcap_of(list(items.values()))
    dsts = {}
    for name, path in specs:
        dhf = D.load_student(path, dev, engine.DTYPES[a.dtype])
        for w in (int(x) for x in a.windows.split(",")):
            st = D.WindowStepper(D.WindowQwen3(dhf, maxlen, sinkcap, w), 0, a.engine, a.bucket, max_rows=a.chunk, gap=True)
            if a.engine == "graph":
                st.capture_rows(range(1, a.chunk + 1))
            dsts[name, w] = st
    seen = {}  # (problem, seed, token bytes) -> arrays
    for arm, pid in todo:
        t0 = time.perf_counter()
        base = os.path.join(a.runs_from, arm, pid)
        gen = np.load(base + ".tokens.npy").astype(np.int32)
        seed = json.load(open(base + ".json"))["seed"]
        key = (pid, seed, gen.tobytes())
        f = os.path.join(a.out, arm, pid + ".npz")
        if key not in seen:
            prompt = items[pid][1]
            arrays = {"tokens": gen}
            if os.path.exists(f):  # keep the arrays an earlier pass computed on the same tokens
                with np.load(f) as z:
                    if np.array_equal(z["tokens"], gen):
                        arrays = dict(z)
            for (name, w), st in dsts.items():
                if f"dmargin_{name}_w{w}" in arrays:
                    continue
                st.seed.fill_(seed)
                arrays[f"draft_{name}_w{w}"], arrays[f"dmargin_{name}_w{w}"] = teacher_forced(st, prompt, gen.tolist(), a.chunk)
            seen[key] = arrays
        os.makedirs(os.path.join(a.out, arm), exist_ok=True)
        with open(f + ".tmp", "wb") as fh:
            np.savez(fh, **seen[key])
        os.replace(f + ".tmp", f)
        agree = {k[6:]: float((v == gen).mean()) for k, v in seen[key].items() if k.startswith("draft_")}
        print(f"{arm}/{pid}: {len(gen)} tok, seed {seed}, {time.perf_counter() - t0:.1f} s, "
              + ", ".join(f"{k} {v:.3f}" for k, v in agree.items()), flush=True)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen3-4B")
    ap.add_argument("--drafter", default="base,L10", help="comma-separated, as decoder.py --drafter")
    ap.add_argument("--windows", default="256,1024,4096")
    ap.add_argument("--dmargin", action="store_true",
                    help="also dmargin_<name>_w<W> (the drafter's noisy-score margin); existing arrays are never recomputed")
    ap.add_argument("--dtype", default="bf16", choices=list(engine.DTYPES))
    ap.add_argument("--device", default=None)
    ap.add_argument("--problems", default=os.path.join(D.HERE, "data", "split_prompts.json"))
    ap.add_argument("--ids", default="", help="comma-separated problem ids, in run order (required without --runs_from)")
    ap.add_argument("--runs_from", default="",
                    help="a decoder.py runs folder: teacher-forced drafter arrays on every run's own text -> <out>/<arm>/<id>.npz")
    ap.add_argument("--cap", type=int, default=32000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--engine", default="eager", choices=["eager", "graph"])
    ap.add_argument("--bucket", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=16, help="rows per teacher-forced drafter pass")
    ap.add_argument("--plain_from", default="", help="a decoder.py runs/plain folder whose runs are reused")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    engine.strict_fp32()
    dev = engine.pick_device(a.device)
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.repo)
    eos = engine.eos_ids(tok)
    if a.runs_from:
        return run_drafts(a, tok, dev)
    items = D.load_items(tok, a.problems, a.ids.split(","))
    specs = [D.resolve_drafter(s) for s in a.drafter.split(",")]
    kinds = ["draft", "dmargin"] if a.dmargin else ["draft"]
    keys = [f"{k}_{n}_w{w}" for n, _ in specs for w in a.windows.split(",") for k in kinds]

    def missing(pid):
        """Requested arrays a finished trace lacks; None if the trace does not exist."""
        base = os.path.join(a.out, pid)
        if not os.path.exists(base + ".json"):
            return None
        with np.load(base + ".npz") as z:
            return [k for k in keys if k not in z.files]

    todo = [it for it in items if missing(it[0]["id"]) != []]
    print(f"{len(items)} problems, {len(items) - len(todo)} already done", flush=True)
    if not todo:
        return
    maxlen = engine.roundup(max(len(it[1]) for it in items) + a.cap + 16, a.bucket)
    tst, cap_s = None, 0.0
    if any(missing(it[0]["id"]) is None for it in todo):
        tst = engine.Stepper(engine.Qwen3(engine.load_hf(a.repo, a.dtype, dev), maxlen), a.seed, a.engine, a.bucket,
                             max_rows=1, gap=True)
        cap_s = tst.capture_all([1], maxlen) if a.engine == "graph" else 0.0
    sinkcap = D.sinkcap_of(items)
    dsts, drafters = {}, {}
    for name, path in specs:
        dhf = D.load_student(path, dev, engine.DTYPES[a.dtype])
        drafters[name] = {"path": path, "layers": len(dhf.model.layers), "revision": getattr(dhf.config, "_commit_hash", None)}
        for w in (int(x) for x in a.windows.split(",")):
            st = D.WindowStepper(D.WindowQwen3(dhf, maxlen, sinkcap, w), a.seed, a.engine, a.bucket, max_rows=a.chunk,
                                 gap=a.dmargin)
            if a.engine == "graph":
                cap_s += st.capture_rows(range(1, a.chunk + 1))
            dsts[name, w] = st
    meta = {"repo": a.repo, "dtype": a.dtype, "device": str(dev), "node": os.uname().nodename,
            "gpu": torch.cuda.get_device_name() if dev.type == "cuda" else dev.type, "engine": a.engine,
            "bucket": a.bucket, "maxlen": maxlen, "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
            "drafters": drafters, "windows": sorted({w for _, w in dsts}),
            "drafter_slots": {f"{n}_w{w}": s.e.cap for (n, w), s in dsts.items()},
            "sinkcap": sinkcap, "chunk": a.chunk, "seed": a.seed, "cap": a.cap, "graph_capture_s": cap_s}
    print(json.dumps(meta), flush=True)
    for prob, prompt in todo:
        t0 = time.perf_counter()
        base = os.path.join(a.out, prob["id"])
        add = missing(prob["id"])
        if add:  # a finished trace: only the drafter arrays it lacks
            with np.load(base + ".npz") as z:
                arrays = dict(z)
            gen = arrays["tokens"].tolist()
            rec = json.load(open(base + ".json"))
            for k in ("drafters", "drafter_slots"):
                rec[k] = dict(rec[k], **meta[k])
            rec["windows"] = sorted(set(rec["windows"]) | set(meta["windows"]))
        else:
            old = os.path.join(a.plain_from, prob["id"])
            gaps = torch.full((a.cap,), float("nan"), device=dev)
            if a.plain_from and os.path.exists(old + ".json"):
                run = json.load(open(old + ".json"))
                assert run["cap"] == a.cap and run["seed"] == a.seed, (old, run["cap"], run["seed"])
                gen, cyc = np.load(old + ".tokens.npy").tolist(), run["cycles"]
                dt = len(gen) / run["tokens_per_s"]
            else:
                old = None
                D.plain(tst, prompt, 48, eos)  # warm-up
                gen, dt, cyc = D.plain(tst, prompt, a.cap, eos, gaps=gaps)
            arrays = {"prompt": np.asarray(prompt, dtype=np.int32), "tokens": np.asarray(gen, dtype=np.int32),
                      "t_plain": np.asarray(cyc["ms"], dtype=np.float32) / 1e3,
                      "margin": gaps[:len(gen)].cpu().numpy().astype(np.float16)}
            rec = dict(meta, id=prob["id"], kind=prob.get("kind"), split=prob.get("split"), prompt_len=len(prompt),
                       n_tokens=len(gen), finished="eos" if gen[-1] in eos else "cap", plain_tok_s=len(gen) / dt,
                       plain_from=old, agree={})
        for (name, w), st in dsts.items():
            new = [k for k in kinds if not add or f"{k}_{name}_w{w}" in add]
            if new:
                out = dict(zip(("draft", "dmargin"), teacher_forced(st, arrays["prompt"].tolist(), gen, a.chunk)))
                for k in new:
                    arrays[f"{k}_{name}_w{w}"] = out[k]
                    rec.setdefault("computed_on", {})[f"{k}_{name}_w{w}"] = f"{meta['node']} {meta['gpu']} {a.dtype} chunk {a.chunk}"
        with open(base + ".npz.tmp", "wb") as f:
            np.savez(f, **arrays)
        os.replace(base + ".npz.tmp", base + ".npz")
        rec["agree"] = {k: float((v == arrays["tokens"]).mean()) for k, v in arrays.items() if k.startswith("draft_")}
        D.save(dict(rec, wall_s=rec.get("wall_s", 0) + time.perf_counter() - t0), base + ".json")
        print(f"{prob['id']}: {len(gen)} tok, " + ", ".join(f"{k[6:]} {v:.3f}" for k, v in rec["agree"].items()), flush=True)

if __name__ == "__main__":
    main()
