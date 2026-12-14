"""Replay traces on the laptop (docs/FORMATS.md section 1): plain decoding of the 4-bit 4B with the shared
per-position noise, then every drafter teacher-forced over it.

  uv run --python 3.11 --with mlx==0.32.5 --with mlx-lm --with numpy python capture.py --ids tuning --cap 8000

Writes <out>/<id>.npz and <id>.json per problem. A problem already captured at this cap (or finished before it)
is skipped, so the command resumes; one captured at a lower cap is continued from its last token (the
continuation's first pass is a multi-row prefill, so it may round differently from an uninterrupted run), and
missing drafter columns are filled in. draft_<name>_w<W>[i] is the drafter's sample for position P + i given the
true prefix, and dmargin_<name>_w<W>[i] its best minus second-best noisy score, with decoder.three's window
cache (sink = the prompt, then W to W + 1,024 recent tokens).
"""

import argparse
import json
import os
import platform
import time

import mlx.core as mx
import numpy as np

import decoder as D
import models as C
from prompts import problems

SPLIT = os.path.join(os.path.dirname(C.HERE), "shared", "split.json")


def split_ids(spec):
    sp = json.load(open(SPLIT))
    if spec in ("tuning", "heldout"):
        return sp[spec]["math"] + sp[spec]["code"], spec
    ids = spec.split(",")
    of = {i: s for s in ("tuning", "heldout") for k in ("math", "code") for i in sp[s][k]}
    return ids, of


def drafts(model, prompt, gen, window, seed):
    """The drafter's samples over the trace and their margins (best minus second-best noisy score)."""
    toks, margins = [], []
    for first, lg in C.teacher_forced(model, prompt, gen, window):
        t, m = C.sample_margin(lg, list(range(first, first + lg.shape[0])), seed)
        toks.append(np.array(t))
        margins.append(np.array(m))
    return np.concatenate(toks).astype(np.int32), np.minimum(np.concatenate(margins), 6e4).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="tuning", help="tuning, heldout, or comma-separated ids")
    ap.add_argument("--cap", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drafters", default="base,L10")
    ap.add_argument("--windows", default="256,1024,4096")
    ap.add_argument("--shared", action="store_true", help="the machine was not quiet: t_plain is marked untimed")
    ap.add_argument("--from_runs", default="", help="take the plain trajectory from decoder.py --runs output when it exists")
    ap.add_argument("--arms", default="", help="with --from_runs: teacher-force the drafters on these arms' own tokens instead")
    ap.add_argument("--out", default=os.path.join(C.HERE, "out", "superrun", "traces"))
    a = ap.parse_args()
    mx.set_cache_limit(int(1e9))
    ids, split = split_ids(a.ids)
    target, tok = C.load_model(C.TARGET)
    drafters = {n: C.load_model(n, 4)[0] for n in a.drafters.split(",")}
    eos = {int(x) for x in getattr(tok, "eos_token_ids", [tok.eos_token_id])}
    eos.add(tok.convert_tokens_to_ids("<|im_end|>"))
    probs = problems(tok)
    os.makedirs(a.out, exist_ok=True)
    windows = [int(x) for x in a.windows.split(",")]
    if a.arms:  # drafter arrays on measured runs' own texts: <out>/<arm>/<id>.npz
        for arm in a.arms.split(","):
            os.makedirs(os.path.join(a.out, arm), exist_ok=True)
            for pid in ids:
                src, dst = os.path.join(a.from_runs, arm, f"{pid}.tokens.npy"), os.path.join(a.out, arm, f"{pid}.npz")
                if not os.path.exists(src) or os.path.exists(dst):
                    continue
                gen = np.load(src)
                arr = {"tokens": gen}
                for n in drafters:
                    for w in windows:
                        arr[f"draft_{n}_w{w}"], arr[f"dmargin_{n}_w{w}"] = drafts(drafters[n], probs[pid][1], gen.tolist(), w, a.seed)
                np.savez_compressed(dst, **arr)
                print(f"{arm}/{pid}: {len(gen)} tokens, {n} W={w} agrees with the run's own text at {(arr[f'draft_{n}_w{w}'] == gen).mean():.3f}", flush=True)
        return
    for pid in ids:
        meta_f = os.path.join(a.out, f"{pid}.json")
        npz_f = os.path.join(a.out, f"{pid}.npz")
        kind, prompt = probs[pid]
        t0 = time.time()
        meta = json.load(open(meta_f)) if os.path.exists(meta_f) else {}
        arr = dict(np.load(npz_f)) if meta.get("complete") else {}
        run_f = os.path.join(a.from_runs, "plain", f"{pid}.json") if a.from_runs else ""
        if not arr and run_f and os.path.exists(run_f):  # a timed plain run (decoder.py --runs) is the trace; no margins
            run = json.load(open(run_f))
            gen = np.load(run_f[:-5] + ".tokens.npy").tolist()
            arr = {"prompt": np.array(prompt, np.int32), "tokens": np.array(gen, np.int32),
                   "t_plain": np.array(run["cycles"]["ms"], np.float32) / 1e3, "margin": np.full(len(gen), np.nan, np.float16)}
            meta = {"id": pid, "kind": kind, "split": split if isinstance(split, str) else split.get(pid, "other"), "seed": a.seed,
                    "cap": a.cap, "finished": "eos" if gen[-1] in eos else "cap", "n_tokens": len(gen), "prompt_len": len(prompt),
                    "device": "m3pro", "node": platform.node(), "chip": mx.device_info().get("device_name"),
                    "versions": {"mlx": mx.__version__, "mlx_lm": __import__("mlx_lm").__version__}, "target": C.TARGET,
                    "plain_tok_s": run["tokens_per_s"], "t_plain_timed": True, "attn": "auto", "from_run": run_f,
                    "drafters": {n: C.DRAFTERS.get(n, n) for n in drafters}, "drafter_bits": 4,
                    "window_note": "drafter cache = prompt + W to W+1024 most recent tokens (models.WindowCache, slack 1024)", "complete": False}
        elif not arr or (meta["finished"] == "cap" and meta["cap"] < a.cap):
            prefix = arr.get("tokens", np.zeros(0, np.int32)).tolist()  # an earlier capture at a lower cap is continued
            gen, dt, st = D.plain(target, prompt, a.cap - len(prefix), a.seed, eos, margin=True, prefix=prefix)
            new = {"tokens": np.array(gen, np.int32), "t_plain": np.array(st["cycle_log"]["ms"], np.float32) / 1e3,
                   "margin": np.minimum(st["cycle_log"]["margin"], 6e4).astype(np.float16)}
            arr = {"prompt": np.array(prompt, np.int32), **{k: np.concatenate([arr[k], v]) if prefix else v for k, v in new.items()}}
            gen = arr["tokens"].tolist()
            meta = {"id": pid, "kind": kind, "split": split if isinstance(split, str) else split.get(pid, "other"), "seed": a.seed,
                    "cap": a.cap, "finished": "eos" if gen[-1] in eos else "cap", "n_tokens": len(gen), "prompt_len": len(prompt),
                    "device": "m3pro", "node": platform.node(), "chip": mx.device_info().get("device_name"),
                    "versions": {"mlx": mx.__version__, "mlx_lm": __import__("mlx_lm").__version__}, "target": C.TARGET,
                    "plain_tok_s": len(gen) / (float(arr["t_plain"].sum())), "t_plain_timed": not a.shared and not prefix, "attn": "stock",
                    "resumed_at": len(prefix) or None, "drafters": {n: C.DRAFTERS.get(n, n) for n in drafters}, "drafter_bits": 4,
                    "window_note": "drafter cache = prompt + W to W+1024 most recent tokens (models.WindowCache, slack 1024)", "complete": False}
            np.savez_compressed(npz_f, **arr)
            json.dump(meta, open(meta_f, "w"), indent=1)
            print(f"{pid}: {len(gen)} tokens ({meta['finished']}), plain {meta['plain_tok_s']:.1f} tok/s", flush=True)
            for k in [k for k in arr if k.startswith(("draft_", "dmargin_"))]:
                del arr[k]
        todo = [(n, w) for n in drafters for w in windows if f"dmargin_{n}_w{w}" not in arr]
        if not todo:
            continue
        for n, w in todo:
            arr[f"draft_{n}_w{w}"], arr[f"dmargin_{n}_w{w}"] = d, _ = drafts(drafters[n], prompt, arr["tokens"].tolist(), w, a.seed)
            print(f"   {pid} {n} W={w}: agrees with plain at {(d == arr['tokens']).mean():.3f} of positions", flush=True)
        meta.update({"complete": True, "wall_s": meta.get("wall_s", 0) + time.time() - t0})
        np.savez_compressed(npz_f, **arr)
        json.dump(meta, open(meta_f, "w"), indent=1)

if __name__ == "__main__":
    main()
