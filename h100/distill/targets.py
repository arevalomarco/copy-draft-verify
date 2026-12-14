"""Soft targets for job dist: one Qwen3-4B prefill (bf16, h100/engine.py) over every trace.

For generated token i (absolute position P + i) the 4B's logits on the prefix give
  idx, p  (N, 20)  the distribution its sampler draws from: top-20, temperature 0.6, top-p 0.95, renormalized
                   (dropped tokens have p = 0), int32 / float16;
  samp    (N,)     the token the 4B samples there with the shared per-position noise (seed 0): the token the
                   decoder would commit, used as the reference for acceptance.
One <tgt-dir>/<id>.npz per trace, skipped if present.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from common import engine, read_jsonl, save_npz

CHUNK = 1024


@torch.no_grad()
def targets(te, prompt, tokens, seed=0):
    seq = torch.tensor(np.concatenate([prompt, tokens]).astype(np.int64), device=te.dev)
    P, N = len(prompt), len(tokens)
    idx = np.zeros((N, engine.TOPK), np.int32)
    prob = np.zeros((N, engine.TOPK), np.float16)
    samp = np.zeros(N, np.int32)
    for a in range(0, P + N - 1, CHUNK):
        b = min(a + CHUNK, P + N - 1)
        pos = te.ar[a:b]
        lg = te.forward(seq[a:b], pos, kv_len=min(te.maxlen, engine.roundup(b, 16)), logits=b > P - 1)
        if b <= P - 1:
            continue
        lo = max(a, P - 1)
        lg = lg[lo - a:]
        v, ix = torch.topk(lg.float(), engine.TOPK, dim=-1)
        v = v / engine.TEMP
        p = torch.softmax(v, dim=-1)
        keep = (torch.cumsum(p, dim=-1) - p) < engine.TOPP
        q = torch.softmax(torch.where(keep, v, torch.full_like(v, float("-inf"))), dim=-1)
        sl = slice(lo - P + 1, b - P + 1)
        idx[sl] = ix.cpu().numpy()
        prob[sl] = q.cpu().numpy()
        samp[sl] = engine.sample(lg, pos[lo - a:] + 1, seed).cpu().numpy()
    return idx, prob, samp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tgt-dir", required=True)
    ap.add_argument("--teacher", default="Qwen/Qwen3-4B")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    os.makedirs(a.tgt_dir, exist_ok=True)
    dev = engine.pick_device(a.device)
    tdir = os.path.join(a.run_dir, "traces")
    order = [p["id"] for p in read_jsonl(os.path.join(a.run_dir, "problems.jsonl"))]
    todo = [i for i in order if os.path.exists(os.path.join(tdir, i + ".npz"))
            and not os.path.exists(os.path.join(a.tgt_dir, i + ".npz"))]
    print(f"targets: {len(todo)} traces to do", flush=True)
    if not todo:
        return
    metas = [json.load(open(os.path.join(tdir, i + ".json"))) for i in todo]
    maxlen = engine.roundup(max(m["prompt_len"] + m["n"] for m in metas) + 16, 1024)
    te = engine.Qwen3(engine.load_hf(a.teacher, "bf16", dev), maxlen)
    t0, n = time.time(), 0
    for k, i in enumerate(todo):
        with np.load(os.path.join(tdir, i + ".npz")) as f:
            tr = {key: f[key] for key in f.files}
        if len(tr["tokens"]) < 2:
            continue
        idx, prob, samp = targets(te, tr["prompt"], tr["tokens"])
        save_npz(os.path.join(a.tgt_dir, i + ".npz"), idx=idx, p=prob, samp=samp)
        n += len(tr["tokens"])
        if k % 20 == 0 or k == len(todo) - 1:
            print(f"targets: {k + 1}/{len(todo)}, {n / 1e6:.2f}M tokens, {n / (time.time() - t0):.0f} tok/s", flush=True)


if __name__ == "__main__":
    main()
