"""Shared pieces of job dist: trace and target I/O, the batched training forward, and acceptance measured with
the decoder's own sliding-window drafter (h100/decoder.py:WindowQwen3) and sampler (h100/engine.py:sample)."""

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
H100 = os.path.dirname(HERE)
sys.path[:0] = [H100, os.path.join(os.path.dirname(H100), "shared")]
import decoder
import engine

WINDOW = 1024
BINS = [(0, 4096, "0-4K"), (4096, 8192, "4-8K"), (8192, 16384, "8-16K"), (16384, 1 << 30, "16-32K")]


def read_jsonl(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def save_npz(path, **arrays):
    with open(path + ".tmp", "wb") as f:
        np.savez(f, **arrays)
    os.replace(path + ".tmp", path)


def load_traces(run_dir, tgt_dir, splits):
    """Traces of the given splits that have targets: dicts with meta, prompt, tokens and the target arrays."""
    out = []
    tdir = os.path.join(run_dir, "traces")
    for fn in sorted(os.listdir(tdir)):
        if not fn.endswith(".json"):
            continue
        meta = json.load(open(os.path.join(tdir, fn)))
        tp = os.path.join(tgt_dir, meta["id"] + ".npz")
        if meta["split"] not in splits or not os.path.exists(tp) or meta["n"] < 2:
            continue
        tr = np.load(os.path.join(tdir, meta["id"] + ".npz"))
        tg = np.load(tp)
        out.append({**meta, "prompt": tr["prompt"], "tokens": tr["tokens"], **{k: tg[k] for k in tg.files}})
    return out


def rope(hf, pos, dtype):
    rot = hf.model.rotary_emb
    fr = pos.float()[..., None] * rot.inv_freq.to(pos.device).float()
    emb = torch.cat([fr, fr], dim=-1)
    sc = float(getattr(rot, "attention_scaling", 1.0))
    return (emb.cos() * sc).to(dtype)[:, None], (emb.sin() * sc).to(dtype)[:, None]


def _rot(x, cos, sin):
    h = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., h:], x[..., :h]), dim=-1) * sin


def hidden(hf, ids, pos, mask):
    """Final hidden states of an HF Qwen3 for a batch: ids, pos (B, S) int64, mask (B, 1, S, S) bool
    (True = key visible). The same math as engine.Qwen3.forward, batched and differentiable."""
    m, cfg = hf.model, hf.config
    B, S = ids.shape
    H, KV = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    x = m.embed_tokens(ids)
    cos, sin = rope(hf, pos, x.dtype)
    for layer in m.layers:
        a = layer.self_attn
        h = layer.input_layernorm(x)
        q = a.q_norm(a.q_proj(h).view(B, S, H, hd)).transpose(1, 2)
        k = a.k_norm(a.k_proj(h).view(B, S, KV, hd)).transpose(1, 2)
        v = a.v_proj(h).view(B, S, KV, hd).transpose(1, 2)
        q, k = _rot(q, cos, sin), _rot(k, cos, sin)
        dt = v.dtype
        o = F.scaled_dot_product_attention(q.to(dt), k.to(dt), v, attn_mask=mask, scale=hd ** -0.5, enable_gqa=True)
        x = x + a.o_proj(o.transpose(1, 2).reshape(B, S, H * hd))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return m.norm(x)


def batch_mask(valid):
    """(B, 1, S, S) causal mask over the valid (non-pad) keys; a pad query sees itself so no row is empty."""
    S = valid.shape[1]
    ar = torch.arange(S, device=valid.device)
    causal = ar[None, :] <= ar[:, None]
    return ((causal[None] & valid[:, None, :]) | torch.eye(S, dtype=torch.bool, device=valid.device)[None])[:, None]


@torch.no_grad()
def acceptance(hf, items, chunk=512, seed=0):
    """Per item, a bool array over generated positions: the drafter's sample, given the recorded prefix, its
    window (the prompt plus the last WINDOW tokens, as the decoder runs it) and the shared per-position noise,
    equals the 4B's sample `samp` there. Positions are fed in order, `chunk` rows per pass, like a prefill."""
    if not items:
        return []
    dev = next(hf.parameters()).device
    sinkcap = engine.roundup(max(len(it["prompt"]) for it in items) + 1, 64)
    maxpos = engine.roundup(max(len(it["prompt"]) + len(it["tokens"]) for it in items) + 16, 256)
    # slack >= chunk: a pass's own writes into the ring must not evict keys its first rows still read.
    de = decoder.WindowQwen3(hf, maxpos, sinkcap, WINDOW, slack=chunk)
    out = []
    for it in items:
        P, N = len(it["prompt"]), len(it["tokens"])
        seq = torch.tensor(np.concatenate([it["prompt"], it["tokens"]]).astype(np.int64), device=dev)
        samp = it["samp"]
        de.reset(P)
        hits = np.zeros(N, dtype=bool)
        for a in range(0, P + N - 1, chunk):
            b = min(a + chunk, P + N - 1)
            pos = de.ar[a:b]
            lg = de.forward(seq[a:b], pos, logits=b > P - 1)
            if b > P - 1:
                lo = max(a, P - 1)
                s = engine.sample(lg[lo - a:], pos[lo - a:] + 1, seed).cpu().numpy()
                hits[lo - P + 1:b - P + 1] = s == samp[lo - P + 1:b - P + 1]
        out.append(hits)
    return out


def summarize(items, hits):
    """Acceptance by task and position bin (absolute position in the context), pooled over positions."""
    rows = {}
    for it, h in zip(items, hits):
        pos = len(it["prompt"]) + np.arange(len(h))
        for task in (it["kind"], "all"):
            for lo, hi, name in BINS + [(0, 1 << 30, "all")]:
                sel = (pos >= lo) & (pos < hi)
                r = rows.setdefault((task, name), [0, 0, set()])
                r[0] += int(h[sel].sum())
                r[1] += int(sel.sum())
                if sel.any():
                    r[2].add(it["id"])
    return {f"{t}|{b}": {"accept": round(k / n, 4) if n else None, "positions": n, "problems": len(p)}
            for (t, b), (k, n, p) in sorted(rows.items())}


def score(summary):
    """Model selection: mean over math and code of the pooled acceptance."""
    vals = [summary[f"{t}|all"]["accept"] for t in ("math", "code") if f"{t}|all" in summary]
    return float(np.mean(vals)) if vals else 0.0
