"""Fine-tune the 10-layer drafter (h100/drafters/L10) on long and code traces, and measure acceptance.

  python train.py train --run-dir R --tgt-dir T --ckpt-dir C   # resumes from C/last.pt
  python train.py eval  --run-dir R --tgt-dir T --ckpt-dir C   # L10 vs the best checkpoint, tuning + held-out

Each training sequence is a trace's prompt plus a window of up to 1,024 generated tokens with their true
position ids (the attention the drafter runs with); the loss is cross-entropy against the 4B's sampling
distribution (top-20, T 0.6, top-p 0.95) at every window position. Windows: half from all traces (start
uniform over the trace), a quarter from code traces, a quarter starting at generated token 8,192 or later.
Every --eval-every steps: acceptance on the tuning split's traces; the best step (mean of math and code
acceptance) is saved to C/best as a float16 HF folder. Held-out traces are read only by `eval`.
"""

import argparse
import copy
import json
import math
import os
import random
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F
from common import H100, acceptance, batch_mask, engine, hidden, load_traces, score, summarize, write_json
from transformers import AutoModelForCausalLM

L10 = os.path.join(H100, "drafters", "L10")
LONG = 8192


class Windows:
    def __init__(self, traces, W, rng):
        self.t, self.W, self.rng = traces, W, rng
        n = np.array([len(t["tokens"]) for t in traces], float)
        code = np.array([t["kind"] == "code" for t in traces])
        self.pools = [("all", n / n.sum())]
        if code.any():
            self.pools.append(("code", n * code / (n * code).sum()))
        long = np.maximum(n - LONG, 0)
        if long.sum():
            self.pools.append(("long", long / long.sum()))
        self.mix = {"all": 0.5, "code": 0.25, "long": 0.25}

    def sample(self):
        r, acc = self.rng.random(), 0.0
        names = [p[0] for p in self.pools]
        total = sum(self.mix[k] for k in names)
        for name, w in self.pools:
            acc += self.mix[name] / total
            if r <= acc:
                break
        i = int(np.searchsorted(np.cumsum(w), self.rng.random() * w.sum()))
        i = min(i, len(self.t) - 1)
        N = len(self.t[i]["tokens"])
        lo = min(LONG, max(N - self.W, 0)) if name == "long" else 0
        s = self.rng.randint(lo, max(N - self.W, lo))
        return i, s

    def batch(self, B, dev):
        """ids, pos, valid (B, S); target rows (R,) as (b, r); target idx, p (R, 20)."""
        seqs = []
        for _ in range(B):
            i, s = self.sample()
            t = self.t[i]
            P, N = len(t["prompt"]), len(t["tokens"])
            e = min(s + self.W, N)
            ids = np.concatenate([t["prompt"], t["tokens"][s:e]])
            pos = np.concatenate([np.arange(P), P + np.arange(s, e)])
            # Row of generated token j predicts token j + 1; the last prompt row predicts token 0.
            rows = np.arange(P, P + e - s - (1 if e == N else 0))
            tgt = np.arange(s + 1, s + 1 + len(rows))
            if s == 0:
                rows, tgt = np.concatenate([[P - 1], rows]), np.concatenate([[0], tgt])
            seqs.append((ids, pos, rows, t["idx"][tgt], t["p"][tgt]))
        S = max(len(x[0]) for x in seqs)
        ids = np.zeros((B, S), np.int64)
        pos = np.zeros((B, S), np.int64)
        valid = np.zeros((B, S), bool)
        bi, ri, ti, tp = [], [], [], []
        for b, (x, p, rows, ix, pr) in enumerate(seqs):
            ids[b, :len(x)], pos[b, :len(x)], valid[b, :len(x)] = x, p, True
            bi.append(np.full(len(rows), b))
            ri.append(rows)
            ti.append(ix)
            tp.append(pr)
        T = lambda a, dt=None: torch.from_numpy(np.concatenate(a) if isinstance(a, list) else a).to(dev)
        return (T(ids), T(pos), T(valid), T(bi), T(ri), T(ti).long(), T(tp).float())


def loss_fn(hf, batch):
    ids, pos, valid, bi, ri, ti, tp = batch
    h = hidden(hf, ids, pos, batch_mask(valid))[bi, ri]
    lq = torch.log_softmax(F.linear(h, hf.lm_head.weight).float() / engine.TEMP, dim=-1)
    return -(tp * lq.gather(1, ti)).sum(-1).mean()


def evaluate(hf, items, dtype):
    ev = copy.deepcopy(hf).to(dtype).eval()
    hits = acceptance(ev, items)
    del ev
    s = summarize(items, hits)
    return s, score(s), [{"id": it["id"], "kind": it["kind"], "n": len(h), "accept": float(h.mean())}
                         for it, h in zip(items, hits)]


def save_hf(hf, out):
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    copy.deepcopy(hf).to(torch.float16).save_pretrained(tmp)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)


def train(a, dev):
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    tr = load_traces(a.run_dir, a.tgt_dir, {"train"})
    val = load_traces(a.run_dir, a.tgt_dir, {"tuning"})
    assert tr and val, (len(tr), len(val))
    ntok = sum(len(t["tokens"]) for t in tr)
    info = {"train_traces": len(tr), "train_tokens": ntok,
            "train_by_kind": {k: sum(len(t["tokens"]) for t in tr if t["kind"] == k) for k in ("math", "code")},
            "train_long_tokens": sum(max(len(t["tokens"]) - LONG, 0) for t in tr),
            "val_traces": len(val), "val_tokens": sum(len(t["tokens"]) for t in val)}
    print(json.dumps(info), flush=True)
    win = Windows(tr, a.window, rng)
    hf = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.float32).to(dev)
    hf.train()
    opt = torch.optim.AdamW(hf.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    os.makedirs(a.ckpt_dir, exist_ok=True)
    last = os.path.join(a.ckpt_dir, "last.pt")
    log_path = os.path.join(a.run_dir, "distill_log.json")
    st = {"step": 0, "total": None, "best": -1.0, "best_step": None, "evals": [], "elapsed": 0.0}
    if os.path.exists(last):
        ck = torch.load(last, map_location=dev, weights_only=False)
        hf.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        st = ck["state"]
        rng.setstate(ck["rng"])
        print(f"resumed at step {st['step']}", flush=True)
    vdt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    amp = torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")

    def do_eval():
        hf.eval()
        t0 = time.time()
        s, sc, per = evaluate(hf, val, vdt)
        hf.train()
        rec = {"step": st["step"], "val_score": round(sc, 4), "val": s, "per_problem": per,
               "eval_s": round(time.time() - t0, 1)}
        st["evals"].append(rec)
        print(f"eval step {st['step']}: score {sc:.4f} math {s.get('math|all', {}).get('accept')} "
              f"code {s.get('code|all', {}).get('accept')} ({rec['eval_s']} s)", flush=True)
        if sc > st["best"]:
            st["best"], st["best_step"] = sc, st["step"]
            save_hf(hf, os.path.join(a.ckpt_dir, "best"))
            write_json(os.path.join(a.ckpt_dir, "best.json"), rec)
        torch.save({"model": hf.state_dict(), "opt": opt.state_dict(), "state": st, "rng": rng.getstate()},
                   last + ".tmp")
        os.replace(last + ".tmp", last)
        write_json(log_path, {"args": vars(a), "data": info, **{k: st[k] for k in ("best", "best_step", "total")},
                              "evals": st["evals"]})

    if st["step"] == 0 and not st["evals"]:
        do_eval()  # step 0 is L10 itself
    t_seg, losses = time.time(), []
    while st["total"] is None or st["step"] < st["total"]:
        if st["total"] is None and st["step"] == a.calib_steps:  # fix the schedule from measured step time
            per = (st["elapsed"] + time.time() - t_seg) / max(st["step"], 1)
            st["total"] = int(min(a.max_steps, max(a.calib_steps + 1, a.minutes * 60 / (per * (1 + a.eval_frac)))))
            print(f"schedule: {per:.2f} s/step -> {st['total']} steps", flush=True)
        total = st["total"] or a.max_steps
        lr = a.lr * min(1.0, (st["step"] + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, st["step"] / total))))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            with amp:
                loss = loss_fn(hf, win.batch(a.batch, dev)) / a.accum
            loss.backward()
            losses.append(loss.item() * a.accum)
        torch.nn.utils.clip_grad_norm_(hf.parameters(), 1.0)
        opt.step()
        st["step"] += 1
        if st["step"] % 50 == 0:
            print(f"step {st['step']}/{st['total']} loss {np.mean(losses[-50 * a.accum:]):.4f} lr {lr:.2e}", flush=True)
        if st["step"] % a.eval_every == 0 or st["step"] == st["total"]:
            st["elapsed"] += time.time() - t_seg
            do_eval()
            t_seg = time.time()
        if a.stop_after and st["step"] >= a.stop_after:
            break
    print(f"train done: best step {st['best_step']} score {st['best']:.4f}", flush=True)


def final_eval(a, dev):
    """L10 and the best checkpoint on the tuning and held-out traces; writes <run>/acceptance.json and .md and
    assembles <run>/L10lc."""
    vdt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    best = os.path.join(a.ckpt_dir, "best")
    res = {"best": json.load(open(os.path.join(a.ckpt_dir, "best.json")))["step"], "splits": {}}
    for split in ("tuning", "heldout"):
        items = load_traces(a.run_dir, a.tgt_dir, {split})
        for name, path in (("L10", a.init), ("L10lc", best)):
            hf = AutoModelForCausalLM.from_pretrained(path, dtype=vdt).to(dev).eval()
            s, sc, per = evaluate(hf, items, vdt)
            res["splits"].setdefault(split, {})[name] = {"summary": s, "score": round(sc, 4), "per_problem": per}
            print(f"{split} {name}: {sc:.4f}", flush=True)
            del hf
    write_json(os.path.join(a.run_dir, "acceptance.json"), res)
    md = table(res)
    open(os.path.join(a.run_dir, "acceptance.md"), "w").write(md)
    out = os.path.join(a.run_dir, "L10lc")
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(best, out)
    open(os.path.join(out, "acceptance.md"), "w").write(md)
    shutil.copy(os.path.join(a.run_dir, "distill_log.json"), os.path.join(out, "distill_log.json"))
    print(md, flush=True)


def table(res):
    lines = [f"# L10lc (best tuning step {res['best']}) vs L10: acceptance, window 1,024, sampler T 0.6",
             "", ("Acceptance: the drafter's sample, given the recorded prefix and the shared per-position noise, "
                  "equals the 4B's sample. Pooled over positions; bins by absolute position in the context."), ""]
    for split, by in res["splits"].items():
        lines += [f"## {split}", "", "| task | bin | positions | problems | L10 | L10lc | gain |", "|---|---|---|---|---|---|---|"]
        for key, r in by["L10"]["summary"].items():
            t, b = key.split("|")
            x, y = r["accept"], by["L10lc"]["summary"][key]["accept"]
            gain = f"{y - x:+.3f}" if x is not None and y is not None else ""
            lines.append(f"| {t} | {b} | {r['positions']} | {r['problems']} | {x} | {y} | {gain} |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["train", "eval"])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tgt-dir", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--init", default=L10)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--minutes", type=float, default=100, help="training budget (schedule set after calib_steps)")
    ap.add_argument("--max-steps", type=int, default=8000)
    ap.add_argument("--calib-steps", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--eval-frac", type=float, default=0.05, help="expected share of time spent in evals")
    ap.add_argument("--stop-after", type=int, default=0, help="smoke runs: stop after this many steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = engine.pick_device(a.device)
    (train if a.what == "train" else final_eval)(a, dev)


if __name__ == "__main__":
    main()
