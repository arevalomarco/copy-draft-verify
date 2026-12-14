"""Three-level decoder in MLX: copy drafts -> a small drafter with a sliding-window cache -> the 4B verifies.

  uv run --python 3.11 --with mlx==0.32.5 --with mlx-lm --with numpy python decoder.py --ids m2,c3 --tokens 2500

One cycle:
  1. up to `passes` drafter passes. Each feeds the drafter the tokens it has not seen yet plus up to `m`
     copied tokens (prompt lookup over the context so far), keeps the copied prefix that equals the drafter's
     own samples and adds the drafter's next token. These tokens are tentative.
  2. one pass of the target over the last committed token and the tentative tokens. It commits the prefix
     that equals its own samples, plus one token of its own.
Both models sample with the sampler of models.py and the same per-position noise, so every committed token
is the token plain decoding with the target samples at that position (up to the kernel rounding of an n-row
pass, as for the copy-draft decoder). Timed against plain decoding and against copy drafts with full
verification (copy_full) on the same prompt and seed, in the same process. Plain decoding is run
before and after the drafted runs of each prompt; speedups are against the mean of the two, and their ratio
is recorded so that a prompt disturbed by other work on the machine can be seen and rerun. With --runs, every
run is also written with its per-cycle log (docs/FORMATS.md section 3).
"""

import argparse
import bisect
import json
import os
import time

import mlx.core as mx
import numpy as np

import models as C

from lookup import Lookup  # noqa: E402

MARK = 1024  # generated tokens between timing marks, for speedup by output position


def mark(marks, n, t0):
    while (len(marks) + 1) * MARK <= n:
        marks.append(time.perf_counter() - t0)


def start(model, prompt, cache, prefix=()):
    """Fill the cache with everything before the last token: the prompt in one pass, then a recorded prefix of
    generated tokens in 512-token chunks (as the decoder would have committed them, up to multi-row rounding)."""
    model(mx.array(prompt[:-1])[None], cache=cache)
    mx.eval([c.keys for c in cache])
    rest = [prompt[-1]] + list(prefix)
    for i in range(0, len(rest) - 1, 512):
        model(mx.array(rest[i:min(i + 512, len(rest) - 1)])[None], cache=cache)
        mx.eval([c.keys for c in cache])
        mx.clear_cache()


def log(cycles, **kw):
    for k, v in kw.items():
        cycles.setdefault(k, []).append(v)


def plain(target, prompt, n_tokens, seed, eos, margin=False, prefix=()):
    """margin: also log the sampler's margin at every step (models.sample_margin)."""
    cache = C.make_cache(target)
    start(target, prompt, cache, prefix)
    ctx = list(prompt) + list(prefix)
    P0 = len(ctx)  # generation starts here
    marks, cyc = [], {}
    t0 = t = time.perf_counter()
    while len(ctx) - P0 < n_tokens:
        lg = target(mx.array([[ctx[-1]]]), cache=cache)
        if margin:
            tk, mg = C.sample_margin(lg[0], [len(ctx)], seed)
            tk, mg = mx.concatenate([tk.astype(mx.float32), mg]).tolist()
            tk = int(tk)
            log(cyc, margin=mg)
        else:
            tk = C.sample_rows(lg[0], [len(ctx)], seed).tolist()[0]
        ctx.append(tk)
        t1 = time.perf_counter()
        log(cyc, pos=len(ctx) - 1, r=1, accepted=1, ms=(t1 - t) * 1e3, src="f")
        t = t1
        mark(marks, len(ctx) - P0, t0)
        if tk in eos:
            break
    return ctx[P0:], time.perf_counter() - t0, {"passes": len(ctx) - P0, "marks": marks, "cycle_log": cyc}


def copy_full(target, prompt, n_tokens, seed, eos, m, prefix=()):
    """Copy drafts with full verification: up to m copied tokens per cycle, checked by one pass of the target."""
    cache = C.make_cache(target)
    start(target, prompt, cache, prefix)
    ctx = list(prompt) + list(prefix)
    P0 = len(ctx)  # generation starts here
    lk = Lookup(ctx, len(ctx))
    passes = 0
    marks, cyc = [], {}
    done = False
    t0 = time.perf_counter()
    while len(ctx) - P0 < n_tokens and not done:
        tc = time.perf_counter()
        pos = len(ctx)
        lk.advance(pos)
        j, g = lk.match(pos, 1)
        room = n_tokens - (pos - P0) - 1
        draft = ctx[j:min(j + m, pos, j + room)] if j is not None and room > 0 else []
        tv = time.perf_counter()
        lg = target(mx.array([ctx[-1]] + draft)[None], cache=cache)
        toks = C.sample_rows(lg[0], list(range(pos, pos + 1 + len(draft))), seed).tolist()
        te = time.perf_counter()
        a = 0
        while a < len(draft) and draft[a] == toks[a]:
            a += 1
        if len(draft) - a:
            for c in cache:
                c.trim(len(draft) - a)
        for t in toks[:a + 1]:
            ctx.append(t)
            if t in eos:
                done = True
                break
        passes += 1
        log(cyc, pos=pos, match_len=g, n_copy=len(draft), n_copy_kept=len(draft), passes=0, r=1 + len(draft), accepted=len(ctx) - pos,
            src=("c" * a + "f")[:len(ctx) - pos], ms=(time.perf_counter() - tc) * 1e3, ms_lookup=(tv - tc) * 1e3, ms_verify=(te - tv) * 1e3)
        mark(marks, len(ctx) - P0, t0)
    return ctx[P0:], time.perf_counter() - t0, {"passes": passes, "marks": marks, "cycle_log": cyc}


class Policy:
    """Per-cycle action (n_copy, passes, maxt) from context length L, copy match length g and running acceptance
    acc, by table lookup (docs/FORMATS.md section 4). passes = 0: copy drafts verified by the target alone."""

    def __init__(self, spec):
        self.spec = spec
        self.id = spec["id"]
        self.edges = [spec.get("L_edges", []), spec.get("g_edges", []), spec.get("acc_edges", [])]

    @classmethod
    def fixed(cls, m, passes, maxt):
        return cls({"id": f"{m}:{passes}:{maxt}", "table": [[[[m, passes, maxt]]]]})

    def __call__(self, L, g, acc):
        a, b, c = (bisect.bisect_right(e, x) for e, x in zip(self.edges, (L, g, acc)))
        return tuple(self.spec["table"][a][b][c])

    def gate(self, L):
        """Margin gate (FORMATS.md 4b): (stop threshold, copy threshold or None, most passes), or None if absent.
        With a gate, the table's passes entry is the fewest passes."""
        if "margin_stop" not in self.spec:
            assert "margin_copy" not in self.spec and "max_passes" not in self.spec, f"{self.id}: margin keys without margin_stop"
            return None
        i = bisect.bisect_right(self.edges[0], L)
        copy = self.spec.get("margin_copy")
        return self.spec["margin_stop"][i], copy[i] if copy else None, self.spec["max_passes"]


def three(target, drafter, prompt, n_tokens, seed, eos, m, passes, maxt, window, policy=None, prefix=()):
    """policy: a Policy deciding (m, passes, maxt) each cycle; default the fixed setting given."""
    policy = policy or Policy.fixed(m, passes, maxt)
    acc = 0.5  # running share of tentative tokens the target accepts (exponential average, decay 0.9)
    tc = C.make_cache(target)
    dc = C.make_cache(drafter, sink=len(prompt), window=window)
    start(target, prompt, tc, prefix)
    start(drafter, prompt, dc, prefix)
    ctx = list(prompt) + list(prefix)
    P0 = len(ctx)  # generation starts here
    fed = len(ctx) - 1  # tokens of ctx the drafter's cache holds
    lk = Lookup(ctx, len(ctx))
    st = {"cycles": 0, "drafter_passes": 0, "tentative": 0, "accepted": 0, "drafter_rows": 0, "target_rows": 0, "marks": []}
    cyc = {}
    done = False
    t0 = time.perf_counter()
    while len(ctx) - P0 < n_tokens and not done:
        tcy = time.perf_counter()
        ms_lookup = 0.0
        room = n_tokens - (len(ctx) - P0) - 1
        tent, origin = [], ""  # origin: where each tentative token came from, c = a kept copy, d = the drafter
        lk.advance(len(ctx))
        j0, g0 = lk.match(len(ctx), 1)
        m, passes, maxt = policy(len(ctx), g0, acc)
        gate = policy.gate(len(ctx))
        most = gate[2] if gate else passes
        mu = float("inf")  # the drafter's margin on its own last token
        used = 0
        extra = 0  # rows of this cycle's tentative tokens in the drafter's cache
        match0 = n_copy = n_kept = 0
        if not passes and m and j0 is not None and room > 0:  # copy drafts only: the target checks them directly
            tent = ctx[j0:min(j0 + m, len(ctx), j0 + min(maxt, room))]
            origin = "c" * len(tent)
            match0, n_copy, n_kept = g0, len(tent), len(tent)
        ms_lookup += (time.perf_counter() - tcy) * 1e3
        while passes and used < most and len(tent) < min(maxt, room) and (used < passes or mu >= gate[0]):
            tl = time.perf_counter()
            cur = ctx + tent
            pos = len(cur)
            if used:
                lk.ctx = cur  # match the suffix of the tentative context against the committed one
                j, g = lk.match(pos, 1)
                lk.ctx = ctx
            else:
                j, g = j0, g0
            cap = min(maxt, room) - len(tent) - 1
            draft = cur[j:min(j + m, len(ctx), j + cap)] if (m and j is not None and cap > 0) else []
            match0 = match0 if used else (g if draft else 0)
            ms_lookup += (time.perf_counter() - tl) * 1e3
            head = cur[fed + extra:]  # tokens the drafter has not processed yet (at least the last one)
            feed = head
            if len(head) > 512:  # a backlog after copy-only cycles: chunks as in start(), so the window cache never overflows
                for i in range(0, len(head) - 1, 512):
                    drafter(mx.array(head[i:min(i + 512, len(head) - 1)])[None], cache=dc)
                    mx.eval([c.keys for c in dc])
                feed = head[-1:]
            lg = drafter(mx.array(feed + draft)[None], cache=dc)
            rows = lg[0][len(feed) - 1:]
            if gate:
                tk, mg = C.sample_margin(rows, list(range(pos, pos + 1 + len(draft))), seed)
                both = mx.concatenate([tk.astype(mx.float32), mg]).tolist()
                toks, mgs = [int(x) for x in both[:len(draft) + 1]], both[len(draft) + 1:]
            else:
                toks = C.sample_rows(rows, list(range(pos, pos + 1 + len(draft))), seed).tolist()
            a = 0
            while a < len(draft) and draft[a] == toks[a] and not (gate and gate[1] is not None and mgs[a] < gate[1]):
                a += 1
            if gate:
                mu = mgs[a]
            if len(draft) - a:
                for c in dc:
                    c.trim(len(draft) - a)
            extra += len(head) + a  # rows now in the drafter's cache for this cycle: head and the accepted copies
            tent += toks[:a + 1]
            origin += "c" * a + "d"
            used += 1
            n_copy += len(draft)
            n_kept += a
            st["drafter_rows"] += len(head) + len(draft)
        # verification by the target
        tv = time.perf_counter()
        pos = len(ctx)
        lg = target(mx.array([ctx[-1]] + tent)[None], cache=tc)
        toks = C.sample_rows(lg[0], list(range(pos, pos + 1 + len(tent))), seed).tolist()
        te = time.perf_counter()
        b = 0
        while b < len(tent) and tent[b] == toks[b]:
            b += 1
        if len(tent) - b:
            for c in tc:
                c.trim(len(tent) - b)
        new = []
        for t in toks[:b + 1]:
            new.append(t)
            if t in eos:
                done = True
                break
        # the drafter's cache holds ctx[:fed] and `extra` rows of this cycle (cur[fed:fed+extra]); keep the rows
        # that are still true: the old unseen tokens and the accepted tentative ones
        old_unseen = len(ctx) - fed
        keep = min(extra, old_unseen + b)
        if extra - keep:
            for c in dc:
                c.trim(extra - keep)
        ctx.extend(new)
        mark(st["marks"], len(ctx) - P0, t0)
        fed += keep
        st["cycles"] += 1
        st["drafter_passes"] += used
        st["tentative"] += len(tent)
        st["accepted"] += b
        st["target_rows"] += 1 + len(tent)
        log(cyc, g=g0, acc=acc, act_copy=m, act_passes=passes, act_maxt=maxt, mu_last=mu if gate and used else None)
        if tent:
            acc = 0.9 * acc + 0.1 * b / len(tent)
        log(cyc, pos=pos, match_len=match0, n_copy=n_copy, n_copy_kept=n_kept, passes=used, r=1 + len(tent), accepted=len(new),
            src=(origin[:b] + "f")[:len(new)], ms=(time.perf_counter() - tcy) * 1e3, ms_lookup=ms_lookup, ms_draft=(tv - tcy) * 1e3 - ms_lookup, ms_verify=(te - tv) * 1e3)
    dt = time.perf_counter() - t0
    gen = ctx[P0:]
    st.update({"tokens_per_cycle": len(gen) / max(1, st["cycles"]), "drafter_passes_per_cycle": st["drafter_passes"] / max(1, st["cycles"]),
               "accepted_per_tentative": st["accepted"] / max(1, st["tentative"]), "cycle_log": cyc})
    return gen, dt, st


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def save_run(runs, arm, pid, gen, dt, st, ref, base, drift):
    """One measured run in the shared format (docs/FORMATS.md section 3)."""
    d = os.path.join(runs, arm.replace(":", "_"))
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, f"{pid}.tokens.npy"), np.array(gen, dtype=np.int32))
    json.dump({"arm": arm, "id": pid, "tokens_per_s": len(gen) / dt, "speedup_vs_plain": (len(gen) / dt) / base, "plain_drift": drift,
               "first_diff_vs_plain": first_diff(ref, gen), "n_tokens": len(gen), "mlx": mx.__version__, "cycles": st["cycle_log"]},
              open(os.path.join(d, f"{pid}.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="m2,c3")
    ap.add_argument("--tokens", type=int, default=2500, help="cap on generated tokens (runs also stop at the end of the answer)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drafter", default="base", help="comma-separated drafter names (models.DRAFTERS) or paths")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--copy_m", default="1,2", help="draft lengths for the copy-only baseline")
    ap.add_argument("--cfg", default="2:2:7,4:1:5,0:2:3",
                    help="three-level settings m:passes:maxt, comma separated, for every --drafter; name@m:passes:maxt for one drafter")
    ap.add_argument("--attn", default="stock", choices=["stock", "auto"],
                    help="auto: route multi-row attention through this machine's tuned table (attn_routing.py tune)")
    ap.add_argument("--out", default=os.path.join(C.HERE, "out", "decoder3"))
    ap.add_argument("--policy", default="", help="comma-separated policy files (docs/FORMATS.md section 4), one arm each")
    ap.add_argument("--prefix_from", default="", help="traces folder (capture.py): start each run after the trace's first N tokens")
    ap.add_argument("--at", default="0", help="with --prefix_from: comma-separated N; --tokens then counts tokens after N")
    ap.add_argument("--reverse", action="store_true", help="run the drafted arms in reverse order (alternate it across problems)")
    ap.add_argument("--runs", default="", help="also write every run with its per-cycle log to <runs>/<arm>/<id>.json")
    a = ap.parse_args()
    mx.set_cache_limit(int(1e9))
    target, tok = C.load_model(C.TARGET)
    names = [n for n in a.drafter.split(",") if n]
    specs = [json.load(open(f)) for f in a.policy.split(",") if f]
    policies = [Policy(x) for sp in specs for x in ([sp] if "table" in sp else sp.values())]  # a fixed_<dev>.json holds several
    named = [c.split("@")[0] for c in a.cfg.split(",") if "@" in c]
    drafters = {n: C.load_model(n, a.bits)[0] for n in dict.fromkeys(names + named + [p.spec["drafter"] for p in policies if p.spec.get("drafter")])}
    if a.attn == "auto":
        import attn_routing

        assert attn_routing.install(), "no attention table for this chip: run `python attn_routing.py tune` first"
    eos = {int(x) for x in getattr(tok, "eos_token_ids", [tok.eos_token_id])}
    eos.add(tok.convert_tokens_to_ids("<|im_end|>"))
    from prompts import problems

    probs = problems(tok)
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    for pid in a.ids.split(","):
        kind, prompt = probs[pid]
        if not a.prefix_from:
            jobs.append((pid, kind, prompt, [], pid))
            continue
        toks = np.load(os.path.join(a.prefix_from, f"{pid}.npz"))["tokens"].tolist()
        for n in [int(x) for x in a.at.split(",")]:
            if n + a.tokens <= len(toks):
                jobs.append((pid, kind, prompt, toks[:n], f"{pid}_N{n}"))
            else:
                print(f"{pid}: trace has {len(toks)} tokens, skipping N={n}", flush=True)
    for pid0, kind, prompt, pre, pid in jobs:
        plain(target, prompt, 32, a.seed, eos)  # warm-up
        ref, tp, pst = plain(target, prompt, a.tokens, a.seed, eos, prefix=pre)
        rec = {"id": pid, "problem": pid0, "prefix_tokens": len(pre), "kind": kind, "seed": a.seed, "mlx": mx.__version__, "N": len(ref), "plain_tok_s": len(ref) / tp,
               "drafter": a.drafter, "bits": a.bits, "window": a.window, "attn": a.attn, "layers": len(next(iter(drafters.values())).layers),
               "plain_marks": pst["marks"], "runs": {}}
        print(f"{pid}: plain {len(ref) / tp:.1f} tok/s ({len(ref)} tokens)", flush=True)
        done = {"plain": (ref, tp, pst)}
        todo = []  # (arm, record key, run(n tokens, prefix)) in run order
        for m in [int(x) for x in a.copy_m.split(",") if x]:
            todo.append((f"copy:m{m}", f"copy_m{m}", lambda n, p, m=m: copy_full(target, prompt, n, a.seed, eos, m, prefix=p)))
        for name, cfg in [tuple(c.split("@")) if "@" in c else (n, c) for c in a.cfg.split(",") if c for n in ([None] if "@" in c else names)]:
            m, ps, mt = (int(x) for x in cfg.split(":"))
            todo.append((f"three:{name}:{cfg}", f"three_{cfg}" if len(names) == 1 and name == names[0] else f"three_{name}_{cfg}",
                         lambda n, p, d=drafters[name], m=m, ps=ps, mt=mt: three(target, d, prompt, n, a.seed, eos, m, ps, mt, a.window, prefix=p)))
        for pol in policies:
            d = drafters[pol.spec.get("drafter") or next(iter(drafters))]  # a copy-only policy uses no drafter pass
            todo.append((f"adaptive:{pol.id}", f"adaptive_{pol.id}",
                         lambda n, p, d=d, pol=pol: three(target, d, prompt, n, a.seed, eos, 0, 0, 0, pol.spec.get("W") or a.window, pol, prefix=p)))
        if a.reverse:  # alternated across problems, so steady machine drift does not favour one arm
            todo.reverse()
        for arm, key, run in todo:
            run(32, [])  # warm-up
            gen, dt, st = run(a.tokens, pre)
            done[arm] = (gen, dt, st)
            st.update({"tok_s": len(gen) / dt, "speedup": (len(gen) / dt) / (len(ref) / tp), "N": len(gen), "first_diff_vs_plain": first_diff(ref, gen)})
            rec["runs"][key] = st
            extra = (f", {st['tokens_per_cycle']:.2f} tokens/cycle, {st['drafter_passes_per_cycle']:.2f} drafter passes/cycle, "
                     f"target accepts {st['accepted_per_tentative']:.3f}") if "tokens_per_cycle" in st else f", {len(gen) / st['passes']:.2f} tokens/pass"
            print(f"   {arm}: {st['speedup']:.3f}x{extra}, same as plain for {st['first_diff_vs_plain']} tokens", flush=True)
        # plain decoding again, after the drafted runs: the two plain runs bracket them, so their ratio shows
        # how much the machine's speed moved meanwhile (other work on the GPU or memory), and their mean is the
        # baseline for the reported speedups
        _, tp2, pst2 = plain(target, prompt, a.tokens, a.seed, eos, prefix=pre)
        rec["plain_repeat_marks"] = pst2["marks"]
        rec["plain_repeat_tok_s"] = len(ref) / tp2
        rec["plain_drift"] = rec["plain_repeat_tok_s"] / rec["plain_tok_s"]
        base = 0.5 * (rec["plain_tok_s"] + rec["plain_repeat_tok_s"])
        if a.runs:
            for arm, (gen, dt, st) in done.items():
                save_run(a.runs, arm, pid, gen, dt, st, ref, base, rec["plain_drift"])
        for st in rec["runs"].values():
            st["speedup_vs_first_plain"] = st["speedup"]
            st["speedup"] = st["tok_s"] / base
            st.pop("cycle_log")
        print(f"   plain again: {rec['plain_repeat_tok_s']:.1f} tok/s (x{rec['plain_drift']:.3f} of the first run); speedups vs their mean: " +
              ", ".join(f"{k} {v['speedup']:.3f}" for k, v in rec["runs"].items()), flush=True)
        json.dump(rec, open(os.path.join(a.out, f"{pid}_s{a.seed}_L{rec['layers']}_w{a.window}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
