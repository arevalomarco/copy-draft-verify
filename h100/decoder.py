"""The three-level decoder on one GPU: copy lookup -> small drafter -> one verification pass of the target.

The PyTorch counterpart of mlx/decoder.py, on the engine in engine.py (Qwen3 on a preallocated cache, CUDA
graphs, per-position Gumbel noise). The drafter is a second model with its own
cache: a sliding window (the prompt plus the last --window tokens) in a ring buffer of fixed size, so every
drafter pass reads the same number of keys however long the context is. Both models sample with the same
per-position noise, so a tentative token is kept only if it is the token the target samples at that position.

Per problem, in one process: plain decoding, copy drafts with full verification (--copy_m), every
three-level setting (--cfg m:passes:maxt), then plain decoding again. Speedups are over the mean of the two
plain runs; their ratio is recorded as plain_drift. One JSON per problem in <out>/three/, skipped if present.
A preempted job resumes inside a problem if it restarts on the same node. With --runs, every run also gets
<out>/runs/<arm>/<id>.json (one entry per cycle) and <id>.tokens.npy (docs/FORMATS.md section 3).

  python decoder.py --drafter L10 --split test --cap 16000 \
      --copy_m 8 --cfg 8:2:15,8:3:15,8:4:15,2:3:8,0:3:8 --engine graph --out runs/H_L10
"""

import argparse
import bisect
import json
import os
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "shared")]
import engine  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lookup import Lookup  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

BIG = 1 << 40
STUDENT = "Qwen/Qwen3-0.6B"
AIME = os.path.join(HERE, "data", "aime30.json")
DRAFTERS = os.path.join(HERE, "drafters")


def split_of(i):
    """Fixed split over the 30 AIME 2024 problems sorted by id: 10 test, 4 validation, 16 train. The distilled
    drafters were trained on the train problems (and on other years), so only test problems are timed."""
    return "test" if i % 3 == 0 else ("val" if i % 15 in (1, 7) else "train")


def load_student(path, dev, dtype=torch.float32, layers=0):
    """A drafter: an HF repo or a folder saved by the distillation run. layers > 0 keeps that many evenly
    spaced layers of an unpruned model (first and last always kept)."""
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
    total = len(hf.model.layers)
    if layers and layers < total:
        keep = sorted({round(i * (total - 1) / (layers - 1)) for i in range(layers)}) if layers > 1 else [0]
        hf.model.layers = torch.nn.ModuleList([hf.model.layers[i] for i in keep])
        for i, layer in enumerate(hf.model.layers):
            if hasattr(layer.self_attn, "layer_idx"):
                layer.self_attn.layer_idx = i
        if getattr(hf.config, "layer_types", None) is not None:
            hf.config.layer_types = [hf.config.layer_types[i] for i in keep]
        hf.config.num_hidden_layers = len(keep)
    return hf.to(dev).eval()


def resolve_drafter(spec):
    """(name, path) of a drafter spec: 'base' is the stock 0.6B, a folder name of drafters/ is that folder,
    anything else is a path or an HF repo."""
    if spec in ("base", STUDENT):
        return "base", STUDENT
    if not os.path.isabs(spec) and os.path.isdir(os.path.join(DRAFTERS, spec)):
        return spec, os.path.join(DRAFTERS, spec)
    return os.path.basename(spec.rstrip("/")), spec


def load_items(tok, path, ids=None, split="all"):
    """(problem, prompt ids) pairs. A problem with `prompt_ids` is used as rendered (prompts an earlier SGLang run rendered); others
    are rendered with engine.encode_chat. ids picks and orders problems; without ids, the AIME split."""
    probs = json.load(open(path))
    if ids:
        by = {p["id"]: p for p in probs}
        probs = [by[i] for i in ids]
    else:
        probs = test_ids(probs, split)
    return [(p, p.get("prompt_ids") or engine.encode_chat(tok, p["text"])) for p in probs]


def sinkcap_of(items):
    return engine.roundup(max(len(it[1]) for it in items) + 1, 64)


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def agree(draft, toks):
    a = 0
    while a < len(draft) and draft[a] == toks[a]:
        a += 1
    return a


def commit(ctx, toks, eos):
    """Append toks to ctx through the first end token; True if one was appended."""
    for t in toks:
        ctx.append(t)
        if t in eos:
            return True
    return False


def log(cyc, **v):
    for k, x in v.items():
        cyc[k].append(x)


MARK = 1024  # generated tokens between timing marks, for speedup by output position
CATCHUP = 17  # rows per drafter catch-up pass after copy-only cycles (model/replay.py prices the same)


def mark(marks, n, t0):
    while (len(marks) + 1) * MARK <= n:
        marks.append(time.perf_counter() - t0)


def clock(timers):
    return time.perf_counter if timers else float


def plain(st, prompt, n_tokens, eos, marks=None, gaps=None):
    """Plain decoding: one 1-row pass of the target per token. Appends a time to `marks` every MARK tokens.
    gaps (device tensor; st made with gap=True) receives each step's noisy-score margin, without a sync.
    Returns (tokens, seconds, cycles) with cycles {pos, ms}: one entry per token."""
    marks = [] if marks is None else marks
    e = st.e
    e.prefill(prompt[:-1])
    ctx = list(prompt)
    cyc = defaultdict(list)
    engine.sync(e.dev)
    t0 = last = time.perf_counter()
    while len(ctx) - len(prompt) < n_tokens:
        t = st([ctx[-1]], len(ctx) - 1)[0]
        if gaps is not None:
            gaps[len(ctx) - len(prompt)] = st.gap[0]
        ctx.append(t)
        mark(marks, len(ctx) - len(prompt), t0)
        now = time.perf_counter()
        log(cyc, pos=len(ctx) - 1, ms=1e3 * (now - last))
        last = now
        if t in eos:
            break
    return ctx[len(prompt):], time.perf_counter() - t0, dict(cyc)


def drafted(st, prompt, n_tokens, eos, m, timers=False):
    """Copy drafts with full verification: one pass of the target over [last token, up to m copied tokens]."""
    e = st.e
    e.prefill(prompt[:-1])
    ctx = list(prompt)
    lk = Lookup(ctx, len(ctx))
    cyc = defaultdict(list)
    marks = []
    done = False
    tick = clock(timers)
    engine.sync(e.dev)
    t0 = last = time.perf_counter()
    while len(ctx) - len(prompt) < n_tokens and not done:
        pos = len(ctx)
        lk.advance(pos)
        j, g = lk.match(pos, 1)
        room = n_tokens - (pos - len(prompt)) - 1  # never commit past n_tokens, so N matches plain
        draft = ctx[j:min(j + m, pos, j + room)] if j is not None and room > 0 else []
        rows = [ctx[-1]] + draft
        t1 = tick()
        toks = st(rows, pos - 1)
        t2 = tick()
        done = commit(ctx, toks[:agree(draft, toks) + 1], eos)
        mark(marks, len(ctx) - len(prompt), t0)
        now = time.perf_counter()
        log(cyc, pos=pos, match_len=g, n_copy=len(draft), passes=0, r=len(rows), accepted=len(ctx) - pos,
            ms=1e3 * (now - last))
        if timers:
            log(cyc, ms_lookup=1e3 * (t1 - last), ms_verify=1e3 * (t2 - t1))
        last = now
    dt = time.perf_counter() - t0
    gen = ctx[len(prompt):]
    n = len(cyc["pos"])
    acc = sum(cyc["accepted"]) - n  # copied tokens kept (equal to the counted agreements unless an end token cut a cycle)
    fired = sum(c > 0 for c in cyc["n_copy"])
    return gen, dt, {"marks": marks, "passes": n, "rows_per_pass": sum(cyc["r"]) / n, "tokens_per_pass": len(gen) / n,
                     "fired": fired / n, "accepted_per_draft": acc / max(1, fired),
                     "accepted_per_drafted_token": acc / max(1, sum(cyc["n_copy"]))}, dict(cyc)


class WindowQwen3(engine.Qwen3):
    """Qwen3 with a sliding-window cache. Slots [0, sinkcap) hold the prompt (position p in slot p); the
    rest is a ring of `ring` slots for later positions. A query at position q reads the prompt and the keys
    at positions in (q - window, q]. Every pass reads all `cap` slots, so its cost does not grow with the
    context. Rejected rows need no undo: a slot remembers the position it holds, a stale row sits at a
    position past the query and is masked, and it is overwritten when the decoder feeds that position again."""

    def __init__(self, hf, maxpos, sinkcap, window, slack=64):
        cap = engine.roundup(sinkcap + window + slack, 256)  # aligned key count (bf16 is slow otherwise)
        super().__init__(hf, maxpos, slots=cap)  # RoPE tables and position ids up to maxpos
        self.cap, self.sinkcap, self.window, self.ring = cap, sinkcap, window, cap - sinkcap
        self.slot_pos = torch.full((cap,), BIG, device=self.dev, dtype=torch.int64)
        self.sink = torch.zeros((), device=self.dev, dtype=torch.int64)

    def reset(self, sink):
        assert sink <= self.sinkcap, (sink, self.sinkcap)
        self.sink.fill_(sink)
        self.slot_pos.fill_(BIG)

    def index(self, positions, kv_len):
        slots = torch.where(positions < self.sink, positions, self.sinkcap + (positions - self.sink) % self.ring)
        self.slot_pos.index_copy_(0, slots, positions)
        sp, qp = self.slot_pos[None, :], positions[:, None]
        return slots, (sp <= qp) & ((sp < self.sink) | (sp > qp - self.window)), self.cap


class WindowStepper(engine.Stepper):
    """A Stepper whose passes always read the whole window cache: one CUDA graph per row count."""

    def kv_len(self, start, n):
        return self.e.cap

    def capture_rows(self, ns):
        t0 = time.perf_counter()
        self.e.reset(0)
        for n in ns:
            self.capture(n, self.e.cap)
        self.e.reset(0)
        return time.perf_counter() - t0


def three(tst, dst, prompt, n_tokens, eos, m, passes, maxt, timers=False, policy=None, gate=None):
    """Copy -> drafter -> target. Each drafter pass is fed the tokens it has not processed and up to m copied
    tokens; it keeps the copies equal to its own samples and adds one token of its own. After `passes`
    drafter passes (or maxt tentative tokens) the target verifies all tentative tokens in one pass.
    policy(L, g, acc) -> (m, passes, maxt), if given, picks the setting at every cycle start (L context length,
    g the cycle's match length, acc the running acceptance of docs/FORMATS.md section 4); passes = 0 is a copy
    draft with full verification, capped at min(maxt, room). A drafter that skipped cycles catches up in passes
    of at most CATCHUP rows.
    gate(L) -> (theta_stop, max_passes, theta_copy), if given (section 4b; dst made with gap=True): `passes` becomes
    the minimum, and after it a cycle stops drafting once the drafter's own token has margin mu < theta_stop; a
    copy is cut at the first agreed token whose margin is below theta_copy (None: no cut)."""
    te, de = tst.e, dst.e
    te.prefill(prompt[:-1])
    de.reset(len(prompt))
    de.prefill(prompt[:-1])
    ctx = list(prompt)
    dvalid = len(ctx) - 1  # the drafter's cache holds the right token at every position below this
    lk = Lookup(ctx, len(ctx))
    cyc = defaultdict(list)
    marks = []
    done = False
    acc = 0.5
    tick = clock(timers)
    engine.sync(te.dev)
    t0 = last = time.perf_counter()
    while len(ctx) - len(prompt) < n_tokens and not done:
        start = len(ctx)
        room = n_tokens - (start - len(prompt)) - 1
        lk.advance(start)
        j0, g0 = lk.match(start, 1)
        cm, cp, ct = policy(start, g0, acc) if policy else (m, passes, maxt)
        th_stop, maxp, th_copy = gate(start) if gate and cp else (None, cp, None)
        mu = float("nan")
        lim = min(ct, room)
        tent = []
        used = n_copy = kept = d_rows = catchup = 0
        t_look, t_draft = tick() - last, 0.0
        dv = dvalid
        if cp == 0 and j0 is not None and room > 0:
            tent = ctx[j0:min(j0 + cm, start, j0 + lim)]
            n_copy = len(tent)
        t1 = tick()
        while cp and start - dv > 2:
            c = min(start - 2 - dv, CATCHUP)
            dst(ctx[dv:dv + c], dv)
            dv += c
            catchup += 1
            d_rows += c
        t_draft += tick() - t1
        while used < max(cp, maxp) and len(tent) < lim:
            t1 = tick()
            cur = ctx + tent
            pos = len(cur)
            draft = []
            cap = lim - len(tent) - 1
            if cm and cap > 0:
                if used:
                    lk.ctx = cur  # match the suffix of the tentative context against the committed one
                    j, _ = lk.match(pos, 1)
                    lk.ctx = ctx
                else:
                    j = j0
                if j is not None:
                    draft = cur[j:min(j + cm, len(ctx), j + cap)]
            head = cur[dv:]  # tokens the drafter has not processed (at least the last one)
            t2 = tick()
            toks = dst(head + draft, dv)[len(head) - 1:]
            t3 = tick()
            a = agree(draft, toks)
            if gate and cp:
                marg = dst.gap[len(head) - 1:len(head) + len(draft)].tolist()  # rows that sampled the copies, then its own
                if th_copy is not None:
                    a = next((i for i in range(a) if marg[i] < th_copy), a)
                mu = marg[a]
            dv = pos + a  # head and the accepted copies are now in the drafter's cache
            tent += toks[:a + 1]
            used += 1
            n_copy += len(draft)
            kept += a
            d_rows += len(head) + len(draft)
            t_look += t2 - t1
            t_draft += t3 - t2
            if th_stop is not None and used >= cp and mu < th_stop:
                break
        t4 = tick()
        toks = tst([ctx[-1]] + tent, start - 1)
        t5 = tick()
        b = agree(tent, toks)
        dvalid = min(dv, start + b)  # tentative rows the target rejected are stale in the drafter's cache
        done = commit(ctx, toks[:b + 1], eos)
        mark(marks, len(ctx) - len(prompt), t0)
        now = time.perf_counter()
        log(cyc, pos=start, match_len=g0, n_copy=n_copy, n_copy_kept=kept, passes=used, r=1 + len(tent),
            accepted=len(ctx) - start, drafter_rows=d_rows, catchup=catchup, acc=acc, act_copy=cm, act_passes=cp,
            act_maxt=ct, mu_last=mu, ms=1e3 * (now - last))
        if timers:
            log(cyc, ms_lookup=1e3 * t_look, ms_draft=1e3 * t_draft, ms_verify=1e3 * (t5 - t4))
        if tent:
            acc = 0.9 * acc + 0.1 * b / len(tent)
        last = now
    dt = time.perf_counter() - t0
    gen = ctx[len(prompt):]
    c = len(cyc["pos"])
    st = {"marks": marks, "cycles": c, "drafter_passes": sum(cyc["passes"]), "tentative": sum(cyc["r"]) - c,
          "accepted": sum(cyc["accepted"]) - c, "drafter_rows": sum(cyc["drafter_rows"]), "target_rows": sum(cyc["r"])}
    st.update({"tokens_per_cycle": len(gen) / c, "drafter_passes_per_cycle": st["drafter_passes"] / c,
               "accepted_per_tentative": st["accepted"] / max(1, st["tentative"]),
               "drafter_rows_per_pass": st["drafter_rows"] / max(1, st["drafter_passes"]),
               "target_rows_per_cycle": st["target_rows"] / c})
    return gen, dt, st, dict(cyc)


def pass_ms(st, rows, start, reps=200):
    """Median-free quick timing of one pass with `rows` rows at position `start` (cache contents irrelevant)."""
    ids = [1000 + i for i in range(rows)]
    for _ in range(20):
        st(ids, start)
    engine.sync(st.e.dev)
    t0 = time.perf_counter()
    for _ in range(reps):
        st(ids, start)
    engine.sync(st.e.dev)
    return 1e3 * (time.perf_counter() - t0) / reps


def test_ids(probs, split):
    order = sorted(probs, key=lambda p: p["id"] + "_s0.json")  # the order the distillation split used (files named <id>_s0.json)
    return [p for i, p in enumerate(order) if split == "all" or split_of(i) == split]


def table_policy(spec):
    """A docs/FORMATS.md section 4 policy file as policy(L, g, acc) -> (n_copy, passes, maxt)."""
    Le, ge, ae, tb = spec["L_edges"], spec["g_edges"], spec["acc_edges"], spec["table"]
    return lambda L, g, acc: tuple(tb[bisect.bisect_right(Le, L)][bisect.bisect_right(ge, g)][bisect.bisect_right(ae, acc)])


def check_policy(spec):
    """Reject a policy file the decoders and model/replay.py would read differently."""
    cells = [c for t in spec["table"] for row in t for c in row]
    nL = len(spec["L_edges"]) + 1
    assert len(spec["table"]) == nL and all(len(t) == len(spec["g_edges"]) + 1 for t in spec["table"]), spec["id"]
    assert all(len(row) == len(spec["acc_edges"]) + 1 for t in spec["table"] for row in t), spec["id"]
    assert all(t >= n for n, p, t in cells if p == 0), (spec["id"], "a copy-only cell needs maxt >= n_copy")
    if "margin_stop" in spec:
        assert len(spec["margin_stop"]) == nL and spec["max_passes"] >= max(p for _, p, _ in cells), spec["id"]
    if "margin_copy" in spec:
        assert "margin_stop" in spec and spec["margin_copy"] is not None and len(spec["margin_copy"]) == nL, spec["id"]
    return spec


def margin_gate(spec):
    """The section 4b keys of a policy file as gate(L) -> (theta_stop, max_passes, theta_copy); None without them."""
    if "margin_stop" not in spec:
        return None
    Le, stop, copy = spec["L_edges"], spec["margin_stop"], spec.get("margin_copy")
    return lambda L: (stop[bisect.bisect_right(Le, L)], spec["max_passes"], copy and copy[bisect.bisect_right(Le, L)])


def save(obj, path):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"))
    os.replace(tmp, path)


def parse_cfg(c, default):
    """'m:passes:maxt' (drafter `default`) or 'name:m:passes:maxt'."""
    f = c.split(":")
    return (default if len(f) == 3 else f[0],) + tuple(int(v) for v in f[-3:])


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen3-4B")
    ap.add_argument("--drafter", default=STUDENT, help="comma-separated: base, a folder of drafters/, a path, or an HF repo")
    ap.add_argument("--layers", type=int, default=0, help="prune the drafters to this depth (0 = as saved)")
    ap.add_argument("--dtype", default="bf16", choices=list(engine.DTYPES))
    ap.add_argument("--device", default=None)
    ap.add_argument("--problems", default=AIME, help="JSON list of {id, kind, text} or {id, kind, prompt_ids}")
    ap.add_argument("--split", default="test", choices=["test", "val", "train", "all"])
    ap.add_argument("--ids", default="", help="comma-separated problem ids, in run order (overrides --split)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cap", type=int, default=16000)
    ap.add_argument("--copy_m", default="8")
    ap.add_argument("--cfg", default="8:3:15,8:2:15,2:3:8,0:3:8",
                    help="[drafter name:]m:drafter passes:max tentative tokens; without a name, the first drafter")
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--engine", default="eager", choices=["eager", "graph"])
    ap.add_argument("--bucket", type=int, default=1024)
    ap.add_argument("--runs", action="store_true", help="also write <out>/runs/<arm>/<id>.json (per-cycle log) and .tokens.npy")
    ap.add_argument("--timers", action="store_true", help="per-cycle lookup, drafter and verify times in the cycle log")
    ap.add_argument("--policy", default="",
                    help="comma-separated policy files (docs/FORMATS.md section 4), arms adaptive:<id>; file@name runs it with drafter name")
    ap.add_argument("--deadline", type=float, default=0, help="unix time after which no new run starts (0 = none)")
    ap.add_argument("--stop_if", default="", help="no new run starts once this path exists")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    engine.strict_fp32()
    dev = engine.pick_device(a.device)
    od = os.path.join(a.out, "three")
    os.makedirs(od, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.repo)
    eos = engine.eos_ids(tok)
    items = load_items(tok, a.problems, a.ids.split(",") if a.ids else None, a.split)
    if a.limit:
        items = items[:a.limit]
    todo = [it for it in items if not os.path.exists(os.path.join(od, f"{it[0]['id']}_s{a.seed}.json"))]
    print(f"{len(items)} problems, {len(items) - len(todo)} already done", flush=True)
    if not todo:
        return
    drafters = dict(resolve_drafter(s) for s in a.drafter.split(","))
    first = next(iter(drafters))
    cms = [int(x) for x in a.copy_m.split(",") if x]
    cfgs = [parse_cfg(c, first) for c in a.cfg.split(",") if c]
    pols = []
    for f in (x for x in a.policy.split(",") if x):
        path, _, name = f.partition("@")
        sp = check_policy(json.load(open(path)))
        pols.append(dict(sp, drafter=name, id=f"{sp['id']}@{name}") if name else sp)
    cells = [c for sp in pols for t in sp["table"] for row in t for c in row]
    for sp in pols:
        assert sp.get("drafter") in drafters or not any(c[1] for t in sp["table"] for row in t for c in row), sp["id"]
    t_rows = 1 + max([c[3] for c in cfgs] + cms + [max(c[0], c[2]) for c in cells])
    d_rows = max(2 + max([c[1] for c in cfgs] + [c[0] for c in cells] + [0]), CATCHUP if pols else 0)
    hf = engine.load_hf(a.repo, a.dtype, dev)
    maxlen = engine.roundup(max(len(it[1]) for it in items) + a.cap + t_rows + 16, a.bucket)
    te = engine.Qwen3(hf, maxlen)
    tst = engine.Stepper(te, a.seed, a.engine, a.bucket, max_rows=t_rows)
    cap_s = tst.capture_all(range(1, t_rows + 1), maxlen) if a.engine == "graph" else 0.0
    hfs = {name: load_student(path, dev, engine.DTYPES[a.dtype], layers=a.layers) for name, path in drafters.items()}
    engines, steppers = {}, {}

    def stepper(name, w, gap=False):
        """The drafter `name` with window w; gap=True also returns its margins (section 4b policies only)."""
        nonlocal cap_s
        if (name, w) not in engines:
            engines[name, w] = WindowQwen3(hfs[name], maxlen, sinkcap_of(items), w)
        if (name, w, gap) not in steppers:
            steppers[name, w, gap] = st = WindowStepper(engines[name, w], a.seed, a.engine, a.bucket, max_rows=d_rows, gap=gap)
            if a.engine == "graph":
                cap_s += st.capture_rows(range(1, d_rows + 1))
        return steppers[name, w, gap]

    dsts = {name: stepper(name, a.window) for name in drafters}
    psts = {sp["id"]: stepper(sp.get("drafter") or first, sp.get("W") or a.window, bool(margin_gate(sp))) for sp in pols}
    dst = dsts[first]
    mid = min(maxlen - t_rows - 1, 4096)
    cost = {"target_1row_ms": pass_ms(tst, 1, mid), "target_8row_ms": pass_ms(tst, min(8, t_rows), mid),
            "drafter_1row_ms": pass_ms(dst, 1, mid), "drafter_3row_ms": pass_ms(dst, min(3, d_rows), mid)}
    meta = {"repo": a.repo, "drafter": drafters[first], "drafter_layers": len(dst.e.layers), "dtype": a.dtype,
            "device": str(dev), "engine": a.engine, "bucket": a.bucket, "cap": a.cap, "window": a.window,
            "drafter_slots": dst.e.cap, "torch": torch.__version__, "graph_capture_s": cap_s, "maxlen": maxlen,
            "gpu": torch.cuda.get_device_name() if dev.type == "cuda" else dev.type, "pass_ms_at_4k": cost,
            "drafters": {n: {"path": drafters[n], "layers": len(d.e.layers), "slots": d.e.cap} for n, d in dsts.items()},
            "catchup_rows": CATCHUP, "arm_order": "as listed on even-indexed problems, reversed on odd ones (plain first and last)",
            "policies": {sp["id"]: {"drafter": sp.get("drafter") or first, "W": psts[sp["id"]].e.window, "gate": bool(margin_gate(sp))}
                         for sp in pols}}
    print(json.dumps(meta), flush=True)
    host = os.uname().nodename
    key = [a.copy_m, a.cfg, a.cap]
    arms = [(f"copy_m{m}", f"copy:m{m}", lambda p, n, m=m: drafted(tst, p, n, eos, m, a.timers)) for m in cms]
    arms += [(f"three_{m}:{p}:{mt}" if d == first else f"three_{d}:{m}:{p}:{mt}", f"three:{d}:{m}:{p}:{mt}",
              lambda pr, n, d=d, m=m, p=p, mt=mt: three(tst, dsts[d], pr, n, eos, m, p, mt, a.timers))
             for d, m, p, mt in cfgs]
    arms += [(f"adaptive_{sp['id']}", f"adaptive:{sp['id']}",
              lambda pr, n, sp=sp: three(tst, psts[sp["id"]], pr, n, eos,
                                         0, 0, 0, a.timers, table_policy(sp), margin_gate(sp)))
             for sp in pols]
    key.append([sp["id"] for sp in pols])

    def late():
        if (a.deadline and time.time() > a.deadline) or (a.stop_if and os.path.exists(a.stop_if)):
            print("deadline or stop file reached: stopping before the next run", flush=True)
            return True
        return False

    def run_path(arm, pid):
        d = os.path.join(a.out, "runs", arm)
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, pid)

    def write_run(arm, pid, gen, dt, cyc, ref):
        if not a.runs:
            return
        p = run_path(arm, pid)
        np.save(p + ".tokens.npy", np.asarray(gen, dtype=np.int32))
        save({"arm": arm, "id": pid, "host": host, "seed": a.seed, "cap": a.cap, "n_tokens": len(gen),
              "tokens_per_s": len(gen) / dt, "first_diff_vs_plain": first_diff(ref, gen), "cycles": cyc}, p + ".json")

    index = {it[0]["id"]: i for i, it in enumerate(items)}
    for prob, prompt in todo:
        pid = prob["id"]
        path = os.path.join(od, f"{pid}_s{a.seed}.json")
        # A preempted job resumes inside a problem, but only on the same node: speeds are comparable within
        # one node only, and every run of a problem is compared with the plain runs that bracket it.
        part = path + ".part"
        st = json.load(open(part)) if os.path.exists(part) else {}
        if st.get("host") != host or st.get("key") != key:
            st = {"host": host, "key": key, "runs": {}}
        runs = st["runs"]
        if late():
            return
        plain(tst, prompt, 48, eos)  # warm-up
        if "plain1" not in st:
            st["plain1_marks"] = []
            gen, dt, cyc = plain(tst, prompt, a.cap, eos, st["plain1_marks"])
            st["ref"], st["plain1"] = gen, len(gen) / dt
            write_run("plain", pid, gen, dt, cyc, gen)
            save(st, part)
        ref, plain1 = st["ref"], st["plain1"]
        for k, arm, fn in (arms if index[pid] % 2 == 0 else arms[::-1]):  # node drift then biases no arm
            if k in runs:
                continue
            if late():
                return
            fn(prompt, 48)
            gen, dt, s, cyc = fn(prompt, a.cap)
            runs[k] = dict(s, N=len(gen), tok_s=len(gen) / dt, first_diff_vs_plain=first_diff(ref, gen))
            write_run(arm, pid, gen, dt, cyc, ref)
            save(st, part)
        if late():
            return
        plain2_marks = []
        gen, dt, cyc = plain(tst, prompt, a.cap, eos, plain2_marks)
        plain2 = len(gen) / dt
        write_run("plain_after", pid, gen, dt, cyc, ref)
        base = (plain1 + plain2) / 2
        for r in runs.values():
            r["speedup"] = r["tok_s"] / base
        if a.runs:
            for arm in ["plain", "plain_after"] + [arm for _, arm, _ in arms]:
                rec = json.load(open(run_path(arm, pid) + ".json"))
                save(dict(rec, speedup_vs_plain=rec["tokens_per_s"] / base, plain_drift=plain2 / plain1), run_path(arm, pid) + ".json")
        rec = dict(meta, id=pid, kind=prob.get("kind"), seed=a.seed, prompt_len=len(prompt), N_plain=len(ref), host=host,
                   plain_tok_s=plain1, plain_repeat_tok_s=plain2, plain_drift=plain2 / plain1,
                   plain_marks=st.get("plain1_marks", []), plain_repeat_marks=plain2_marks, runs=runs)
        print(f"{pid}: plain {len(ref)} tok {plain1:.1f}/{plain2:.1f} tok/s | "
              + " | ".join(f"{k} x{v['speedup']:.2f}" for k, v in runs.items()), flush=True)
        save(rec, path)
        if os.path.exists(part):
            os.remove(part)


if __name__ == "__main__":
    main()
