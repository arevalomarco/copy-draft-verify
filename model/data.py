"""Plain-decoding traces (docs/FORMATS.md section 1) and the per-position features replay and stats share.

A trace is a dict: id, kind ('math'/'code'), split ('tuning'/'heldout'/'unused'/None), prompt and tokens
(int lists), draft {(name, W): int array over generated positions}, finished ('eos'/'cap'), source.
"""

import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "shared"))
from lookup import GMAX, Lookup  # noqa: E402

AMAX = 32  # longest copy agreement recorded per position
LOOP_PMAX = 512  # longest period the loop detector tries
LOOP_MIN = 32  # shortest periodic stretch (tokens) that counts as a loop


def split_of():
    s = json.load(open(os.path.join(ROOT, "shared", "split.json")))
    out = {i: "unused" for i in s["unused"]}
    for part in ("tuning", "heldout"):
        for ids in s[part].values():
            out.update({i: part for i in ids})
    return out


def drafter_arrays(z):
    """{(name, W): array} of an npz's draft_<name>_w<W> and dmargin_<name>_w<W> entries."""
    draft, dmargin = {}, {}
    for k in z.files:
        m = re.fullmatch(r"(d?margin|draft)_(.+)_w(\d+)", k)
        if m and m.group(1) == "draft":
            draft[(m.group(2), int(m.group(3)))] = np.asarray(z[k], dtype=np.int64)
        elif m and m.group(1) == "dmargin":
            dmargin[(m.group(2), int(m.group(3)))] = np.asarray(z[k], dtype=np.float32)
    return draft, dmargin


def load_npz(path):
    z = np.load(path)
    meta_path = path[:-4] + ".json"
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    tid = meta.get("id", os.path.basename(path)[:-4])
    draft, dmargin = drafter_arrays(z)
    return {"id": tid, "kind": meta.get("kind"), "split": meta.get("split", split_of().get(tid)),
            "prompt": z["prompt"].tolist(), "tokens": z["tokens"].tolist(), "draft": draft, "dmargin": dmargin,
            "finished": meta.get("finished", "eos"), "source": path, "node": meta.get("node"),
            **({"t_plain": np.asarray(z["t_plain"], dtype=np.float32)} if "t_plain" in z.files else {})}


def load_dir(d):
    return [load_npz(f) for f in sorted(glob.glob(os.path.join(d, "*.npz")))]


def load_jobA(requests, prompts):
    """Plain traces of an earlier SGLang run: valid for copy statistics only (SGLang's own sampler, no drafter arrays)."""
    pr = {json.loads(line)["pid"]: json.loads(line)["prompt_ids"] for line in open(prompts)}
    sp = split_of()
    out = []
    for line in open(requests):
        d = json.loads(line)
        if d.get("error") or not d.get("output_ids"):
            continue
        pid = d["pid"]
        out.append({"id": pid, "kind": "math" if pid.startswith("aime") else "code", "split": sp.get(pid),
                    "prompt": pr[pid], "tokens": d["output_ids"], "draft": {},
                    "finished": "eos" if d["finish_reason"] == "stop" else "cap", "source": requests})
    return out


def copy_table(tr):
    """Per generated position i (absolute c = P + i), the copy-only lookup with the index advanced to c:
    J (source position, -1 if none), G (match length), A (agreement of full[J:] with full[c:], capped at AMAX
    and at the committed context c - J), exactly what a cycle starting at c would see; and ND, the number of
    distinct tokens that have followed the matched g-gram in the committed context (ambiguity of the copy)."""
    full = tr["prompt"] + tr["tokens"]
    P, n = len(tr["prompt"]), len(full)
    lk = Lookup(full, P)
    N = n - P
    J = np.full(N, -1, dtype=np.int64)
    G = np.zeros(N, dtype=np.int64)
    A = np.zeros(N, dtype=np.int64)
    ND = np.zeros(N, dtype=np.int64)
    nexts = [dict() for _ in range(GMAX + 1)]
    reg = 1
    for i in range(N):
        c = P + i
        lk.advance(c)
        for e in range(reg, c):  # same grams as Lookup.advance, each with the token that followed it
            for g in range(1, min(GMAX, e) + 1):
                nexts[g].setdefault(tuple(full[e - g:e]), set()).add(full[e])
        reg = max(reg, c)
        j, g = lk.match(c, 1)
        if j is None:
            continue
        J[i], G[i] = j, g
        ND[i] = len(nexts[g][tuple(full[c - g:c])])
        lim = min(AMAX, c - j, n - c)
        a = 0
        while a < lim and full[j + a] == full[c + a]:
            a += 1
        A[i] = a
    return J, G, A, ND


def loops(tokens, pmax=LOOP_PMAX, min_len=LOOP_MIN):
    """Loop detector. A loop is a stretch of at least max(3p, min_len) tokens with period p (p <= pmax), i.e.
    3+ periods. Returns (offline, causal): offline[i] marks tokens that repeat the token p before them inside
    such a stretch (the copyable part; the first period is not marked); causal[i] is True if the stretch
    ending at token i - 1 already qualifies (observable at a cycle starting at i)."""
    t = np.asarray(tokens)
    n = len(t)
    offline = np.zeros(n, dtype=bool)
    causal = np.zeros(n, dtype=bool)
    for p in range(1, min(pmax, n // 3) + 1):
        eq = t[p:] == t[:-p]  # eq[k]: t[k + p] == t[k]
        idx = np.arange(len(eq))
        run = idx - np.maximum.accumulate(np.where(eq, -1, idx))  # consecutive True ending at k
        need = max(2 * p, min_len - p)
        ok = run >= need
        if not ok.any():
            continue
        ends = np.flatnonzero(ok & ~np.append(ok[1:] & eq[1:], False))  # last qualifying index of each run
        for e in ends:
            s = e - run[e] + 1
            offline[s + p:e + p + 1] = True
        good = np.flatnonzero(ok) + p  # token index ending a qualifying stretch
        causal[good[good + 1 < n] + 1] = True
    return offline, causal


def features(tr):
    """Cached per-position features: copy table and loop flags."""
    if "_feat" not in tr:
        J, G, A, ND = copy_table(tr)
        off, cau = loops(tr["tokens"])
        tr["_feat"] = {"J": J, "G": G, "A": A, "ND": ND, "loop": off, "loop_causal": cau}
    return tr["_feat"]
