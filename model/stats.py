"""Statistics from traces alone, with 95% bootstrap intervals over problems.

Copy (every generated position c, the lookup a copy-only cycle at c would see; data.copy_table):
  hit rate P(g >= 1), match-length distribution P(g), survival S_k = P(first k copied tokens right | g, bin)
  for k = 1..K, by task kind and by loop flag (data.loops: inside a period-p stretch of 3+ periods and at
  least 32 tokens; offline label).
Drafter (per draft array (name, W)): alpha_k = P(drafter's k-th token right | first k-1 right) on the true
  prefix, by position bin; P(copy right | drafter agrees with copy) and | disagrees, at hit positions.

These are over all positions. A policy visits a biased subset (cycle starts follow rejections), so the
policy code re-estimates survival on the positions it visits (policy.py).

  uv run --with numpy python model/stats.py <trace dir> --out model/out/stats.json
"""

import argparse
import json

import numpy as np
from data import features, load_dir
from replay import EDGES, pos_bin  # noqa: F401

K = 16
GM = 8
B = 1000


def copy_counts(tr, edges=EDGES, k=K):
    """Per problem: counts indexed [loop 0/1, bin, g 0..GM] and survival counts [loop, bin, g, k]."""
    f = features(tr)
    G, A, lp = f["G"], f["A"], f["loop"].astype(int)
    b = pos_bin(np.arange(len(G)), edges)
    nb = len(edges) - 1
    n = np.zeros((2, nb, GM + 1))
    np.add.at(n, (lp, b, G), 1)
    s = np.zeros((2, nb, GM + 1, k))
    for kk in range(k):
        sel = A >= kk + 1
        np.add.at(s[..., kk], (lp[sel], b[sel], G[sel]), 1)
    return {"n": n, "s": s}


def drafter_counts(tr, key, edges=EDGES, k=K):
    """Per problem: run-length counts of drafter == target by bin, and copy-vs-drafter agreement counts."""
    f = features(tr)
    tok = np.asarray(tr["tokens"])
    D = tr["draft"][key]
    ok = (D == tok).astype(np.int64)
    N = len(tok)
    run = np.zeros(N + 1, dtype=np.int64)  # run[i]: consecutive right drafter tokens starting at i
    for i in range(N - 1, -1, -1):
        run[i] = run[i + 1] + 1 if ok[i] else 0
    run = run[:N]
    b = pos_bin(np.arange(N), edges)
    nb = len(edges) - 1
    atrisk = np.zeros((nb, k))
    right = np.zeros((nb, k))
    for kk in range(k):
        np.add.at(atrisk[:, kk], b[run >= kk], 1)
        np.add.at(right[:, kk], b[run >= kk + 1], 1)
    full = tr["prompt"] + tr["tokens"]
    hit = f["G"] > 0
    cp = np.array([full[j] if j >= 0 else -1 for j in f["J"]])
    agree = hit & (cp == D)
    cright = hit & (cp == tok)
    tab = np.zeros((nb, 2, 2))  # [bin, drafter agrees with copy, copy right]
    np.add.at(tab, (b[hit], agree[hit].astype(int), cright[hit].astype(int)), 1)
    return {"atrisk": atrisk, "right": right, "agree": tab}


def boot(per, fn, n=B, seed=0):
    """fn(sum of per-problem count dicts) on the pooled sample, and a 95% bootstrap interval over problems."""
    keys = per[0].keys()
    tot = {k: sum(p[k] for p in per) for k in keys}
    est = fn(tot)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n):
        idx = rng.integers(0, len(per), len(per))
        reps.append(fn({k: sum(per[i][k] for i in idx) for k in keys}))
    reps = np.array(reps)
    return est, np.nanpercentile(reps, 2.5, axis=0), np.nanpercentile(reps, 97.5, axis=0)


def _div(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.maximum(b, 1e-300), np.nan)


def _ci(t):
    est, lo, hi = t
    return {"est": np.round(est, 4).tolist(), "lo": np.round(lo, 4).tolist(), "hi": np.round(hi, 4).tolist()}


def copy_stats(trs, edges=EDGES, k=K, n_boot=B):
    """Copy statistics pooled over problems; loop axis: 0 = outside loops, 1 = inside, plus 'all'."""
    if not trs:
        return None
    per = [copy_counts(t, edges, k) for t in trs]
    out = {"edges": list(edges), "problems": len(trs), "tokens": int(sum(p["n"].sum() for p in per))}

    def hit(c, lp):
        n = c["n"].sum(0) if lp is None else c["n"][lp]
        return _div(n[:, 1:].sum(-1), n.sum(-1))

    def glen(c, lp):
        n = (c["n"].sum(0) if lp is None else c["n"][lp]).sum(0)
        return _div(n[1:], n[1:].sum())

    def surv(c, lp):
        n = c["n"].sum(0) if lp is None else c["n"][lp]
        s = c["s"].sum(0) if lp is None else c["s"][lp]
        return _div(s, n[..., None])  # [bin, g, k]

    def surv_g(c, lp):
        n = (c["n"].sum(0) if lp is None else c["n"][lp]).sum(0)
        s = (c["s"].sum(0) if lp is None else c["s"][lp]).sum(0)
        return _div(s, n[:, None])  # [g, k]

    def loop_share(c):
        return _div(c["n"][1].sum(), c["n"].sum())

    for name, lp in (("all", None), ("no_loop", 0), ("loop", 1)):
        out[name] = {"hit_by_bin": _ci(boot(per, lambda c: hit(c, lp), n_boot)),
                     "match_len_dist": _ci(boot(per, lambda c: glen(c, lp), n_boot)),
                     "surv_by_g": _ci(boot(per, lambda c: surv_g(c, lp), n_boot)),
                     "surv_by_bin_g": _ci(boot(per, lambda c: surv(c, lp), n_boot // 4))}
    out["loop_share"] = _ci(boot(per, loop_share, n_boot))
    return out


def drafter_stats(trs, key, edges=EDGES, k=K, n_boot=B):
    per = [drafter_counts(t, key, edges, k) for t in trs if key in t["draft"]]
    if not per:
        return None

    def alpha(c):
        return _div(c["right"], c["atrisk"])  # [bin, k]

    def alpha_all(c):
        return _div(c["right"].sum(0), c["atrisk"].sum(0))

    def copy_given(c):
        t = c["agree"].sum(0)
        return np.array([_div(t[1, 1], t[1].sum()), _div(t[0, 1], t[0].sum()), _div(t[1].sum(), t.sum())])

    return {"name": key[0], "W": key[1], "problems": len(per),
            "alpha_by_bin": _ci(boot(per, alpha, n_boot)), "alpha": _ci(boot(per, alpha_all, n_boot)),
            "copy_right_given_agree_disagree_and_agree_rate": _ci(boot(per, copy_given, n_boot))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="", help="restrict to this split")
    a = ap.parse_args()
    trs = [t for t in load_dir(a.dir) if not a.split or t["split"] == a.split]
    res = {"copy": {kind: copy_stats([t for t in trs if t["kind"] == kind]) for kind in ("math", "code")}}
    res["copy"]["all"] = copy_stats(trs)
    keys = sorted({k for t in trs for k in t["draft"]})
    res["drafter"] = {f"{n}_w{w}": drafter_stats(trs, (n, w)) for n, w in keys}
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
