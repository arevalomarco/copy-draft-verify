"""Compile the threshold policy to a decoder table (docs/FORMATS.md section 4) from one device's tuning traces.

  uv run --python 3.11 --with numpy python model/compile.py --traces mlx/out/superrun/traces \
      --cost mlx/out/superrun/cost_m3pro.json --dev m3pro --mode table_ceil

Writes model/out/policy/policy_<dev>.json (the adaptive table), fixed_<dev>.json (best fixed copy-only and
best fixed three-level setting on tuning, each a one-cell table), report_<dev>.json and a section of the
local notes file model/out/prelim/prelim.md: predicted held-out comparison (if held-out traces exist),
tuning-halves stability.

Fit: Dinkelbach on the cell table. Replay tuning under the current table; at every visited cycle start run each
action for one cycle (policy._all_actions); per cell (L bin, g bin, acc bin) mean tokens and ms per action,
shrunk toward the cell's (L, g) and then (g) means; lambda per L bin = the current table's tokens / ms in that
bin; per (L bin, acc bin) choose actions maximizing visits x (tokens - lambda ms) subject to n_copy
nondecreasing in g (survival rises with match length); repeat. Coarse bins, shrinkage and the monotone
constraint guard against a table that wins only in replay.
"""

import argparse
import json
import os
import time

import numpy as np
import policy as PL
import replay as R
from costmodel import Cost
from data import load_dir, split_of
from prelim import write_section

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out", "policy")
L_EDGES = [2048, 4096, 8192, 16384]
G_EDGES = [1, 2, 3, 4, 6, 8, 12, 16]
ACC_EDGES = [0.3, 0.5, 0.7]
COPY_M = (1, 2, 3, 7, 15)
GRID_M, GRID_P, GRID_T = (0, 1, 3, 7), (1, 2, 3), (3, 7, 15)
N0 = 100.0  # pseudo-cycles of shrinkage toward the parent cell
SCHED_MIN_GAIN = 0.001  # a schedule switch must gain this much on tuning, or the bin keeps the fixed setting
CATCHUP = 0  # drafter catch-up chunk (rows) after copy-only cycles; set from --dev in main


def catchup_for(dev):
    """Catch-up rows per drafter pass: the H100 decoder's chunk; MLX's first pass takes the whole backlog (0)."""
    return R.H100_CATCHUP if dev.startswith("h100") else 0


def spec_of(table, dev, drafter, ident, fitted_on):
    return {"id": ident, "device": dev, "drafter": drafter[0] if drafter else None, "W": drafter[1] if drafter else None,
            "fitted_on": fitted_on, "L_edges": L_EDGES, "g_edges": G_EDGES, "acc_edges": ACC_EDGES, "table": table}


def one_cell(act):
    t = act.cap if act.passes else act.m
    return [[[[act.m, act.passes, t]]]]


def fixed_spec(act, dev, ident):
    s = spec_of(one_cell(act), dev, act.drafter, ident, "tuning")
    s.update({"L_edges": [], "g_edges": [], "acc_edges": []})
    return s


def lam_by_L(trs, runs, cost):
    tok, ms = np.zeros(len(L_EDGES) + 1), np.zeros(len(L_EDGES) + 1)
    for run in runs:
        b = np.searchsorted(L_EDGES, run.pos, side="right")
        np.add.at(tok, b, run.acc)
        np.add.at(ms, b, R.price(run, cost))
    lam = np.where(ms > 0, tok / np.maximum(ms, 1e-9), np.nan)
    for k in range(len(lam)):
        if np.isnan(lam[k]):
            lam[k] = lam[k - 1] if k else np.nanmean(lam)
    return lam


def catchup_ms_per_row(cost, drafter, L):
    """Drafter ms per row of backlog: H100 catches up in passes of CATCHUP rows, MLX in the first pass's slope."""
    k0, k1 = (0, CATCHUP) if CATCHUP else (8, 72)
    return (cost.d(drafter[0], drafter[1], k1, L) - (cost.d(drafter[0], drafter[1], k0, L) if k0 else 0)
            + cost.overhead("sample", k1) - (cost.overhead("sample", k0) if k0 else 0)) / (k1 - k0)


def state_outcomes(t, run, cost, actions, stride=1, caught_up=False):
    """One cycle under every action from each visited cycle start (every `stride`-th) of `run`: (states, tokens
    [n, actions], ms [n, actions]). A copy-only action leaves the drafter behind; when drafter actions are on
    offer it is charged the catch-up its backlog (lag + tokens it commits) will cost the next drafter cycle, which
    would otherwise pay it for it. caught_up: price every action as if the drafter had no backlog at the start
    (copy-only then pays only for its own tokens): potential-based shaping with Phi = the backlog's catch-up."""
    copy_only = np.array([a.passes == 0 for a in actions])
    drafter = next((a.drafter for a in actions if a.passes), None)
    lk = R.Lookup(t["prompt"] + t["tokens"], len(t["prompt"]))
    fake = R.Run(t["id"], t["kind"], len(t["prompt"]), len(t["tokens"]))
    states, lag = [], []
    for st, dv in list(zip(run.states, run.dvalid))[::stride]:
        dv = None if caught_up else dv
        PL._all_actions(t, lk, st.L, actions, fake, dvalid=dv, catchup=CATCHUP)
        states.append(st)
        lag.append(0 if caught_up else max(0, st.L - 2 - dv))
    ms = R.price(fake, cost).reshape(-1, len(actions))
    acc = np.asarray(fake.acc, dtype=float).reshape(-1, len(actions))
    if drafter is not None and copy_only.any():
        per_row = catchup_ms_per_row(cost, drafter, np.array([st.L for st in states], dtype=float))
        ms[:, copy_only] += (np.array(lag)[:, None] + acc[:, copy_only]) * per_row[:, None]
    return states, acc, ms


def cell_sums(trs, runs, cost, actions, cellf, stride=1):
    """Per cell: (visits, summed tokens per action, summed ms per action) over visited cycle starts (state_outcomes)."""
    sums = {}
    for t, run in zip(trs, runs):
        states, acc, ms = state_outcomes(t, run, cost, actions, stride)
        for st, x, y in zip(states, acc, ms):
            c = cellf(st)
            n, X, C = sums.get(c, (0, 0.0, 0.0))
            sums[c] = (n + 1, X + x, C + y)
    return sums


def shrunk(sums, na, n0=None):
    """Cell means shrunk toward (L, g) then (g) means; returns {cell: (visits, X, C)} for every cell."""
    def pool(keyf):
        out = {}
        for c, (n, X, C) in sums.items():
            k = keyf(c)
            m, x, y = out.get(k, (0, 0.0, 0.0))
            out[k] = (m + n, x + X, y + C)
        return out
    n0 = N0 if n0 is None else n0
    g_pool, lg_pool = pool(lambda c: c[1]), pool(lambda c: c[:2])
    allx = sum(v[1] for v in sums.values()) / max(1, sum(v[0] for v in sums.values()))
    allc = sum(v[2] for v in sums.values()) / max(1, sum(v[0] for v in sums.values()))
    res = {}
    for lb in range(len(L_EDGES) + 1):
        for gb in range(len(G_EDGES) + 1):
            n, X, C = g_pool.get(gb, (0, np.zeros(na), np.zeros(na)))
            gx, gc = (X + n0 * allx) / (n + n0), (C + n0 * allc) / (n + n0)
            n, X, C = lg_pool.get((lb, gb), (0, np.zeros(na), np.zeros(na)))
            lx, lc = (X + n0 * gx) / (n + n0), (C + n0 * gc) / (n + n0)
            for ab in range(len(ACC_EDGES) + 1):
                n, X, C = sums.get((lb, gb, ab), (0, np.zeros(na), np.zeros(na)))
                res[(lb, gb, ab)] = (n, (X + n0 * lx) / (n + n0), (C + n0 * lc) / (n + n0))
    return res


def choose(cells, actions, lam, monotone=True):
    """Table of actions: per (L bin, acc bin), maximize sum over g bins of max(visits, 1) x (X - lam C) with n_copy
    nondecreasing in g over g >= 1 (dynamic program over n_copy levels); g bin 0 (no match) is free."""
    nl, ng, nA = len(L_EDGES) + 1, len(G_EDGES) + 1, len(ACC_EDGES) + 1
    levels = sorted({a.m for a in actions})
    lvl = np.array([levels.index(a.m) for a in actions])
    table = [[[None] * nA for _ in range(ng)] for _ in range(nl)]
    for lb in range(nl):
        for ab in range(nA):
            _, X0, C0 = cells[(lb, 0, ab)]
            table[lb][0][ab] = actions[int(np.argmax(X0 - lam[lb] * C0))]
            bests, args = [], []
            prev = np.zeros(len(levels))
            for gb in range(1, ng):
                n, X, C = cells[(lb, gb, ab)]
                if not monotone:
                    table[lb][gb][ab] = actions[int(np.argmax(X - lam[lb] * C))]
                    continue
                val = max(n, 1) * (X - lam[lb] * C)
                per = np.full(len(levels), -np.inf)
                pa = np.zeros(len(levels), dtype=int)
                for i, v in enumerate(val):
                    if v > per[lvl[i]]:
                        per[lvl[i]], pa[lvl[i]] = v, i
                prev = per + np.maximum.accumulate(prev)
                bests.append(prev)
                args.append(pa)
            if not monotone:
                continue
            ell = int(np.argmax(bests[-1]))
            for gb in range(ng - 1, 0, -1):
                table[lb][gb][ab] = actions[int(args[gb - 1][ell])]
                if gb > 1:
                    ell = int(np.argmax(bests[gb - 2][:ell + 1]))
    return table


def as_table(table):
    return [[[[a.m, a.passes, a.cap if a.passes else a.m] for a in row] for row in lb] for lb in table]


def fit_table(trs, cost, actions, start, iters=3, stride=1, log=None, n0=None, monotone=True):
    """Dinkelbach iteration on visited states; returns the iterate with the best tuning rate (the start included)."""
    drafter = next((a.drafter for a in actions if a.passes), None)
    spec = dict(spec_of(one_cell(start), "", drafter, "", "tuning"), L_edges=[], g_edges=[], acc_edges=[])
    pol = PL.TablePolicy(spec)
    best = None
    for it in range(iters + 1):
        runs = [R.replay(t, pol, catchup=CATCHUP) for t in trs]
        sp = PL.geomean([R.summary(r, cost)["speedup"] for r in runs])
        if best is None or sp > best[0]:
            best = (sp, spec, pol)
        if it == iters:
            break
        lam = lam_by_L(trs, runs, cost)
        if log is not None:
            log.append({"iter": it, "geomean_speedup": sp, "lambda_by_L": lam.round(5).tolist()})
        probe = PL.TablePolicy(spec_of([[[[0, 0, 0]] * (len(ACC_EDGES) + 1)] * (len(G_EDGES) + 1)] * (len(L_EDGES) + 1), "", drafter, "", ""))
        cells = shrunk(cell_sums(trs, runs, cost, actions, probe.cell, stride), len(actions), n0)
        spec = spec_of(as_table(choose(cells, actions, lam, monotone)), "", drafter, "", "tuning")
        pol = PL.TablePolicy(spec)
    if log is not None:
        log.append({"iter": iters, "geomean_speedup": sp, "returned_geomean_speedup": best[0]})
    return best[1], best[2]


def L_rates(trs, pol, cost):
    """Pooled tokens / ms per L bin."""
    tok, ms = np.zeros(len(L_EDGES) + 1), np.zeros(len(L_EDGES) + 1)
    for t in trs:
        run = R.replay(t, pol, catchup=CATCHUP)
        b = np.searchsorted(L_EDGES, run.pos, side="right")
        np.add.at(tok, b, run.acc)
        np.add.at(ms, b, R.price(run, cost))
    return np.where(ms > 0, tok / np.maximum(ms, 1e-9), 0.0)


def host_offset(trs, cost):
    """Per-pass host offset (ms) of the traces' node against the grid's: median of t_plain - plain(L) per trace,
    then the median over traces, separately per node. An approximation: it assumes the nodes differ by a constant
    per pass, the same for verify and drafter passes."""
    by = {}
    for t in trs:
        if "t_plain" not in t:
            continue
        L = np.arange(len(t["prompt"]), len(t["prompt"]) + len(t["t_plain"]), dtype=float)
        by.setdefault(t.get("node"), []).append(float(np.median(np.asarray(t["t_plain"], dtype=float) * 1e3 - cost.plain(L))))
    return {k: float(np.median(v)) for k, v in by.items()}


def schedule(trs, cost, actions, start, top=6):
    """L-only schedule. Each bin's best fixed action by its own pooled rate gives the matrix (that action's rate in
    every bin). The schedule itself is one coordinate sweep over bins from `start`, each bin trying its `top` best
    actions, scored by replaying the whole schedule: a switch from copy-only to drafter actions pays the drafter's
    catch-up on the bin's backlog, which per-bin rates do not see."""
    rates = {a: L_rates(trs, R.fixed(a), cost) for a in actions}
    nl = len(L_EDGES) + 1
    best = []
    for k in range(nl):  # a bin no tuning trace reaches keeps the previous bin's choice
        b = max(actions, key=lambda a, k=k: rates[a][k])
        best.append(b if rates[b][k] > 0 or not best else best[-1])
    matrix = [[float(rates[best[i]][k]) for k in range(nl)] for i in range(nl)]

    def pol(sched):
        t = [[[sched[lb]] * (len(ACC_EDGES) + 1) for _ in range(len(G_EDGES) + 1)] for lb in range(nl)]
        return PL.TablePolicy(spec_of(as_table(t), "", next(a.drafter for a in actions if a.passes), "", ""))

    def score(sched):
        return PL.geomean([x["speedup"] for x in PL.speeds(trs, pol(sched), cost, catchup=CATCHUP)])

    sched = [start] * nl
    cur = score(sched)
    for k in range(nl):
        if not any(rates[a][k] for a in actions):
            continue
        for a in sorted(actions, key=lambda a: -rates[a][k])[:top]:
            if a == sched[k]:
                continue
            trial = sched[:k] + [a] + sched[k + 1:]
            sc = score(trial)
            if sc > cur * (1 + SCHED_MIN_GAIN):
                sched, cur = trial, sc
    return as_table([[[sched[lb]] * (len(ACC_EDGES) + 1) for _ in range(len(G_EDGES) + 1)] for lb in range(nl)]), sched, best, matrix


def by_L(trs, pol, cost):
    """Pooled speedup over plain per L bin (cycle start context)."""
    pl, ms = np.zeros(len(L_EDGES) + 1), np.zeros(len(L_EDGES) + 1)
    for t in trs:
        run = R.replay(t, pol, catchup=CATCHUP)
        b = np.searchsorted(L_EDGES, run.pos, side="right")
        np.add.at(ms, b, R.price(run, cost))
        Ls = np.arange(run.P, run.P + run.N)
        np.add.at(pl, np.searchsorted(L_EDGES, Ls, side="right"), cost.plain(Ls.astype(float)))
    return [float(p / m) if m else None for p, m in zip(pl, ms)]


def best_fixed(tune, cm, keys, log):
    copy_acts = [R.Action(m=m) for m in COPY_M]
    s1 = copy_acts + [R.Action(m=m, passes=2, cap=7, drafter=k) for k in keys for m in (1, 3, 7)]
    g1 = {a: PL.geomean([s["speedup"] for s in PL.speeds(tune, R.fixed(a), cm, catchup=CATCHUP)]) for a in s1}
    score = {k: max(g1[a] for a in g1 if a.drafter == k) for k in keys}
    top = sorted(keys, key=score.get, reverse=True)[:2]
    grid = [R.Action(m=m, passes=p, cap=c, drafter=d) for d in top for m in GRID_M for p in GRID_P for c in GRID_T]
    g2 = {a: PL.geomean([s["speedup"] for s in PL.speeds(tune, R.fixed(a), cm, catchup=CATCHUP)]) for a in grid}
    g = {**g1, **g2}
    log["drafter_score"] = {f"{k[0]}_w{k[1]}": v for k, v in score.items()}
    log["top_fixed"] = [(str(a), v) for a, v in sorted(g.items(), key=lambda x: -x[1])[:8]]
    return max(copy_acts, key=g.get), max((a for a in g if a.passes), key=g.get), g


def safe_table(spec, pa, pb, fallback):
    """Conservative variant: a cell keeps the full fit's action only if both tuning halves chose it too;
    otherwise the best fixed setting."""
    fb = [fallback.m, fallback.passes, fallback.cap if fallback.passes else fallback.m]
    out = []
    for lb, L in enumerate(spec["table"]):
        out.append([[c if c == pa.spec["table"][lb][gb][ab] == pb.spec["table"][lb][gb][ab] else fb
                     for ab, c in enumerate(row)] for gb, row in enumerate(L)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--cost", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--mode", default="table", help="cost mode: table (linear in r) or table_ceil (row buckets)")
    ap.add_argument("--drafter", default="", help="force the three-level drafter, e.g. L10 or L10:1024 (default: best fixed)")
    ap.add_argument("--stride", type=int, default=1, help="use every stride-th visited cycle start in the fit")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--catchup", type=int, default=-1, help="drafter catch-up rows per pass (H100: the decoder's "
                    "max drafter rows, 2 + the largest n_copy; MLX: 0 = one pass); default by --dev")
    ap.add_argument("--variants", default="table,copy,safe,schedule,ctl",
                    help="policy files to write: table (full threshold table), copy (copy-only actions), safe (cells "
                    "both tuning halves agree on), schedule (best fixed per L bin), ctl (one cell = best fixed)")
    ap.add_argument("--node", default="", help="node the policy will run on; if it differs from the cost grid's, every pass "
                    "gets that node's host offset, estimated from its traces' t_plain against the grid's plain(L)")
    ap.add_argument("--host-offset", default="", help="per-pass host offset in ms (overrides the estimate when --node is unset)")
    ap.add_argument("--calibration", default="", help="calibration_<node>.json from calibrate.py: per-kind offsets measured "
                    "on the node the policy runs on (overrides --node)")
    ap.add_argument("--three-only", action="store_true", help="the full table offers drafter actions only (no copy-only cells)")
    a = ap.parse_args()
    want = set(a.variants.split(","))
    global CATCHUP
    CATCHUP = a.catchup if a.catchup >= 0 else catchup_for(a.dev)
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    trs = load_dir(a.traces)
    tune = sorted([t for t in trs if t["split"] == "tuning"], key=lambda t: t["id"])
    held = [t for t in trs if t["split"] == "heldout"]
    offs = host_offset(tune, Cost(a.cost, mode=a.mode))
    grid_node = json.load(open(a.cost)).get("node")
    if a.calibration:
        off = json.load(open(a.calibration))["offsets_ms"]
    else:
        off = offs.get(a.node, 0.0) if a.node and a.node != grid_node else (float(a.host_offset) if a.host_offset else 0.0)
    cm = Cost(a.cost, mode=a.mode, host_offset=off)
    keys = sorted(set.intersection(*[set(t["draft"]) for t in tune]))
    if a.drafter:
        name, _, w = a.drafter.partition(":")
        keys = [k for k in keys if k[0] == name and (not w or k[1] == int(w))]
    rep = {"traces": a.traces, "cost": a.cost, "mode": a.mode, "catchup": CATCHUP, "host_offset_by_node": offs,
           "host_offset_applied": off, "grid_node": grid_node, "node": a.node or grid_node,
           "tuning_ids": [t["id"] for t in tune], "heldout_ids": [t["id"] for t in held]}
    best_copy, best_three, grid = best_fixed(tune, cm, keys, rep)
    sp_c, sp_t = (PL.geomean([x["speedup"] for x in PL.speeds(tune, R.fixed(x), cm, catchup=CATCHUP)]) for x in (best_copy, best_three))
    best = best_copy if sp_c > sp_t else best_three  # the fixed arm every policy is compared with
    copy_acts = [R.Action(m=m) for m in COPY_M]
    acts = copy_acts + [R.Action(m=m, passes=p, cap=c, drafter=best_three.drafter) for m in GRID_M for p in GRID_P for c in GRID_T]
    rep["fit_log"] = []
    tab_acts = acts[len(copy_acts):] if a.three_only else acts
    spec, _ = fit_table(tune, cm, tab_acts, best, a.iters, a.stride, rep["fit_log"])
    cspec = fit_table(tune, cm, copy_acts, best_copy, a.iters, a.stride)[0] if "copy" in want else None
    half_a, half_b = tune[0::2], tune[1::2]
    halves = len(half_a) >= 2 and len(half_b) >= 2
    stab, sched, best_sched, matrix = schedule(tune, cm, acts, best, top=6 if "schedule" in want else 0)
    rep["schedule"] = {"schedule": [str(x) for x in sched], "best_per_L_bin": [str(x) for x in best_sched],
                       "rate_matrix_row_bin_best_in_col_bin": matrix}
    specs = {"": spec, "_copy": cspec, "_schedule": spec_of(stab, a.dev, best_three.drafter, "", "tuning"),
             "_ctl": spec_of(one_cell(best), a.dev, best_three.drafter, "", "tuning")}
    specs["_ctl"].update({"L_edges": [], "g_edges": [], "acc_edges": []})
    if halves and "safe" in want:
        sa, pa = fit_table(half_a, cm, tab_acts, best, 2, max(a.stride, 2))
        sb, pb = fit_table(half_b, cm, tab_acts, best, 2, max(a.stride, 2))
        specs["_safe"] = dict(spec, table=safe_table(spec, pa, pb, best))
    names = {"": "table", "_copy": "copy", "_safe": "safe", "_schedule": "schedule", "_ctl": "ctl"}
    specs = {k: v for k, v in specs.items() if names[k] in want}
    pols = {}
    for suf, sp in specs.items():
        sp.update({"id": f"thr{suf}_{a.dev}", "device": a.dev})
        if suf == "_copy":
            sp.update({"drafter": None, "W": None})
        path = os.path.join(a.out, f"policy_{a.dev}{suf}.json")
        json.dump(sp, open(path, "w"))
        pols[f"policy{suf}"] = PL.TablePolicy(json.load(open(path)))  # exactly what the decoders read
    fx = {"copy": fixed_spec(best_copy, a.dev, f"fixed_copy_{a.dev}"), "three": fixed_spec(best_three, a.dev, f"fixed_three_{a.dev}")}
    json.dump(fx, open(os.path.join(a.out, f"fixed_{a.dev}.json"), "w"), indent=1)
    rep["written_s"] = time.time() - t0

    fixed_three, fixed_copy, fixed_best = R.fixed(best_three), R.fixed(best_copy), R.fixed(best)
    if halves and "safe" not in want:
        sa, pa = fit_table(half_a, cm, tab_acts, best, 2, max(a.stride, 2))
        sb, pb = fit_table(half_b, cm, tab_acts, best, 2, max(a.stride, 2))
    if halves and "policy" in pols:
        visits = same = 0
        for t in tune:
            for st in R.replay(t, pols["policy"], catchup=CATCHUP).states:
                visits += 1
                same += pa(st) == pb(st)
        rep["halves"] = {"action_agreement_visit_weighted": same / visits,
                         "A_on_B_vs_fixed": PL.ratio_ci(PL.speeds(half_b, pa, cm, catchup=CATCHUP), PL.speeds(half_b, fixed_best, cm, catchup=CATCHUP)),
                         "B_on_A_vs_fixed": PL.ratio_ci(PL.speeds(half_a, pb, cm, catchup=CATCHUP), PL.speeds(half_a, fixed_best, cm, catchup=CATCHUP))}
    if halves:  # out-of-sample prediction for every tuning problem: fit on the other half, replay on its own
        cross = {"table": [(half_b, pa), (half_a, pb)]}
        if "schedule" in want:
            sch = {h: PL.TablePolicy(spec_of(schedule(sel, cm, acts, best)[0], a.dev, best_three.drafter, "", "")) for h, sel in (("a", half_a), ("b", half_b))}
            cross["schedule"] = [(half_b, sch["a"]), (half_a, sch["b"])]
        s_fix = {t["id"]: x for t, x in zip(tune, PL.speeds(tune, fixed_best, cm, catchup=CATCHUP))}
        rep["crossfit_vs_fixed"] = {}
        for k, parts in cross.items():
            sa_ = [x for sel, pol in parts for x in PL.speeds(sel, pol, cm, catchup=CATCHUP)]
            rep["crossfit_vs_fixed"][k] = PL.ratio_ci(sa_, [s_fix[x["id"]] for x in sa_])
    every = {**pols, "fixed_best": fixed_best, "fixed_three": fixed_three, "fixed_copy": fixed_copy}
    for part, sel in (("tuning_in_sample", tune), ("heldout", held)):
        if not sel:
            continue
        sp = {k: PL.speeds(sel, p, cm, catchup=CATCHUP) for k, p in every.items()}
        rep[part] = {"speedup": {k: PL.geomean([x["speedup"] for x in v]) for k, v in sp.items()},
                     "vs_fixed_best": {k: PL.ratio_ci(v, sp["fixed_best"]) for k, v in sp.items() if k != "fixed_best"},
                     "by_L": {k: by_L(sel, p, cm) for k, p in every.items()}}
    if "crossfit_vs_fixed" in rep:
        held_ids = sorted(i for i, sp_ in split_of().items() if sp_ == "heldout")
        ins = rep["tuning_in_sample"]["vs_fixed_best"]
        pred = {"note": "ratio of each policy's speed to the best fixed arm (fixed_best), predicted by replay before the run. "
                        "No held-out traces exist before the run, so each held-out problem's prediction is the cross-fit "
                        "geomean (fit on one tuning half, replay the other); per tuning problem, the cross-fit and in-sample "
                        "ratios. The one-cell control is 1 by construction: its spread in the run is run-to-run noise.",
                "node": rep["node"], "host_offset_ms": off, "fixed_best": str(best)}
        for k, f in (("table", f"policy_{a.dev}.json"), ("schedule", f"policy_{a.dev}_schedule.json"), ("ctl", f"policy_{a.dev}_ctl.json")):
            if k not in want:
                continue
            cf = rep["crossfit_vs_fixed"].get(k, {"geomean": 1.0, "lo": 1.0, "hi": 1.0, "per_problem": {t["id"]: 1.0 for t in tune}})
            pk = "policy" + {"table": "", "schedule": "_schedule", "ctl": "_ctl"}[k]
            pred[f] = {"heldout_per_problem": {i: round(cf["geomean"], 4) for i in held_ids},
                       "heldout_geomean": cf["geomean"], "heldout_ci": [cf["lo"], cf["hi"]],
                       "tuning_crossfit_per_problem": cf["per_problem"],
                       "tuning_in_sample_per_problem": ins[pk]["per_problem"] if pk in ins else None}
        json.dump(pred, open(os.path.join(a.out, f"predicted_{a.dev}.json"), "w"), indent=1)
    rep["total_s"] = time.time() - t0
    json.dump(rep, open(os.path.join(a.out, f"report_{a.dev}.json"), "w"), indent=1, default=str)

    def fmt(c):
        return f"{c['geomean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] ({c['ahead']}/{c['n']})"

    Lb = ["<2K", "2-4K", "4-8K", "8-16K", ">=16K"]
    md = [f"Traces {a.traces} ({len(tune)} tuning, {len(held)} held-out), cost {a.cost} ({a.mode}, catch-up {CATCHUP}). "
          f"Files in {a.out}: " + ", ".join(f"policy_{a.dev}{s_}.json" for s_ in specs) + f", fixed_{a.dev}.json, report_{a.dev}.json. "
          f"Offsets {off if isinstance(off, dict) else round(off, 3)} ms per pass for node {a.node or grid_node} (grid {grid_node}; t_plain estimates "
          + ", ".join(f"{k} {v:+.3f}" for k, v in offs.items()) + "; an approximation until measured cycles land). "
          f"Predicted by replay of each table exactly as the decoders execute it. Policies written after {rep['written_s']:.0f} s, "
          f"report after {rep['total_s']:.0f} s.", "",
          f"- Best fixed on tuning: copy-only m = {best_copy.m}; three-level {best_three.drafter[0]} W {best_three.drafter[1]} "
          f"{best_three.m}:{best_three.passes}:{best_three.cap} (speedup {sp_c:.3f} vs {sp_t:.3f}); every policy below starts from and is "
          f"compared with the better one ({'copy-only' if best is best_copy else 'three-level'}). Variants: policy (full table), policy_copy (copy-only actions), "
          "policy_safe (a cell keeps the full table's action only if both tuning halves chose it, else best fixed)."]
    if "halves" in rep:
        h = rep["halves"]
        md.append(f"- Tuning halves: actions agree on {h['action_agreement_visit_weighted']:.0%} of visited cycles; table fitted on "
                  f"half A, run on half B, over best fixed: {fmt(h['A_on_B_vs_fixed'])}; B on A: {fmt(h['B_on_A_vs_fixed'])}.")
    if "crossfit_vs_fixed" in rep:
        md.append("- Cross-fit (fit on one tuning half, predict each problem of the other) over best fixed: " + "; ".join(
            f"{k} {fmt(v)}" for k, v in rep["crossfit_vs_fixed"].items()) + "; one-cell control 1 by construction. "
            "Per-problem predictions in report_<dev>.json crossfit_vs_fixed.")
    md += ["", "L-only schedule (tuning, own contexts): tokens per ms of each bin's best fixed setting (rows) in every bin "
           "(columns), each bin on its own (no catch-up from a previous bin). Schedule shipped (one sweep, whole runs replayed): " +
           ", ".join(f"copy m{x.m}" if not x.passes else f"{x.m}:{x.passes}:{x.cap}" for x in sched) + ".", "", "| best fixed of bin | setting | " + " | ".join(Lb) + " |",
           "|---|---|" + "---|" * len(Lb)]
    for i, row in enumerate(matrix):
        x = best_sched[i]
        nm_ = f"copy m{x.m}" if not x.passes else f"{x.m}:{x.passes}:{x.cap}"
        md.append(f"| {Lb[i]} | {nm_} | " + " | ".join(f"{v:.4f}" if v else "" for v in row) + " |")
    for part in ("tuning_in_sample", "heldout"):
        if part not in rep:
            continue
        md += ["", f"{part.replace('_', ' ')}: speedup over plain (geometric mean), and per problem over the best fixed arm:", "",
               "| decoder | speedup | / fixed best | " + " | ".join(Lb) + " |", "|---|---|---|" + "---|" * len(Lb)]
        for k in every:
            v = rep[part]["vs_fixed_best"].get(k)
            md.append(f"| {k} | {rep[part]['speedup'][k]:.3f} | {fmt(v) if v else '1'} | " +
                      " | ".join("" if x is None else f"{x:.3f}" for x in rep[part]["by_L"][k]) + " |")
    if os.path.abspath(a.out) == os.path.abspath(OUT):
        write_section(f"policy_{a.dev}", md, f"Compiled policy, {a.dev}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
