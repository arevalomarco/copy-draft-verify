"""Upper estimate of what any cycle-start policy can gain over a fixed setting, from the gain identity.

  uv run --python 3.11 --with numpy python model/upper.py --traces experiments/results/cap/traces \
      --cost experiments/results/eval2/cost_h100_node2904.json --dev h100 --tag h100_node2904 \
      --tables model/out/policy/policy_h100.json,model/out/policy/policy_h100_mg_gate.json

Model (A): cycle starts s drawn i.i.d. from the law the reference fixed action a0 visits on the tuning traces,
whatever the policy does. For a policy pi with rate lambda(pi), and Delta(s) = max_a [x - rho0 k] - [x_a0 - rho0 k_a0]
at rho0 = rate(a0),
    lambda*/rho0 - 1  <=  E[Delta] / (rho0 E[min_a k])                                    (upper)
    rho(pi0)/rho0 - 1  =  E[Delta] / (rho0 E[k_pi0]),  pi0 = the argmax at rho0           (first order)
Two versions of x, k: per state with the realized one-cycle outcome of every action (perfect information: any
observation-measurable policy does no better), and cell means on (L, g, acc) bins (policies measurable on the
deployed table's cells; in-sample maxima over noisy means bias it up). The drafter backlog enters by
potential-based shaping (compile.state_outcomes, caught_up): every action is priced with the drafter caught up
and copy-only pays the catch-up of the tokens it commits; this keeps the optimal policy and its rate up to chunk rounding and the end-of-run backlog.
(A) fails where the state law depends on past actions (running acceptance, the backlog, position in a repetition):
so this is an upper estimate under stated assumptions, not a bound on the deployed decoder.

Reported beside it: the deployed tables replayed on the same traces (in sample: a lower estimate of the in-sample
optimum), and choosing the better of the best copy-only and best three-level setting per problem, which a policy
reading longer history (e.g. recognizing the task) could approach.
"""

import argparse
import json
import os

import compile as CP
import numpy as np
import policy as PL
import replay as R
from costmodel import Cost
from data import load_dir
from prelim import OUT, write_section


def gain_identity(X, K, i0, cells):
    """X, K: [n, actions] tokens and shaped ms per visited start; i0: the reference action's column."""
    rho0 = X[:, i0].sum() / K[:, i0].sum()
    out = {"rho0_tok_per_ms": float(rho0), "states": int(len(X))}
    for name, (Xs, Ks, w) in {"per_state": (X, K, np.ones(len(X))), "cells": cell_means(X, K, cells)}.items():
        v = Xs - rho0 * Ks
        delta = v.max(1) - v[:, i0]
        k_arg = Ks[np.arange(len(Ks)), v.argmax(1)]
        out[name] = {"E_delta": float(np.average(delta, weights=w)),
                     "upper": float(np.average(delta, weights=w) / (rho0 * np.average(Ks.min(1), weights=w))),
                     "first_order": float(np.average(delta, weights=w) / (rho0 * np.average(k_arg, weights=w)))}
    return out


def cell_means(X, K, cells):
    keys = sorted(set(cells))
    idx = {c: i for i, c in enumerate(keys)}
    j = np.array([idx[c] for c in cells])
    n = np.bincount(j, minlength=len(keys)).astype(float)
    Xm = np.stack([np.bincount(j, X[:, a], len(keys)) for a in range(X.shape[1])], 1) / n[:, None]
    Km = np.stack([np.bincount(j, K[:, a], len(keys)) for a in range(K.shape[1])], 1) / n[:, None]
    return Xm, Km, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--cost", required=True)
    ap.add_argument("--calibration", default="")
    ap.add_argument("--mode", default="table")
    ap.add_argument("--dev", required=True, help="h100 or m3pro (sets the catch-up)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tables", default="", help="comma-separated tuning-fitted policy files to replay in sample")
    ap.add_argument("--stride", type=int, default=4, help="use every stride-th visited cycle start")
    a = ap.parse_args()
    CP.CATCHUP = CP.catchup_for(a.dev)
    off = json.load(open(a.calibration))["offsets_ms"] if a.calibration else 0.0
    cm = Cost(a.cost, mode=a.mode, host_offset=off)
    trs = sorted([t for t in load_dir(a.traces) if t["split"] == "tuning"], key=lambda t: t["id"])
    keys = sorted(k for k in set.intersection(*[set(t["draft"]) for t in trs]) if k in cm._d)  # drafters the grid prices
    log = {}
    bc, bt, gfix = CP.best_fixed(trs, cm, keys, log)
    sp = {x: PL.speeds(trs, R.fixed(x), cm, catchup=CP.CATCHUP) for x in (bc, bt)}
    best = max((bc, bt), key=lambda x: PL.geomean([s["speedup"] for s in sp[x]]))
    top = sorted(log["drafter_score"], key=log["drafter_score"].get, reverse=True)[:2]
    fams = [None] + [k for k in keys if f"{k[0]}_w{k[1]}" in top]  # None: copy-only policies (no drafter, no backlog)
    probe = PL.TablePolicy(CP.spec_of([[[[0, 0, 0]] * (len(CP.ACC_EDGES) + 1)] * (len(CP.G_EDGES) + 1)] * (len(CP.L_EDGES) + 1),
                                      "", None, "", ""))
    rep = {"traces": a.traces, "cost": a.cost, "calibration": a.calibration, "stride": a.stride, "problems": len(trs),
           "best_copy": str(bc), "best_three": str(bt), "best_fixed": str(best), "families": {}}
    runs, pooled = {}, {}

    def visited(a0):
        if a0 not in runs:
            runs[a0] = [R.replay(t, R.fixed(a0), catchup=CP.CATCHUP) for t in trs]
            pooled[a0] = sum(sum(r.acc) for r in runs[a0]) / sum(float(R.price(r, cm).sum()) for r in runs[a0])
        return runs[a0]

    for a0 in (bc, bt):
        visited(a0)
    rho_best = max(pooled.values())
    for k in fams:
        acts = [R.Action(m=m) for m in CP.COPY_M] + ([R.Action(m=m, passes=p, cap=c, drafter=k)
                                                      for m in CP.GRID_M for p in CP.GRID_P for c in CP.GRID_T] if k else [])
        # a copy-only reference in a drafter family would pay, under shaping, catch-up it never pays for real (its
        # shaped rate is below its real one), so its estimate does not cover pure copy-only policies: only the
        # family's best three-level setting serves as its reference; copy-only policies are the copy-only family's
        refs = [max((x for x in gfix if x.drafter == k and x in acts), key=gfix.get)] if k else [bc]
        fam = {"references": {}}
        for a0 in refs:
            Xs, Ks, cells = [], [], []
            for t, run in zip(trs, visited(a0)):
                states, acc, ms = CP.state_outcomes(t, run, cm, acts, a.stride, caught_up=True)
                Xs.append(acc)
                Ks.append(ms)
                cells += [probe.cell(st) for st in states]
            g = gain_identity(np.concatenate(Xs), np.concatenate(Ks), acts.index(a0), cells)
            g["shaped_rate_over_real"] = g["rho0_tok_per_ms"] / pooled[a0]
            for name in ("per_state", "cells"):  # the rate bound in real terms, over the best fixed setting's pooled rate
                g[name]["upper_over_best_fixed"] = pooled[a0] * (1 + g[name]["upper"]) / rho_best - 1
            fam["references"][str(a0)] = g
        fam["upper_over_best_fixed"] = {name: g[name]["upper_over_best_fixed"] for name in ("per_state", "cells")}
        rep["families"]["copy_only" if k is None else f"{k[0]}_w{k[1]}"] = fam
    # a policy uses copy-only actions and at most one drafter family: the union's bound is the largest family bound
    tight = {name: max(f["upper_over_best_fixed"][name] for f in rep["families"].values()) for name in ("per_state", "cells")}
    rep["upper_over_best_fixed"] = tight
    # self-check: the classes contain every fixed setting, so neither estimate may fall below 0 (the best fixed setting)
    assert min(tight.values()) >= 0, tight
    sel = [{"id": x["id"], "speedup": max(x["speedup"], y["speedup"])} for x, y in zip(sp[bc], sp[bt])]
    rep["per_problem_choice"] = PL.ratio_ci(sel, sp[best])
    rep["tables"] = {}
    for f in [x for x in a.tables.split(",") if x]:
        spec = json.load(open(f))
        rep["tables"][spec["id"]] = PL.ratio_ci(PL.speeds(trs, PL.TablePolicy(spec), cm, catchup=CP.CATCHUP), sp[best])
    json.dump(rep, open(os.path.join(OUT, f"upper_{a.tag}.json"), "w"), indent=1)

    def fmt(c):
        return f"{c['geomean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] ({c['ahead']}/{c['n']})"

    md = [f"Tuning traces {a.traces} ({len(trs)}), cost {a.cost}" + (f" + offsets {a.calibration}" if a.calibration else "")
          + f". Best fixed (geomean rule): {best}; best copy {bc}, best three-level {bt}. Every {a.stride}th visited cycle start.",
          "", "Gain identity under model (A) (i.i.d. starts with the reference's law; backlog by shaping); percent over the reference's "
          "shaped rate, and the implied rate (the reference's real pooled rate x (1 + upper)) over the best fixed setting's:", "",
          "| reference | drafter family | starts | shaped / real rate | first order, per state / cells | upper, per state / cells | upper over best fixed, per state / cells |",
          "|---|---|---|---|---|---|---|"]
    for fam, v in rep["families"].items():
        for r0, g in v["references"].items():
            md.append(f"| {r0} | {fam} | {g['states']} | {g['shaped_rate_over_real']:.3f} | {100 * g['per_state']['first_order']:.1f}% / "
                      f"{100 * g['cells']['first_order']:.1f}% | {100 * g['per_state']['upper']:.1f}% / {100 * g['cells']['upper']:.1f}% | "
                      f"{100 * g['per_state']['upper_over_best_fixed']:.1f}% / {100 * g['cells']['upper_over_best_fixed']:.1f}% |")
    md += ["", "Per family: " + "; ".join(f"{fam} {100 * v['upper_over_best_fixed']['per_state']:.1f}% / "
                                                         f"{100 * v['upper_over_best_fixed']['cells']:.1f}%" for fam, v in rep["families"].items()) + "."]
    md += ["", f"Upper estimate over the best fixed setting (largest family): perfect information per state "
           f"{100 * tight['per_state']:.1f}%, policies on the (L, g, acc) cells {100 * tight['cells']:.1f}%.",
           f"Choosing best copy or best three-level per problem (tuning replay, geomean): {fmt(rep['per_problem_choice'])}."]
    md += [f"Deployed table {k}, in sample over best fixed: {fmt(c)}." for k, c in rep["tables"].items()]
    write_section(f"upper_{a.tag}", md, f"Upper estimate of adaptive gain, {a.tag}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
