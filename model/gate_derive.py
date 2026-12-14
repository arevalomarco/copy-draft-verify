"""Derive the margin gate's thresholds from the one-step rate-optimal condition, without the searched ones.

  uv run --python 3.11 --with numpy python model/gate_derive.py --traces mlx/out/superrun/traces \
      --cost mlx/out/superrun/cost_m3pro.json --mode table_ceil --dev m3pro

Start from the fixed setting (the gate with no early stop). At its decision points (gate_rule.decision_points)
measure dx and dk of a second pass, and take theta(L) maximizing the summed lambda(L) dk - dx over the points it
stops at (gate_rule.corrected_theta), on a fine grid of margin quantiles, lambda = the current policy's rate by L
bin. Replay the gate at that theta and repeat until theta stops changing (a fixed-point iteration). Fit on one
tuning half, score on the other, both ways. The searched thresholds (margin_<dev>.json) are used only to compare.
"""

import argparse
import json
import os

import compile as CP
import gate_rule as GR
import margin as MG
import numpy as np
import policy as PL
import replay as R
from costmodel import Cost
from data import load_dir
from prelim import OUT, write_section

GRID_Q = np.arange(0.01, 0.61, 0.01)


def derive(trs, cm, base, key, iters):
    allm = np.concatenate([t["dmargin"][key] for t in trs]).astype(float)
    grid = sorted({float(np.quantile(allm[np.isfinite(allm)], q)) for q in GRID_Q})
    th = [-np.inf] * (len(CP.L_EDGES) + 1)
    hist = []
    for _ in range(iters):
        runs = [R.replay(t, MG.Gate(base, th, 2), catchup=CP.CATCHUP) for t in trs]
        new = GR.corrected_theta(GR.decision_points(trs, cm, base, th, CP.lam_by_L(trs, runs, cm)), grid)
        hist.append([float(x) for x in new])
        if new == th:
            break
        th = new
    return th, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--cost", required=True)
    ap.add_argument("--mode", default="table")
    ap.add_argument("--dev", required=True)
    ap.add_argument("--iters", type=int, default=6)
    a = ap.parse_args()
    CP.CATCHUP = CP.catchup_for(a.dev)
    cm = Cost(a.cost, mode=a.mode)
    g = json.load(open(os.path.join(OUT, f"margin_{a.dev}.json")))
    act = [int(x.split("=")[1]) for x in g["base"].replace("Action(", "").split(", ")[:3]]
    key = tuple(g["drafter"]) if isinstance(g["drafter"], list) else (g["drafter"].split("_w")[0], int(g["drafter"].split("_w")[1]))
    base = R.Action(*act, drafter=key)
    tune = sorted([t for t in load_dir(a.traces) if t["id"] in g["tuning"] and key in t["dmargin"]], key=lambda t: t["id"])
    fixed = R.fixed(base)
    halves = {"A": tune[0::2], "B": tune[1::2]}
    rep = {"traces": a.traces, "cost": a.cost, "base": str(base), "theta_searched": g["theta_by_L"], "halves": {}}
    derived, fixed_sp, searched = [], [], []
    for fit, test in (("A", "B"), ("B", "A")):
        th, hist = derive(halves[fit], cm, base, key, a.iters)
        rep["halves"][fit] = {"theta": [float(x) for x in th], "iterations": hist, "converged": len(hist) < a.iters or hist[-1] == hist[-2]}
        derived += PL.speeds(halves[test], MG.Gate(base, th, 2), cm, catchup=CP.CATCHUP)
        searched += PL.speeds(halves[test], MG.Gate(base, g["theta_by_L"], 2), cm, catchup=CP.CATCHUP)
        fixed_sp += PL.speeds(halves[test], fixed, cm, catchup=CP.CATCHUP)
    rep["derived_vs_fixed_crossfit"] = PL.ratio_ci(derived, fixed_sp)
    rep["searched_vs_fixed_same_problems"] = PL.ratio_ci(searched, fixed_sp)
    json.dump(rep, open(os.path.join(OUT, f"gate_derive_{a.dev}.json"), "w"), indent=1)

    def fmt(c):
        return f"{c['geomean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] ({c['ahead']}/{c['n']})"

    def ths(x):
        return "[" + ", ".join("never" if not np.isfinite(v) else f"{v:.2f}" for v in x) + "]"

    md = [f"{len(tune)} tuning traces with margins (the gate's fit set), base {base}, cost {a.cost}. The base action, drafter and max passes "
          f"come from the search on all tuning traces (margin_{a.dev}.json); only theta is derived and cross-fitted. Fixed-point iteration of the "
          f"one-step rule from the fixed setting, theta on {len(GRID_Q)} margin quantiles; searched thresholds {ths(g['theta_by_L'])} used only to compare.", ""]
    for h, v in rep["halves"].items():
        md.append(f"- Fit on half {h}: theta {ths(v['theta'])} after {len(v['iterations'])} iterations "
                  f"({'converged' if v['converged'] else 'not converged'}); path " + " -> ".join(ths(x) for x in v["iterations"]) + ".")
    md.append(f"- Scored on the other half, derived gate over fixed: {fmt(rep['derived_vs_fixed_crossfit'])}; the searched gate on the "
              f"same problems (its thresholds were fit on all of them): {fmt(rep['searched_vs_fixed_same_problems'])}.")
    write_section(f"gate_derive_{a.dev}", md, f"Margin gate thresholds derived from the fixed setting, {a.dev}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
