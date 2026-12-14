"""Is the copy-vs-three reversal the node or the task mix? Predicted best three-level / best copy-only on the H100
tuning traces for each cost grid x problem kind, and the same ratio measured on the validation runs.

  uv run --python 3.11 --with numpy python model/node_vs_task.py --traces experiments/results/cap/traces \
      --cost experiments/results/cap/cost_h100_node2641.json --calibration model/out/policy/calibration_node2900.json \
      --runs experiments/results/cap/validate/runs --pair three:L10:8:2:15,copy:m8

Each grid picks its own best copy-only and best three-level setting on all tuning traces (the deployed rule);
the ratio is then split by kind. Writes model/out/prelim/node_vs_task.json and a section of the local notes
file prelim.md.
"""

import argparse
import glob
import json
import os

import compile as CP
import numpy as np
import policy as PL
import replay as R
from costmodel import Cost
from data import load_dir
from prelim import write_section


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--cost", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--pair", required=True, help="measured three-level and copy-only arm names in --runs, comma-separated")
    ap.add_argument("--mode", default="table")
    a = ap.parse_args()
    CP.CATCHUP = R.H100_CATCHUP
    tune = sorted([t for t in load_dir(a.traces) if t["split"] == "tuning"], key=lambda t: t["id"])
    cal = json.load(open(a.calibration))
    grids = {json.load(open(a.cost)).get("node", "grid") + " as measured": Cost(a.cost, mode=a.mode),
             cal["node"] + " calibrated": Cost(a.cost, mode=a.mode, host_offset=cal["offsets_ms"])}
    keys = sorted(set.intersection(*[set(t["draft"]) for t in tune]))
    kinds = {"math": [t for t in tune if t["kind"] == "math"], "code": [t for t in tune if t["kind"] == "code"], "all": tune}
    out = {"predicted": {}, "measured": {}}

    def fmt(c):
        return f"{c['geomean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] ({c['ahead']}/{c['n']})"

    md = ["Predicted best three-level / best copy-only on the 21 H100 tuning traces (each grid picks both settings on all 21):", "",
          "| cost grid | best copy | best three-level | math | code | all |", "|---|---|---|---|---|---|"]
    for name, cm in grids.items():
        bc, bt, _ = CP.best_fixed(tune, cm, keys, {})
        row = {}
        for k, sel in kinds.items():
            row[k] = PL.ratio_ci(PL.speeds(sel, R.fixed(bt), cm, catchup=CP.CATCHUP), PL.speeds(sel, R.fixed(bc), cm, catchup=CP.CATCHUP))
        out["predicted"][name] = {"best_copy": str(bc), "best_three": str(bt), **row}
        md.append(f"| {name} | m{bc.m} | {bt.drafter[0]} W{bt.drafter[1]} {bt.m}:{bt.passes}:{bt.cap} | "
                  + " | ".join(fmt(row[k]) for k in kinds) + " |")
    meas = {}
    arm3, armc = a.pair.split(",")
    for f in glob.glob(os.path.join(a.runs, arm3, "*.json")):
        r3 = json.load(open(f))
        fc = os.path.join(a.runs, armc, os.path.basename(f))
        if os.path.exists(fc):
            meas[r3["id"]] = r3["speedup_vs_plain"] / json.load(open(fc))["speedup_vs_plain"]
    kind_of = {t["id"]: t["kind"] for t in load_dir(a.traces)}
    md += ["", f"Measured on {cal['node']} runs in {a.runs}, {arm3} / {armc}, {len(meas)} problems:", "",
           "| problems | geometric mean | three ahead | per problem |", "|---|---|---|---|"]
    for k in ("math", "code", "all"):
        ids = sorted(i for i in meas if k == "all" or kind_of.get(i) == k)
        if ids:
            x = np.array([meas[i] for i in ids])
            out["measured"][k] = {"geomean": float(np.exp(np.log(x).mean())), "ahead": int((x > 1).sum()), "n": len(ids),
                                  "per_problem": {i: round(meas[i], 4) for i in ids}}
            md.append(f"| {k} | {out['measured'][k]['geomean']:.3f} | {out['measured'][k]['ahead']}/{len(ids)} | "
                      + ", ".join(f"{i} {meas[i]:.3f}" for i in ids) + " |")
    out.update(runs=a.runs, pair=[arm3, armc], node=cal["node"])
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "prelim", "node_vs_task.json"), "w"),
              indent=1, default=str)
    write_section("node_vs_task", md, "Copy vs three-level: node or task mix")
    print("\n".join(md))


if __name__ == "__main__":
    main()
