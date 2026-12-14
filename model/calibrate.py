"""Calibrate another node's per-pass costs from measured validation cycles, then check replay against the runs.

  uv run --python 3.11 --with numpy python model/calibrate.py --runs experiments/results/cap/validate/runs \
      --traces experiments/results/cap/traces --cost experiments/results/cap/cost_h100_node2641.json

Offsets (ms, median over logged cycles) on top of the grid: v = ms_verify - v(r, L); d = (ms_draft -
passes * d(rows / passes, L)) / passes (per-pass rows are not logged, so a cycle's rows are split evenly; d is
nearly flat in rows); plain = per-token ms of the plain runs - plain(L). Then every measured arm is replayed on
the tuning trace of the same problem, cut at the run's length, and the predicted speedup over plain is set
beside the measured one. Runs leave the plain trajectory after a few hundred tokens (rounding near-ties), so
tokens per cycle differ a little between run and trace; replayed on a run's own tokens, a copy arm's cycles
match the log exactly. Writes model/out/policy/calibration_<node>.json.
"""

import argparse
import glob
import json
import os

import compile as CP
import numpy as np
import replay as R
from costmodel import Cost
from data import load_dir


def arm_action(arm, W):
    p = arm.split(":")
    if p[0] == "copy":
        return R.Action(m=int(p[1][1:]))
    name, m, k, t = p[1], *map(int, p[2:])
    return R.Action(m=m, passes=k, cap=t, drafter=(name, W))


def offsets(runs, cm, W):
    dv, dd, dp = [], {}, []
    for arm, rs in runs.items():
        if not arm.startswith(("copy:", "three:", "plain")):
            continue  # adaptive:<id> arms: priced by their policy file, not calibrated here
        for r in rs:
            c = {k: np.asarray(v, dtype=float) for k, v in r["cycles"].items() if k != "src"}  # src: MLX's draft-source labels
            if arm.startswith("plain"):
                L = c["pos"]
                dp.append(c["ms"] - cm.plain(L))
                continue
            dv.append(c["ms_verify"] - cm.v(c["r"], c["pos"]))
            if "ms_draft" in c:
                name = arm.split(":")[1]
                k = np.maximum(c["passes"] + (c["catchup"] if "catchup" in c else 0), 1)
                # MLX logs no drafter rows: each pass feeds its copies and its own token
                rows = (c["drafter_rows"] if "drafter_rows" in c else c["n_copy"] + c["passes"]) / k
                dd.setdefault(name, []).append((c["ms_draft"] - k * cm.d(name, W, rows, c["pos"])) / k)
    d = {f"d_{n}": float(np.median(np.concatenate(x))) for n, x in dd.items()}
    # drafters with no measured runs get the largest measured drafter offset (an assumption)
    return {"v": float(np.median(np.concatenate(dv))), "plain": float(np.median(np.concatenate(dp))), **d,
            **({"d": max(d.values())} if d else {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--cost", required=True)
    ap.add_argument("--mode", default="table")
    ap.add_argument("--W", type=int, default=1024)
    ap.add_argument("--node", default="laptop", help="name for runs that do not log their host")
    ap.add_argument("--catchup", type=int, default=-1, help="drafter catch-up rows per pass (default: the H100 decoder's)")
    a = ap.parse_args()
    runs = {}
    for f in sorted(glob.glob(os.path.join(a.runs, "*", "*.json"))):
        r = json.load(open(f))
        runs.setdefault(r["arm"], []).append(r)
    node = next(iter(runs.values()))[0].get("host", a.node)
    raw = Cost(a.cost, mode=a.mode)
    off = offsets(runs, raw, a.W)
    trs = {t["id"]: t for t in load_dir(a.traces)}
    out = {"node": node, "grid": a.cost, "offsets_ms": off, "arms": {}}
    lines = [f"Calibration for {node} on {a.cost}: offsets (ms) " + ", ".join(f"{k} {v:+.3f}" for k, v in off.items()), "",
             "| arm | problem | measured | predicted (grid + offsets) | predicted (grid only) | tokens per cycle, run / trace replay |",
             "|---|---|---|---|---|---|"]
    for arm, rs in runs.items():
        if not arm.startswith(("copy:", "three:")):
            continue
        act = arm_action(arm, a.W)
        name = act.drafter[0] if act.passes else None
        cm = Cost(a.cost, mode=a.mode, host_offset={"v": off["v"], "plain": off["plain"], "d": off.get(f"d_{name}", 0.0)})
        catchup = R.H100_CATCHUP if a.catchup < 0 else a.catchup
        for r in rs:
            t = trs.get(r["id"])
            if t is None:
                continue
            cut = {k: v for k, v in t.items() if k != "_full"}
            cut["tokens"] = t["tokens"][:r["n_tokens"]]
            run = R.replay(cut, R.fixed(act), catchup=catchup)
            pred, pred0 = R.summary(run, cm)["speedup"], R.summary(run, raw)["speedup"]
            row = {"measured": r["speedup_vs_plain"], "predicted": pred, "predicted_grid": pred0,
                   "acc_per_cycle_measured": float(np.mean(r["cycles"]["accepted"])), "acc_per_cycle_replay": float(np.mean(run.acc))}
            out["arms"].setdefault(arm, {})[r["id"]] = row
            lines.append(f"| {arm} | {r['id']} | {r['speedup_vs_plain']:.3f} | {pred:.3f} | {pred0:.3f} | "
                         f"{row['acc_per_cycle_measured']:.2f} / {row['acc_per_cycle_replay']:.2f} |")
    err = [np.log(v["predicted"] / v["measured"]) for d in out["arms"].values() for v in d.values()]
    if err:  # runs on problems with tuning traces only
        out["log_error_mean"], out["log_error_rms"] = float(np.mean(err)), float(np.sqrt(np.mean(np.square(err))))
        lines += ["", f"predicted / measured: geometric mean {np.exp(out['log_error_mean']):.3f}, rms log error {out['log_error_rms']:.3f}"]
    json.dump(out, open(os.path.join(CP.OUT, f"calibration_{node}.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
