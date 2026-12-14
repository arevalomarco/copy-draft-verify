"""Where can adaptivity pay? The best table a search finds per context bin, in sample: a lower estimate of the
in-sample optimum, not a bound (the upper estimate under stated assumptions is upper.py).

  uv run --python 3.11 --with numpy python model/bound.py --traces mlx/out/superrun/traces \
      --cost mlx/out/superrun/cost_m3pro.json --mode table_ceil --dev m3pro

Every cycle of the traces is priced as if it ran at context Lc, for Lc = the middle of each context bin of a
32K answer (1K, 3K, 6K, 12K, 24K). This assumes acceptance does not depend on position, which the traces
support (copy survival and drafter agreement are flat or rise slightly with position, see stats.py); where it
rises, the estimate is conservative. At each Lc, over the action grid (copy-only m; m:passes:maxt with each
drafter):
  fixed(Lc)    the best fixed action at Lc (pooled tokens / ms over the tuning traces);
  table(Lc)    the best table on (g, acc) at Lc that compile.fit_table finds (<= 3 Dinkelbach iterations on
               visited states, no shrinkage, no monotone constraint), fitted and scored on the same traces: a
               feasible policy's in-sample rate, so a lower estimate of the in-sample optimum;
  overall      the single best fixed action for a whole 32K answer (time summed over bins, tokens in proportion
               to bin width).
Reports schedule gain fixed(Lc) / overall (an L-only schedule needs no prediction) and table(Lc) / fixed(Lc)
per bin, and both combined over a 32K answer. Also run on the traces' own contexts (no repricing).
"""

import argparse
import json
import os

import compile as CP
import numpy as np
import replay as R
from costmodel import Cost
from data import load_dir, load_jobA
from prelim import OUT, ROOT, write_section

BINS = [(0, 2048), (2048, 4096), (4096, 8192), (8192, 16384), (16384, 32768)]


class AtL:
    """A cost model with every context replaced by Lc."""

    def __init__(self, cost, Lc):
        self.c, self.Lc = cost, float(Lc)

    def _L(self, L):
        return np.full_like(np.asarray(L, dtype=float), self.Lc)

    def v(self, r, L):
        return self.c.v(r, self._L(L))

    def d(self, name, W, r, L):
        return self.c.d(name, W, r, self._L(L))

    def plain(self, L):
        return self.c.plain(self._L(L))

    def overhead(self, what, x=None):
        return self.c.overhead(what, x if what not in ("lookup",) or x is None else self._L(x))


def rate(runs, cost):
    """Pooled tokens per ms and plain-equivalent speedup."""
    tok = sum(sum(r.acc) for r in runs)
    ms = sum(float(R.price(r, cost).sum()) for r in runs)
    pl = sum(float(R.plain_ms(r, cost).sum()) for r in runs)
    return tok / ms, pl / ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True, help="trace dir, or 'jobA' for the H100 SGLang traces (copy only)")
    ap.add_argument("--cost", required=True)
    ap.add_argument("--mode", default="table")
    ap.add_argument("--dev", required=True)
    ap.add_argument("--split", default="tuning")
    ap.add_argument("--catchup", type=int, default=-1)
    a = ap.parse_args()
    if a.traces == "jobA":
        A = os.path.join(ROOT, "experiments", "results", "R", "A")
        trs = load_jobA(os.path.join(A, "plain_t0.6", "requests.jsonl"), os.path.join(A, "prompts.jsonl"))
    else:
        trs = load_dir(a.traces)
    trs = [t for t in trs if t["split"] == a.split]
    CP.CATCHUP = a.catchup if a.catchup >= 0 else CP.catchup_for(a.dev)
    cm = Cost(a.cost, mode=a.mode)
    keys = sorted(set.intersection(*[set(t["draft"]) for t in trs])) if all(t["draft"] for t in trs) else []
    copy = [R.Action(m=m) for m in CP.COPY_M]
    three = {k: [R.Action(m=m, passes=p, cap=c, drafter=k) for m in CP.GRID_M for p in CP.GRID_P for c in CP.GRID_T] for k in keys}
    grid = copy + [x for v in three.values() for x in v]
    runs = {act: [R.replay(t, R.fixed(act), catchup=CP.CATCHUP) for t in trs] for act in grid}
    w = np.array([hi - lo for lo, hi in BINS], dtype=float)
    Lcs = [(lo + hi) / 2 for lo, hi in BINS]
    per = {act: [rate(runs[act], AtL(cm, L)) for L in Lcs] for act in grid}  # (tokens/ms, speedup) per bin
    time32 = {act: float(sum(wi / per[act][k][0] for k, wi in enumerate(w))) for act in grid}
    overall = min(time32, key=time32.get)
    res = {"traces": a.traces, "cost": a.cost, "mode": a.mode, "problems": [t["id"] for t in trs], "overall_best": str(overall),
           "bins": []}
    top3 = sorted(three, key=lambda k: min(time32[x] for x in three[k]))[:3]  # the table is fitted per family
    fams = {"copy": copy, **{f"{k[0]}_w{k[1]}": three[k] for k in top3}}
    t_sched = t_table = 0.0
    for k, L in enumerate(Lcs):
        cl = AtL(cm, L)
        best = max(grid, key=lambda x: per[x][k][0])
        row = {"Lc": L, "fixed": str(best), "fixed_speedup": per[best][k][1], "overall_speedup": per[overall][k][1],
               "schedule_gain": per[best][k][0] / per[overall][k][0]}
        fam_best = {}
        for name, acts in fams.items():
            fb = max(acts, key=lambda x: per[x][k][0])
            spec, pol = CP.fit_table(trs, cl, acts, fb, iters=3, stride=2, n0=1e-6, monotone=False)
            tr_rate, tr_sp = rate([R.replay(t, pol, catchup=CP.CATCHUP) for t in trs], cl)
            fam_best[name] = {"fixed": str(fb), "fixed_speedup": per[fb][k][1], "table_speedup": tr_sp,
                              "table_gain": tr_rate / per[fb][k][0], "table_rate": tr_rate}
        top = max(fam_best.values(), key=lambda x: x["table_rate"])
        row.update({"families": fam_best, "table_speedup": top["table_speedup"], "table_gain_over_fixed": top["table_rate"] / per[best][k][0]})
        res["bins"].append(row)
        t_sched += w[k] / per[best][k][0]
        t_table += w[k] / top["table_rate"]
    res["answer_32k"] = {"schedule_gain": time32[overall] / t_sched, "table_gain_over_overall": time32[overall] / t_table,
                         "table_gain_over_schedule": t_sched / t_table}
    bests = [max(grid, key=lambda x, k=k: per[x][k][0]) for k in range(len(Lcs))]
    res["matrix_speedup"] = [[per[bests[i]][k][1] for k in range(len(Lcs))] for i in range(len(Lcs))]
    nat = {act: rate(runs[act], cm) for act in grid}
    nb = max(nat, key=lambda x: nat[x][0])
    res["own_contexts"] = {"best_fixed": str(nb), "speedup": nat[nb][1], "by_bin_speedup": [per[nb][k][1] for k in range(len(Lcs))]}
    json.dump(res, open(os.path.join(OUT, f"bound_{a.dev}.json"), "w"), indent=1)

    def nm(s):
        return s.replace("Action(", "").replace("drafter=", "").replace(")", "")

    md = [f"Traces {a.traces} ({len(trs)} {a.split} problems), cost {a.cost} ({a.mode}). Every cycle repriced at the bin's middle "
          "context, assuming acceptance does not depend on position (traces: flat or slightly rising). "
          "In sample; a lower estimate of the in-sample optimum, not a bound.", "",
          f"Single best fixed for a whole 32K answer: {nm(res['overall_best'])}.", "",
          "| context | best fixed here | its speedup | overall best's speedup | schedule gain | optimal (g, acc) table / best fixed here | table speedup |",
          "|---|---|---|---|---|---|---|"]
    for (lo, hi), r in zip(BINS, res["bins"]):
        md.append(f"| {lo // 1024}-{hi // 1024}K | {nm(r['fixed'])} | {r['fixed_speedup']:.3f} | {r['overall_speedup']:.3f} | "
                  f"{r['schedule_gain']:.3f} | {r['table_gain_over_fixed']:.3f} | {r['table_speedup']:.3f} |")
    s = res["answer_32k"]
    md += ["", f"Over a 32K answer (time summed over bins): schedule in L / overall best fixed {s['schedule_gain']:.3f}; "
           f"optimal table / overall best fixed {s['table_gain_over_overall']:.3f}; table / schedule {s['table_gain_over_schedule']:.3f}.",
           "", "Per drafter family, table gain over that family's best fixed, by context bin: " +
           "; ".join(f"{name}: " + ", ".join(f"{r['families'][name]['table_gain']:.3f}" for r in res["bins"]) for name in fams), ""]
    md += ["Matrix: speedup of each bin's best fixed setting (rows) when run in every bin (columns), repriced contexts; "
           f"the tuning mix's own best fixed: {nm(res['own_contexts']['best_fixed'])} ({res['own_contexts']['speedup']:.3f}).", "",
           "| best of | " + " | ".join(f"{lo // 1024}-{hi // 1024}K" for lo, hi in BINS) + " |", "|---|" + "---|" * len(BINS)]
    for (lo, hi), row in zip(BINS, res["matrix_speedup"]):
        md.append(f"| {lo // 1024}-{hi // 1024}K | " + " | ".join(f"{v:.3f}" for v in row) + " |")
    md.append("| tuning mix | " + " | ".join(f"{v:.3f}" for v in res["own_contexts"]["by_bin_speedup"]) + " |")
    md.append("")
    write_section(f"bound_{a.dev}", md, f"Best table found by context bin, in sample (lower estimate), {a.dev}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
