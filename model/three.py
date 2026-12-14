"""PRELIMINARY three-level replay on traces with drafter arrays. Writes model/out/prelim/three_<set>.json and a
section of the local notes file prelim.md.

  uv run --python 3.11 --with numpy python model/three.py mlx/out/superrun/traces --cost mlx/out/superrun/cost_m3pro.json

Per trace set (split strict: everything is chosen on tuning, reported on held-out):
  drafter statistics: alpha_k by position bin, P(copy right | drafter agrees / disagrees);
  best fixed setting over (m, passes, cap, drafter, W) and copy-only m, by geometric-mean predicted speedup;
  the best fixed setting per position bin on tuning (does the right setting move with position?);
  PlugIn: argmax_a Xbar(s, a) - lambda*(bin) Cbar(s, a) over (copy length, passes, cap) with the best fixed
    drafter, copy-only actions included (the drafter gate), state = match-length class x position bin;
    caps 3, 7, 15 put r = cap + 1 at the top of the laptop's flat row buckets;
  OracleAll over the same grid (knows every action's outcome each cycle): the bound for that grid.
"""

import argparse
import json
import os

import numpy as np
import policy as PL
import replay as R
import stats as S
from costmodel import Cost
from data import load_dir
from prelim import OUT, write_section

COPY_M = (1, 2, 3, 7, 15)
GRID_M, GRID_P, GRID_T = (0, 1, 2, 3, 7), (1, 2, 3, 4), (3, 7, 15)


def fmt(c):
    return f"{c['geomean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] ({c['ahead']}/{c['n']})"


def name(a):
    return f"copy m{a.m}" if not a.passes else f"{a.drafter[0]} w{a.drafter[1]} {a.m}:{a.passes}:{a.cap}"


def per_bin_speed(sums, nb):
    """Pooled plain-equivalent speedup per position bin: sum of plain ms / sum of ms."""
    out = []
    for k in range(nb):
        ms = sum(s["bins"][k]["ms"] for s in sums)
        pl = sum(s["bins"][k]["ms"] * (s["bins"][k]["speedup"] or 0) for s in sums)
        out.append(pl / ms if ms else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--cost", required=True)
    ap.add_argument("--mode", default="table_ceil")
    ap.add_argument("--tag", default="m3pro")
    ap.add_argument("--halves", action="store_true", help="before held-out traces exist: fit on even-indexed tuning "
                    "problems, report on odd ones (held-out problems untouched)")
    a = ap.parse_args()
    trs = [t for t in load_dir(a.dir) if t["split"] in ("tuning", "heldout")]
    tune = [t for t in trs if t["split"] == "tuning"]
    held = [t for t in trs if t["split"] == "heldout"]
    if a.halves:
        trs = sorted(tune, key=lambda t: t["id"])
        tune, held = trs[0::2], trs[1::2]
        a.tag += "_halves"
    cm = Cost(a.cost, mode=a.mode)
    keys = sorted(set.intersection(*[set(t["draft"]) for t in trs]))
    nb = len(S.EDGES) - 1
    bins = [f"{S.EDGES[k] // 1024}-{S.EDGES[k + 1] // 1024}K" for k in range(nb)]
    res = {"tuning": [t["id"] for t in tune], "heldout": [t["id"] for t in held], "tokens": sum(len(t["tokens"]) for t in trs)}
    split = "tuning halves: fit on even, report on odd" if a.halves else "tuning / held-out"
    md = [f"Traces: {a.dir} ({len(tune)} fit, {len(held)} report; {split}; {res['tokens']:,} tokens), cost {a.cost} ({a.mode}). "
          "Predicted by replay; post-error drafter passes priced with no kept copies (lower bound on rows).", ""]

    ds = {f"{n}_w{w}": S.drafter_stats(trs, (n, w), n_boot=500) for n, w in keys}
    res["drafter_stats"] = ds
    md += ["### Drafter statistics (all positions, true prefix)", "",
           "| drafter | alpha_1 by bin " + " ".join(bins) + " | alpha_1 | alpha_4 | P(copy right / drafter agrees) | P(copy right / disagrees) | P(agree) |",
           "|---|---|---|---|---|---|---|"]
    for k, d in ds.items():
        ab = np.array(d["alpha_by_bin"]["est"])[:, 0]
        al = d["alpha"]
        cg = d["copy_right_given_agree_disagree_and_agree_rate"]
        md.append(f"| {k} | " + " ".join("-" if np.isnan(x) else f"{x:.3f}" for x in ab) +
                  f" | {al['est'][0]:.3f} [{al['lo'][0]:.3f}, {al['hi'][0]:.3f}] | {al['est'][3]:.3f} | "
                  f"{cg['est'][0]:.3f} [{cg['lo'][0]:.3f}, {cg['hi'][0]:.3f}] | {cg['est'][1]:.3f} | {cg['est'][2]:.3f} |")

    copy_acts = [R.Action(m=m) for m in COPY_M]
    stage1 = copy_acts + [R.Action(m=m, passes=2, cap=7, drafter=k) for k in keys for m in (2, 7)]
    g1 = {act: PL.geomean([s["speedup"] for s in PL.speeds(tune, R.fixed(act), cm)]) for act in stage1}
    score = {k: max(g1[x] for x in g1 if x.drafter == k) for k in keys}
    top = sorted(keys, key=score.get, reverse=True)[:3]
    grid = copy_acts + [R.Action(m=m, passes=p, cap=c, drafter=d) for d in top for m in GRID_M for p in GRID_P for c in GRID_T]
    tsum = {act: PL.speeds(tune, R.fixed(act), cm) for act in grid}
    gm = {act: PL.geomean([s["speedup"] for s in v]) for act, v in tsum.items()}
    best = max(gm, key=gm.get)
    best_copy = max(copy_acts, key=gm.get)
    per_bin = [max(grid, key=lambda x, k=k: per_bin_speed(tsum[x], nb)[k] or 0) for k in range(nb)]
    res["best_fixed"] = name(best)
    res["best_copy"] = name(best_copy)
    res["top_fixed_tuning"] = [(name(x), gm[x]) for x in sorted(gm, key=gm.get, reverse=True)[:10]]
    res["best_fixed_per_bin_tuning"] = [(bins[k], name(x), per_bin_speed(tsum[x], nb)[k], per_bin_speed(tsum[best], nb)[k]) for k, x in enumerate(per_bin)]

    acts = copy_acts + [R.Action(m=m, passes=p, cap=c, drafter=best.drafter or top[0]) for m in GRID_M for p in GRID_P for c in GRID_T]
    plug, plog = PL.fit_plugin(tune, cm, acts, best, iters=3)
    s_fix = PL.speeds(held, R.fixed(best), cm)
    s_copy = PL.speeds(held, R.fixed(best_copy), cm)
    s_plug = PL.speeds(held, plug, cm)
    s_orc, lam_o = PL.fit_oracle_all(held, cm, acts, plug.lam)
    res.update({"plugin_log": plog, "oracle_lambda": lam_o.tolist(),
                "plugin_vs_fixed": PL.ratio_ci(s_plug, s_fix), "oracle_vs_fixed": PL.ratio_ci(s_orc, s_fix),
                "fixed_vs_copy": PL.ratio_ci(s_fix, s_copy), "plugin_vs_copy": PL.ratio_ci(s_plug, s_copy),
                "heldout_speed": {k: PL.geomean([s["speedup"] for s in v]) for k, v in
                                  (("fixed", s_fix), ("copy", s_copy), ("plugin", s_plug), ("oracle", s_orc))},
                "bins": bins,
                "heldout_bin_ratio": {"plugin/fixed": PL.bin_ratio(s_plug, s_fix, nb), "oracle/fixed": PL.bin_ratio(s_orc, s_fix, nb),
                                      "fixed/copy": PL.bin_ratio(s_fix, s_copy, nb)},
                "plugin_choice": {f"{b}|g{g}": name(t[0][int(np.argmax(t[1] - plug.lam[b] * t[2]))]) for (b, g), t in plug.table.items()}})
    hs = res["heldout_speed"]
    md += ["", "### Fixed settings vs the threshold (plug-in Dinkelbach) policy", "",
           f"Best fixed on tuning: {res['best_fixed']} (best copy-only: {res['best_copy']}). Held-out predicted speedup over plain: "
           f"copy-only {hs['copy']:.3f}, best fixed {hs['fixed']:.3f}, threshold policy {hs['plugin']:.3f}, oracle {hs['oracle']:.3f}.", "",
           "| held-out, per problem | ratio |", "|---|---|",
           f"| best fixed / best copy-only | {fmt(res['fixed_vs_copy'])} |",
           f"| threshold policy / best fixed | {fmt(res['plugin_vs_fixed'])} |",
           f"| threshold policy / best copy-only | {fmt(res['plugin_vs_copy'])} |",
           f"| oracle (same grid) / best fixed | {fmt(res['oracle_vs_fixed'])} |", "",
           "Pooled ratio by position bin (held-out):", "", "| ratio | " + " | ".join(bins) + " |", "|---|" + "---|" * nb]
    for k, v in res["heldout_bin_ratio"].items():
        md.append(f"| {k} | " + " | ".join("" if x is None else f"{x:.3f}" for x in v) + " |")
    md += ["", "Best fixed setting per position bin on tuning (speedup in that bin; the overall best fixed in the same bin):", ""]
    md += [f"- {b}: {n_} {sp:.3f} (overall best {sb:.3f})" for b, n_, sp, sb in res["best_fixed_per_bin_tuning"] if sp]
    md += ["", "Threshold policy's action by (bin, match-length class): " +
           "; ".join(f"{k}: {v}" for k, v in sorted(res["plugin_choice"].items())), ""]
    json.dump(res, open(os.path.join(OUT, f"three_{a.tag}.json"), "w"), indent=1, default=str)
    write_section(f"three_{a.tag}", md, f"Three-level replay, {a.tag}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
