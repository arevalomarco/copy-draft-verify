"""PRELIMINARY copy-only headroom and survival features. Writes model/out/prelim/headroom.{md,json}.

Per trace set and cost file (prelim.py's): best fixed m and the match-length threshold policy (fitted on
tuning), an oracle that knows the true agreement at every cycle start (policy.Oracle: the bound on any survival
predictor), and the threshold policy with survival from a logistic hazard on features observable at cycle
start (policy.Hazard: match length, ambiguity of the matched gram, distance to the source, whether the previous
cycle's copy was fully accepted and this match continues it, running acceptance, tokens per cycle, position),
fitted on the tuning cycle starts the match-length policy visits. Compared per problem on held-out problems.

  uv run --python 3.11 --with numpy --with transformers --with jinja2 python model/headroom.py
"""

import json
import os

import numpy as np
import policy as PL
import replay as R
from costmodel import Cost
from prelim import FIXED_M, MODE, OUT, h100_cost, load_sets, m3pro_cost, write_section
from stats import EDGES


def calibration(starts, surv_a, surv_b, nq=10):
    """Predicted vs observed P(first copied token right) by decile of each predictor, and log loss of the
    first-token outcome."""
    y = np.array([a >= 1 for _, a, _ in starts], dtype=float)
    out = {}
    for name, p in (("match_length", surv_a), ("hazard", surv_b)):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        edges = np.quantile(p, np.linspace(0, 1, nq + 1))
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, nq - 1)
        out[name] = {"logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                     "deciles": [{"pred": float(p[idx == k].mean()), "obs": float(y[idx == k].mean()), "n": int((idx == k).sum())}
                                 for k in range(nq) if (idx == k).any()]}
    out["base_rate"] = float(y.mean())
    return out


def fmt(c):
    return f"{c['geomean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] ({c['ahead']}/{c['n']})"


def main():
    sets = load_sets()
    costs = {"h100": h100_cost(), "m3pro": m3pro_cost()}
    combos = [("h100_sglang", "h100"), ("h100_sglang", "m3pro"), ("m3pro", "m3pro")]
    if "m3pro_long" in sets:
        combos.append(("m3pro_long", "m3pro"))
    nb = len(EDGES) - 1
    bins = [f"{EDGES[k] // 1024}-{EDGES[k + 1] // 1024}K" for k in range(nb)]
    res = {}
    md = ["Predicted (replay + cost model), copy drafts only. Policies fitted on tuning problems; ratios per problem on "
          "held-out problems, geometric mean [95% bootstrap over problems] (problems ahead / n). The oracle knows the "
          "true agreement length at each cycle start and proposes the surviving tokens (or fewer, or none, if rows cost "
          "more than they earn at its own rate): no survival predictor can beat it.", "",
          "| traces | cost | oracle / fixed | threshold (g) / fixed | threshold (features) / fixed | features / g |",
          "|---|---|---|---|---|---|"]
    for tname, dev in combos:
        trs = sets[tname]
        tune = [t for t in trs if t["split"] == "tuning"]
        held = [t for t in trs if t["split"] == "heldout"]
        if not tune or not held:
            continue
        cm = Cost(costs[dev], mode=MODE[dev])
        best, _ = PL.best_fixed(tune, cm, [R.Action(m=m) for m in FIXED_M])
        thr, _ = PL.fit_copy(tune, cm, best)
        model, hz, mlog = PL.fit_copy_model(tune, cm, thr)
        s_fix = PL.speeds(held, R.fixed(best), cm)
        s_thr = PL.speeds(held, thr, cm)
        s_mod = PL.speeds(held, model, cm)
        s_orc, lam_o = PL.fit_oracle(held, cm, thr.lam)
        every = tune + held
        a_fix = PL.speeds(every, R.fixed(best), cm)
        a_orc, _ = PL.fit_oracle(every, cm, thr.lam)
        runs = [R.replay(t, thr) for t in held]
        _, _, starts = PL.hazard_data(held, runs)
        qa = np.array([thr.q[int(R.pos_bin(st.gen)), st.g, 0] for st, _, _ in starts])
        qb = np.array([hz.surv(st)[0] for st, _, _ in starts])
        key = f"{tname}|{dev}"
        res[key] = {"best_fixed_m": best.m, "tuning": len(tune), "heldout": len(held),
                    "oracle_vs_fixed": PL.ratio_ci(s_orc, s_fix), "threshold_vs_fixed": PL.ratio_ci(s_thr, s_fix),
                    "features_vs_fixed": PL.ratio_ci(s_mod, s_fix), "features_vs_threshold": PL.ratio_ci(s_mod, s_thr),
                    "bins": bins,
                    "heldout_bin_ratio": {"oracle/fixed": PL.bin_ratio(s_orc, s_fix, nb), "threshold/fixed": PL.bin_ratio(s_thr, s_fix, nb),
                                          "features/fixed": PL.bin_ratio(s_mod, s_fix, nb)},
                    "all_problems_oracle_bin_ratio": PL.bin_ratio(a_orc, a_fix, nb),
                    "all_problems_oracle_vs_fixed": PL.ratio_ci(a_orc, a_fix),
                    "calibration_heldout": calibration(starts, qa, qb), "hazard_weights": hz.w.round(4).tolist(),
                    "model_log": mlog, "oracle_lambda": lam_o.round(5).tolist()}
        r = res[key]
        md.append(f"| {tname} | {dev} | {fmt(r['oracle_vs_fixed'])} | {fmt(r['threshold_vs_fixed'])} | "
                  f"{fmt(r['features_vs_fixed'])} | {fmt(r['features_vs_threshold'])} |")
    md += ["", "Pooled speed ratio by position bin (held-out; oracle also over all problems, since the oracle is not fitted):", "",
           "| traces | cost | ratio | " + " | ".join(bins) + " |", "|---|---|---|" + "---|" * nb]
    for key, r in res.items():
        t, d = key.split("|")
        rows = list(r["heldout_bin_ratio"].items()) + [("oracle/fixed, all problems", r["all_problems_oracle_bin_ratio"])]
        for name, v in rows:
            md.append(f"| {t} | {d} | {name} | " + " | ".join("" if x is None else f"{x:.3f}" for x in v) + " |")
    md += ["", "Calibration of P(first copied token right) at held-out cycle starts visited by the match-length policy "
           "(log loss of the first-token outcome; lower is better):", "",
           "| traces | cost | base rate | log loss, match length x bin table | log loss, feature hazard |", "|---|---|---|---|---|"]
    for key, r in res.items():
        c = r["calibration_heldout"]
        t, d = key.split("|")
        md.append(f"| {t} | {d} | {c['base_rate']:.3f} | {c['match_length']['logloss']:.4f} | {c['hazard']['logloss']:.4f} |")
    md.append("")
    json.dump(res, open(os.path.join(OUT, "headroom.json"), "w"), indent=1)
    write_section("headroom", md, "Copy-only headroom and survival features")
    print("\n".join(md))


if __name__ == "__main__":
    main()
