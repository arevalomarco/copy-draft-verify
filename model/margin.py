"""Drafter-margin gate: calibration and replay gain of "stop drafting once the drafter's own token has
margin < theta(L)", theta per context bin by the rate-optimal rule (maximize each bin's tokens / ms).

  uv run --python 3.11 --with numpy python model/margin.py --traces mlx/out/superrun/traces \
      --cost mlx/out/superrun/cost_m3pro.json --mode table_ceil --dev m3pro

Needs dmargin_<name>_w<W> arrays (the drafter's best minus second-best noisy logit on the true prefix). Fits
on tuning; checks on tuning halves (fit even, score odd and the reverse) and on held-out if present. Writes
model/out/prelim/margin_<dev>.json and a section of the local notes file prelim.md; with --write, a policy file
with "margin_stop".
"""

import argparse
import json
import os

import compile as CP
import numpy as np
import policy as PL
import replay as R
from costmodel import Cost
from data import features, load_dir
from prelim import OUT, write_section

QS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)  # theta candidates: these quantiles of the drafter's margin


def calibration(trs, key, nq=10):
    m = np.concatenate([t["dmargin"][key] for t in trs])
    right = np.concatenate([t["draft"][key] == np.asarray(t["tokens"]) for t in trs])
    agree, cright, mm = [], [], []
    for t in trs:
        f = features(t)
        full = t["prompt"] + t["tokens"]
        hit = f["G"] > 0
        cp = np.array([full[j] if j >= 0 else -1 for j in f["J"]])
        D = t["draft"][key]
        sel = hit & (cp == D)
        agree.append(sel)
        cright.append(cp == np.asarray(t["tokens"]))
        mm.append(t["dmargin"][key])
    agree, cright, mm = np.concatenate(agree), np.concatenate(cright), np.concatenate(mm)
    fin = np.isfinite(m)
    edges = np.unique(np.quantile(m[fin], np.linspace(0, 1, nq + 1)))
    out = {"edges": edges.round(3).tolist() + [float("inf")], "share_inf": float(1 - fin.mean()), "p_right": [], "p_copy_right_given_agree": []}
    bins = [((m >= lo) & (m < hi), (mm >= lo) & (mm < hi)) for lo, hi in zip(edges[:-1], edges[1:])]
    bins[-1] = ((m >= edges[-2]) & fin, (mm >= edges[-2]) & np.isfinite(mm))
    bins.append((~fin, ~np.isfinite(mm)))  # one-token sampling set: margin inf
    for s, s2 in bins:
        out["p_right"].append(float(right[s].mean()) if s.any() else None)
        s2 = s2 & agree
        out["p_copy_right_given_agree"].append(float(cright[s2].mean()) if s2.any() else None)
    return out


def gate(act, theta, max_passes, min_passes=1):
    return R.Action(act.m, min_passes, act.cap, act.drafter, theta, max_passes)


def fit_theta(trs, cost, act, max_passes, thetas, min_passes=1):
    """theta per L bin maximizing that bin's tokens / ms (direct search; -inf = never stop early)."""
    rates = {th: CP.L_rates(trs, R.fixed(gate(act, th, max_passes, min_passes)), cost) for th in [-np.inf] + list(thetas)}
    return [max(rates, key=lambda th: rates[th][k]) for k in range(len(CP.L_EDGES) + 1)]


def lambda_theta(trs, cost, act, key, cal):
    """theta(L) from the lambda* rule: stop when p(mu) x gamma < lambda(L) x (cost of one more pass and its rows).
    p(mu) = calibration of the drafter's own token; gamma = right tokens a pass appends on the true prefix (kept
    copies + own token); plug-in means from a replay of the fixed action."""
    runs = [R.replay(t, R.fixed(act), catchup=CP.CATCHUP) for t in trs]
    lam = CP.lam_by_L(trs, runs, cost)
    kept = sum(sum(r.kept) for r in runs) / max(1, sum(sum(r.passes) for r in runs))
    gamma = 1 + kept
    rows = np.mean([np.mean(r.prow) for r in runs if r.prow])
    r_mean = np.mean([np.mean(r.r) for r in runs])
    edges = np.array(cal["edges"][:-1])
    pr = np.maximum.accumulate(np.array([0.0 if x is None else x for x in cal["p_right"][:len(edges)]]))
    out = []
    for lb in range(len(CP.L_EDGES) + 1):
        L = (([0] + CP.L_EDGES)[lb] + (CP.L_EDGES + [32768])[lb]) / 2
        dc = float(cost.d(key[0], key[1], rows, L) + cost.v(r_mean + gamma, L) - cost.v(r_mean, L))
        need = lam[lb] * dc / gamma
        ok = np.flatnonzero(pr >= need)
        out.append(float(edges[ok[0]]) if len(ok) else float(edges[-1]))
    return out


class Gate:
    def __init__(self, act, theta, max_passes, min_passes=1):
        self.act, self.theta, self.mp, self.p0 = act, theta, max_passes, min_passes

    def __call__(self, st):
        return gate(self.act, self.theta[int(np.searchsorted(CP.L_EDGES, st.L, side="right"))], self.mp, self.p0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--cost", required=True)
    ap.add_argument("--mode", default="table")
    ap.add_argument("--dev", required=True)
    ap.add_argument("--write", action="store_true", help="also write model/out/policy/policy_<dev>_mg.json")
    ap.add_argument("--node", default="", help="node the policy will run on (host offset as in compile.py)")
    ap.add_argument("--calibration", default="", help="calibration_<node>.json from calibrate.py (overrides --node)")
    ap.add_argument("--oracle", action="store_true", help="also the cycle-outcome oracle (slow)")
    ap.add_argument("--drafter", default="", help="name or name:W to restrict the drafter")
    a = ap.parse_args()
    CP.CATCHUP = CP.catchup_for(a.dev)
    trs = [t for t in load_dir(a.traces) if t.get("dmargin")]
    tune = sorted([t for t in trs if t["split"] == "tuning"], key=lambda t: t["id"])
    held = [t for t in trs if t["split"] == "heldout"]
    grid_node = json.load(open(a.cost)).get("node")
    if a.calibration:
        off = json.load(open(a.calibration))["offsets_ms"]
    else:
        off = CP.host_offset(tune, Cost(a.cost, mode=a.mode)).get(a.node, 0.0) if a.node and a.node != grid_node else 0.0
    cm = Cost(a.cost, mode=a.mode, host_offset=off)
    keys = sorted(set.intersection(*[set(t["dmargin"]) for t in tune]))
    rep = {"host_offset": off, "tuning": [t["id"] for t in tune], "heldout_ids": [t["id"] for t in held], "calibration": {}}
    for k in keys:
        rep["calibration"][f"{k[0]}_w{k[1]}"] = calibration(tune, k)
    if a.drafter:
        name, _, w = a.drafter.partition(":")
        keys = [k for k in keys if k[0] == name and (not w or k[1] == int(w))]
    best_copy, best_three, _ = CP.best_fixed(tune, cm, keys, {})
    key = best_three.drafter
    allm = np.concatenate([t["dmargin"][key] for t in tune]).astype(float)
    thetas = [float(np.quantile(allm[np.isfinite(allm)], q)) for q in QS]
    base = best_three
    fixed = R.fixed(base)
    cal = rep["calibration"][f"{key[0]}_w{key[1]}"]

    def fit(sel):
        best = None
        for cap in sorted({base.cap, 15}):
            act = R.Action(base.m, base.passes, cap, key)
            for mp in sorted({base.passes, base.passes + 2, 6}):
                th = fit_theta(sel, cm, act, mp, thetas)
                pol = Gate(act, th, mp)
                sp = PL.geomean([s["speedup"] for s in PL.speeds(sel, pol, cm, catchup=CP.CATCHUP)])
                if best is None or sp > best[0]:
                    best = (sp, act, mp, th, pol)
        return best

    def score(sel, pol):
        return PL.ratio_ci(PL.speeds(sel, pol, cm, catchup=CP.CATCHUP), PL.speeds(sel, fixed, cm, catchup=CP.CATCHUP))

    _, act, mp, th, pol = fit(tune)
    s_fix = PL.speeds(tune, fixed, cm, catchup=CP.CATCHUP)
    s_gate = PL.speeds(tune, pol, cm, catchup=CP.CATCHUP)
    stop_only = Gate(act, fit_theta(tune, cm, act, base.passes, thetas), base.passes)
    extra_only = Gate(act, fit_theta(tune, cm, act, mp, thetas, base.passes), mp, base.passes)
    th_lam = lambda_theta(tune, cm, R.Action(act.m, act.passes, act.cap, key), key, cal)
    lam_pol = Gate(act, th_lam, mp)
    rep.update({"drafter": list(key), "base": str(base), "gate_action": str(act), "max_passes": mp, "theta_by_L": th,
                "theta_lambda_rule": th_lam, "theta_grid": thetas,
                "tuning_in_sample": PL.ratio_ci(s_gate, s_fix), "stop_only_in_sample": score(tune, stop_only),
                "extra_only_in_sample": score(tune, extra_only),
                "lambda_rule_in_sample": score(tune, lam_pol)})
    half_a, half_b = tune[0::2], tune[1::2]
    if len(half_a) >= 2 and len(half_b) >= 2:
        fa, fb = fit(half_a), fit(half_b)
        rep["halves"] = {"A_on_B": score(half_b, fa[4]), "B_on_A": score(half_a, fb[4]),
                         "fit_A": [str(fa[1]), fa[2], fa[3]], "fit_B": [str(fb[1]), fb[2], fb[3]]}
    rep["bin_ratio_tuning"] = {"gate/fixed": PL.bin_ratio(s_gate, s_fix, len(PL.EDGES) - 1)}
    s_copy = PL.speeds(tune, R.fixed(best_copy), cm, catchup=CP.CATCHUP)
    rep["gate_vs_best_copy"] = PL.ratio_ci(s_gate, s_copy)
    rep["fixed_three_vs_best_copy"] = PL.ratio_ci(s_fix, s_copy)
    if a.oracle:
        acts = [R.Action(m=m) for m in CP.COPY_M] + [R.Action(m=m, passes=p, cap=c, drafter=key) for m in CP.GRID_M for p in CP.GRID_P for c in CP.GRID_T]
        s_orc, _ = PL.fit_oracle_all(tune, cm, acts, PL.bin_rates(s_fix, len(PL.EDGES) - 1))
        rep["oracle_vs_fixed_tuning"] = PL.ratio_ci(s_orc, s_fix)
    if held:
        rep["heldout"] = score(held, pol)
    json.dump(rep, open(os.path.join(OUT, f"margin_{a.dev}.json"), "w"), indent=1)
    if a.write:
        spec = CP.spec_of([[[[act.m, 1, act.cap]]]] * (len(CP.L_EDGES) + 1), a.dev, key, f"mg_{a.dev}", "tuning")
        spec.update({"g_edges": [], "acc_edges": [], "max_passes": mp,
                     "margin_stop": [None if not np.isfinite(x) else round(float(x), 4) for x in th]})
        spec["margin_stop"] = [-1e9 if x is None else x for x in spec["margin_stop"]]
        path = os.path.join(CP.OUT, f"policy_{a.dev}_mg.json")
        json.dump(spec, open(path, "w"))
        back = PL.speeds(tune, PL.TablePolicy(json.load(open(path))), cm, catchup=CP.CATCHUP)
        assert abs(PL.geomean([x["speedup"] for x in back]) / PL.geomean([x["speedup"] for x in s_gate]) - 1) < 1e-9

    def fmt(c):
        return f"{c['geomean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] ({c['ahead']}/{c['n']})"

    md = [f"Traces {a.traces} ({len(tune)} tuning, {len(held)} held-out with margins), cost {a.cost} ({a.mode}). Drafter {key[0]} W {key[1]}. "
          "Rule: FORMATS.md 4b (after each drafter pass, stop and verify when the own token's margin < theta(L); max_passes; maxt).", "",
          f"P(drafter token right) by margin decile of the finite margins (last: margin inf, {cal['share_inf']:.0%} of positions): " + ", ".join("-" if x is None else f"{x:.2f}" for x in cal["p_right"]) +
          "; P(copy right | drafter agrees) by the same deciles: " + ", ".join("-" if x is None else f"{x:.2f}" for x in cal["p_copy_right_given_agree"]) + ".",
          f"- Gate: min passes 1, max_passes {mp}, copies {act.m}, cap {act.cap}, theta by L bin (direct search) "
          f"{['never' if not np.isfinite(x) else round(x, 2) for x in th]}; lambda-rule theta {[round(x, 2) for x in th_lam]} (base fixed {base.m}:{base.passes}:{base.cap}).",
          f"- Tuning in sample over best fixed: gate {fmt(rep['tuning_in_sample'])}; early stops only (max_passes = base passes) "
          f"{fmt(rep['stop_only_in_sample'])}; extra passes only (min passes = base passes) {fmt(rep['extra_only_in_sample'])}; lambda-rule theta {fmt(rep['lambda_rule_in_sample'])}.",
          f"- Against the best copy-only setting (copy m{best_copy.m}): gate {fmt(rep['gate_vs_best_copy'])}; fixed three-level {fmt(rep['fixed_three_vs_best_copy'])}."]
    if "halves" in rep:
        md.append(f"- Odd/even tuning halves (fit on one, score the other) over best fixed three-level: A on B {fmt(rep['halves']['A_on_B'])}; B on A {fmt(rep['halves']['B_on_A'])}.")
    md.append("- Per bin, gate / fixed three-level (tuning, in sample): " + ", ".join(f"{x:.3f}" if x else "-" for x in rep["bin_ratio_tuning"]["gate/fixed"]) + ".")
    if "oracle_vs_fixed_tuning" in rep:
        md.append(f"- Cycle-outcome oracle over fixed three-level: {fmt(rep['oracle_vs_fixed_tuning'])}.")
    write_section(f"margin_{a.dev}", md, f"Drafter-margin gate, {a.dev}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
