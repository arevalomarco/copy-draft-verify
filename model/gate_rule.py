"""Why the plug-in margin rule stops nowhere, a corrected rule, and the table combined with the margin gate.

  uv run --python 3.11 --with numpy python model/gate_rule.py --traces mlx/out/superrun/traces \
      --cost mlx/out/superrun/cost_m3pro.json --mode table_ceil --dev m3pro --table model/out/policy/policy_m3pro.json

Decision points: every cycle start the gate visits, priced two ways from the same state, stop after pass 1 (A1)
and run pass 2 (A2). Per point: the drafter's margin mu on pass 1's own token (known only if pass 1 stayed on the
trace), dx = tokens(A2) - tokens(A1), dk = ms(A2) - ms(A1). Stopping is right iff dx < lambda(L) dk, so the
corrected rule takes theta(L) maximizing the summed lambda dk - dx over the points it stops at. The plug-in rule
of margin.lambda_theta predicts dx by p(mu) (1 + kept copies) and dk by a drafter pass plus that many verify rows.

Combined policy: the fitted table's cells, with drafter cells' passes lowered to 1 and max_passes 2, plus a
margin_stop per L bin by direct search. Cross-fit on tuning halves against the fixed setting and the gate alone.
Writes model/out/prelim/gate_rule_<dev>.json, a section of the local notes file prelim.md and the candidate
policy file in the scratch --out directory (copy it to model/out/policy/ only if it wins).
"""

import argparse
import copy
import json
import os

import compile as CP
import margin as MG
import numpy as np
import policy as PL
import replay as R
from costmodel import Cost
from data import load_dir
from prelim import OUT, write_section


def decision_points(trs, cost, base, theta, lam):
    """(L bin, mu, dx, dk, lambda) at the cycle starts of the gate run with stop thresholds `theta` (one per L bin)."""
    a1, a2 = R.Action(base.m, 1, base.cap, base.drafter), R.Action(base.m, 2, base.cap, base.drafter)
    rows = []
    for t in trs:
        run = R.replay(t, MG.Gate(base, theta, 2), catchup=CP.CATCHUP)
        lk = R.Lookup(t["prompt"] + t["tokens"], len(t["prompt"]))
        fake = R.Run(t["id"], t["kind"], len(t["prompt"]), len(t["tokens"]))
        for st, dv in zip(run.states, run.dvalid):
            PL._all_actions(t, lk, st.L, [a1, a2], fake, dvalid=dv, catchup=CP.CATCHUP)
        ms = R.price(fake, cost).reshape(-1, 2)
        acc = np.asarray(fake.acc, dtype=float).reshape(-1, 2)
        r1 = np.asarray(fake.r).reshape(-1, 2)[:, 0]
        M = np.asarray(t["dmargin"][base.drafter], dtype=float)
        P = len(t["prompt"])
        for k, st in enumerate(run.states):
            t1 = r1[k] - 1  # tentative tokens after pass 1
            on = acc[k, 0] - 1 >= t1 - 1  # every tentative token before the own one is right
            q = st.L + t1 - 1 - P  # own token's index in the answer
            mu = M[q] if on and 0 <= q < len(M) else np.nan
            lb = int(np.searchsorted(CP.L_EDGES, st.L, side="right"))
            rows.append((lb, mu, acc[k, 1] - acc[k, 0], ms[k, 1] - ms[k, 0], lam[lb]))
    return np.array(rows, dtype=float)


def corrected_theta(pts, thetas):
    """theta per L bin maximizing the summed lambda dk - dx over the points it stops at (mu < theta)."""
    out = []
    for lb in range(len(CP.L_EDGES) + 1):
        p = pts[(pts[:, 0] == lb) & np.isfinite(pts[:, 1])]
        if not len(p):
            out.append(out[-1] if out else -np.inf)
            continue
        gain = {th: float(((p[:, 4] * p[:, 3] - p[:, 2]) * (p[:, 1] < th)).sum()) for th in thetas}
        best = max(gain, key=gain.get)
        out.append(best if gain[best] > 0 else -np.inf)
    return out


def combined_spec(table_spec, theta, max_passes=2):
    s = copy.deepcopy(table_spec)
    s["table"] = [[[[n, min(p, 1), t] for n, p, t in row] for row in g] for g in s["table"]]
    s.update({"max_passes": max_passes, "margin_stop": [float(x) if np.isfinite(x) else -1e9 for x in theta]})
    return s


def fit_combined(trs, cost, table_spec, thetas):
    """margin_stop per L bin by direct search for the combined policy (one theta for all bins per candidate, then
    each bin keeps the candidate with its best rate)."""
    cands = [-np.inf] + list(thetas)
    rates = {th: CP.L_rates(trs, PL.TablePolicy(combined_spec(table_spec, [th] * (len(CP.L_EDGES) + 1))), cost) for th in cands}
    return [max(cands, key=lambda th: rates[th][k]) for k in range(len(CP.L_EDGES) + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--cost", required=True)
    ap.add_argument("--mode", default="table")
    ap.add_argument("--dev", required=True)
    ap.add_argument("--table", required=True, help="fitted table policy file (its drafter must have margins)")
    ap.add_argument("--out", required=True, help="directory for the candidate combined policy file")
    a = ap.parse_args()
    CP.CATCHUP = CP.catchup_for(a.dev)
    cm = Cost(a.cost, mode=a.mode)
    tab = json.load(open(a.table))
    key = (tab["drafter"], tab["W"])
    g = json.load(open(os.path.join(OUT, f"margin_{a.dev}.json")))
    # the traces the gate's thresholds were fit on (later traces may have gained margins since)
    tune = sorted([t for t in load_dir(a.traces) if t["id"] in g["tuning"] and key in t["dmargin"]], key=lambda t: t["id"])
    base = R.Action(*[int(x.split("=")[1]) for x in g["base"].replace("Action(", "").split(", ")[:3]], drafter=key)
    allm = np.concatenate([t["dmargin"][key] for t in tune]).astype(float)
    thetas = [float(np.quantile(allm[np.isfinite(allm)], q)) for q in MG.QS]
    fixed = R.fixed(base)
    th_gate = g["theta_by_L"]

    lam = CP.lam_by_L(tune, [R.replay(t, fixed, catchup=CP.CATCHUP) for t in tune], cm)
    pts = decision_points(tune, cm, base, th_gate, lam)
    fin = pts[np.isfinite(pts[:, 1])]
    th_corr = corrected_theta(pts, thetas)
    cal = g["calibration"][f"{key[0]}_w{key[1]}"]
    edges = np.array(cal["edges"][:-1])
    nb = len(cal["p_right"])  # finite deciles, then the inf bin (one-token sampling set)
    bins = np.where(np.isinf(fin[:, 1]), nb - 1, np.clip(np.searchsorted(edges, fin[:, 1], side="right") - 1, 0, nb - 2))
    pr = np.array([0.0 if x is None else x for x in cal["p_right"]])
    runs = [R.replay(t, fixed, catchup=CP.CATCHUP) for t in tune]
    gamma = 1 + sum(sum(r.kept) for r in runs) / max(1, sum(sum(r.passes) for r in runs))
    rows_ = np.mean([np.mean(r.prow) for r in runs if r.prow])
    r_mean = np.mean([np.mean(r.r) for r in runs])
    by_dec = []
    for k in range(nb):
        s = bins == k
        if s.any():
            by_dec.append({"mu_from": float(edges[k]) if k < nb - 1 else float("inf"), "n": int(s.sum()),
                           "dx_measured": float(fin[s, 2].mean()), "dx_plugin": float(pr[k] * gamma),
                           "lambda_dk_measured": float((fin[s, 4] * fin[s, 3]).mean())})
    Ls = [(lo + hi) / 2 for lo, hi in zip([0] + CP.L_EDGES, CP.L_EDGES + [32768])]
    dk_plug = [float(lam[lb] * (cm.d(key[0], key[1], rows_, L) + cm.v(r_mean + gamma, L) - cm.v(r_mean, L))) for lb, L in enumerate(Ls)]
    gate_corr = MG.Gate(base, th_corr, 2)
    score = lambda sel, pol: PL.ratio_ci(PL.speeds(sel, pol, cm, catchup=CP.CATCHUP), PL.speeds(sel, fixed, cm, catchup=CP.CATCHUP))
    rep = {"base": str(base), "theta_gate_direct": th_gate, "theta_corrected": th_corr, "points": int(len(pts)),
           "points_off_trace": int(len(pts) - len(fin)), "by_margin_decile": by_dec,
           "lambda_dk_plugin_by_L": dk_plug, "gamma_plugin": gamma,
           "corrected_vs_fixed": score(tune, gate_corr)}

    half_a, half_b = tune[0::2], tune[1::2]
    cross = {"combined": [], "gate": [], "table": [], "fixed": []}
    for fit_on, test in ((half_a, half_b), (half_b, half_a)):
        spec_t, pol_t = CP.fit_table(fit_on, cm, [R.Action(m=m) for m in CP.COPY_M] +
                                     [R.Action(m=m, passes=p, cap=c, drafter=key) for m in CP.GRID_M for p in CP.GRID_P for c in CP.GRID_T],
                                     base, 2, 6)
        th_c = fit_combined(fit_on, cm, spec_t, thetas)
        th_g = MG.fit_theta(fit_on, cm, base, 2, thetas)
        cross["combined"] += PL.speeds(test, PL.TablePolicy(combined_spec(spec_t, th_c)), cm, catchup=CP.CATCHUP)
        cross["gate"] += PL.speeds(test, MG.Gate(base, th_g, 2), cm, catchup=CP.CATCHUP)
        cross["table"] += PL.speeds(test, pol_t, cm, catchup=CP.CATCHUP)
        cross["fixed"] += PL.speeds(test, fixed, cm, catchup=CP.CATCHUP)
    rep["crossfit"] = {"combined_vs_fixed": PL.ratio_ci(cross["combined"], cross["fixed"]),
                       "combined_vs_gate": PL.ratio_ci(cross["combined"], cross["gate"]),
                       "gate_vs_fixed": PL.ratio_ci(cross["gate"], cross["fixed"]),
                       "table_vs_fixed": PL.ratio_ci(cross["table"], cross["fixed"])}
    th_full = fit_combined(tune, cm, tab, thetas)
    spec = combined_spec(tab, th_full)
    spec.update({"id": f"tg_{a.dev}", "note": "table cells (drafter passes lowered to 1, max_passes 2) with margin_stop by direct search"})
    os.makedirs(a.out, exist_ok=True)
    json.dump(spec, open(os.path.join(a.out, f"policy_{a.dev}_tg.json"), "w"), indent=1)
    rep["combined_in_sample_vs_fixed"] = score(tune, PL.TablePolicy(spec))
    rep["theta_combined"] = th_full
    json.dump(rep, open(os.path.join(OUT, f"gate_rule_{a.dev}.json"), "w"), indent=1)

    def fmt(c):
        return f"{c['geomean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] ({c['ahead']}/{c['n']})"

    cf = rep["crossfit"]
    md = [f"{len(tune)} tuning traces with margins, drafter {key[0]} W{key[1]}, base fixed {base.m}:{base.passes}:{base.cap}, cost {a.cost} ({a.mode}).",
          "",
          f"Decision points (gate's cycle starts, stop after pass 1 vs run pass 2): {len(pts)}, of which {len(pts) - len(fin)} have pass 1 off the trace (margin unknown, never stopped). "
          "Per margin decile: measured extra tokens of pass 2 (dx), the plug-in's p(mu)(1 + kept) and the measured lambda x extra ms:", "",
          "| margin from | points | dx measured | dx plug-in | lambda dk measured |", "|---|---|---|---|---|"]
    md += [f"| {d['mu_from']:.2f} | {d['n']} | {d['dx_measured']:.3f} | {d['dx_plugin']:.3f} | {d['lambda_dk_measured']:.3f} |" for d in by_dec]
    md += ["", f"Plug-in cost lambda x (drafter pass + {gamma:.2f} verify rows) by L bin: " + ", ".join(f"{x:.3f}" for x in dk_plug) + ".",
           "", f"- Corrected rule (theta from the measured dx and dk at the decision points): {[round(x, 2) if np.isfinite(x) else 'never' for x in th_corr]}; "
           f"over fixed {fmt(rep['corrected_vs_fixed'])}; direct search {[round(x, 2) for x in th_gate]}.",
           f"- Combined (table cells + margin_stop), cross-fit on halves: over fixed {fmt(cf['combined_vs_fixed'])}; over the gate alone {fmt(cf['combined_vs_gate'])}. "
           f"Same split: gate over fixed {fmt(cf['gate_vs_fixed'])}, table over fixed {fmt(cf['table_vs_fixed'])}. In sample over fixed {fmt(rep['combined_in_sample_vs_fixed'])}."]
    write_section(f"gate_rule_{a.dev}", md, f"Margin rule: plug-in vs measured, and table + gate, {a.dev}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
