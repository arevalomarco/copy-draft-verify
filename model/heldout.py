"""Held-out runs: predicted vs measured per problem and arm, split into cost-model error and trajectory drift,
and a same-text comparison of the table with copy-only.

  uv run --python 3.11 --with numpy python model/heldout.py --runs experiments/results/cap/eval/runs \
      --cost experiments/results/cap/cost_h100_node2641.json --calibration model/out/policy/calibration_node2900.json \
      --policies model/out/policy/cap --tag cap

Per arm and problem:
  measured   the run's speedup over plain (each on its own text: runs leave the plain trajectory after ~100 tokens);
  logged     the run's own logged cycles priced by the cost model, over the plain run priced the same way: the
             cost model's error on the cycles that actually ran;
  plain      the arm replayed on the plain run's tokens (what replay predicts before the run); for a table's
             drafter cells the drafter is unknown on held-out text, so two bounds: every drafter token wrong
             (lo) and every drafter token equal to the text (hi).
Same text: copy-only (the best fixed copy arm) replayed on the table run's own tokens, priced, against the table's
logged cycles priced the same way; separates the policy from the text it happened to write. Pricing by verify
rows: measured / predicted ms of copy-only cycles by r.
"""

import argparse
import glob
import json
import math
import os

import numpy as np
import policy as PL
import replay as R
from costmodel import Cost
from data import drafter_arrays, load_dir
from prelim import ROOT, write_section

PROMPTS = os.path.join(ROOT, "h100", "data", "split_prompts.json")
# held-out prompts are text; their chat-rendered ids (h100 engine.encode_chat, Qwen3-4B tokenizer), cached once
PROMPT_IDS = os.path.join(ROOT, "model", "out", "prelim", "prompt_ids.json")


def run_of_log(r, P, drafter):
    """A replay.Run holding a run's logged cycles, for pricing. drafter: the cost grid's key for its passes."""
    c = r["cycles"]
    run = R.Run(r["id"], "", P, r["n_tokens"])
    n = len(c["pos"])
    run.pos, run.r, run.acc = list(c["pos"]), list(c["r"]), list(c["accepted"])
    run.g = list(c.get("match_len", [0] * n))
    run.passes = list(c.get("passes", [0] * n))
    run.n_copy, run.kept = list(c.get("n_copy", [0] * n)), list(c.get("n_copy_kept", [0] * n))
    run.lookups = [max(1, p) for p in run.passes]
    run.drafter = [drafter if p else None for p in run.passes]
    # MLX logs no drafter rows: each pass feeds its copies and its own token (its first pass also takes any backlog)
    rows = c.get("drafter_rows") or [nc + p for nc, p in zip(run.n_copy, run.passes)]
    catch = c.get("catchup", [0] * n)
    for k in range(n):
        k_pass = int(run.passes[k] + catch[k])
        if k_pass:
            per = rows[k] / k_pass
            run.prow_cycle += [k] * k_pass
            run.prow += [per] * k_pass
            run.psamp += [per] * k_pass
    return run


def trace_of(prompt, tokens, kind, drafter=None, fill=None):
    t = {"id": "", "kind": kind, "split": "heldout", "prompt": list(prompt), "tokens": [int(x) for x in tokens],
         "draft": {}, "dmargin": {}, "finished": "eos"}
    if drafter:
        t["draft"][drafter] = np.asarray(t["tokens"]) if fill == "hi" else np.full(len(t["tokens"]), -1)
        t["dmargin"][drafter] = np.full(len(t["tokens"]), np.inf)  # unknown on held-out text: the gate never stops
    return t


def t_quantile(p, df):
    """Student t quantile by bisection on its CDF (numerical integration; no scipy in the test environment)."""
    x = np.linspace(0, 60, 600001)
    pdf = (1 + x * x / df) ** (-(df + 1) / 2)
    half = np.concatenate([[0], np.cumsum((pdf[1:] + pdf[:-1]) / 2 * np.diff(x))])
    cdf = 0.5 + 0.5 * half / half[-1]
    return float(np.interp(p, cdf, x))


def paired_stats(vals, kinds, seed=0, n_boot=4000):
    """Per-problem ratios: geomean with a task-stratified bootstrap 95% interval, a t interval on logs, and the
    two-sided sign test p (ratio > 1 vs < 1)."""
    y, k = np.log(np.asarray(vals, dtype=float)), np.asarray(kinds)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(k == g) for g in sorted(set(kinds))]
    boot = [np.mean(np.concatenate([y[rng.choice(g, len(g))] for g in groups])) for _ in range(n_boot)]
    n, up = len(y), int((y > 0).sum())
    m = min(up, n - up)
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(m + 1)) / 2 ** n)
    h = t_quantile(0.975, n - 1) * y.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return {"geomean": float(np.exp(y.mean())), "strat_lo": float(np.exp(np.quantile(boot, 0.025))),
            "strat_hi": float(np.exp(np.quantile(boot, 0.975))), "t_lo": float(np.exp(y.mean() - h)),
            "t_hi": float(np.exp(y.mean() + h)), "ahead": up, "n": n, "sign_p": float(p)}


def gated(pol):
    return "margin_stop" in getattr(pol, "spec", {})


def put_drafts(t, src, true_dr, key, pol):
    """Copy the true drafter's arrays from src into trace t under the cost-grid key the policy replays with;
    False if src lacks them (or, for a gate, lacks the drafter's margins)."""
    has_margin = true_dr in src["dmargin"] and not np.isnan(src["dmargin"][true_dr]).all()
    if true_dr not in src["draft"] or (gated(pol) and not has_margin):
        return False
    t["draft"][key] = src["draft"][true_dr]
    if true_dr in src["dmargin"]:
        t["dmargin"][key] = src["dmargin"][true_dr]
    return True


def arm_policy(arm, pols, three_W, priced=lambda d: d):
    """(policy, drafter key) of an arm name: copy:m<k>, three:<drafter>:m:p:t, adaptive:<policy id>[@<drafter>].
    priced maps the drafter to the cost grid's key, which the policy replays and is priced with; look up drafter
    arrays by the unpriced key (put_drafts)."""
    p = arm.split(":")
    if p[0] == "copy":
        return R.fixed(R.Action(m=int(p[1][1:]))), None
    if p[0] == "three":
        dr = priced((p[1], three_W))
        m, k, t = map(int, p[2:5])
        return R.fixed(R.Action(m, k, t, dr)), dr
    name, _, other = p[1].partition("@")
    spec = next((s for s in pols.values() if s.get("id") == name), None)
    if spec is None:
        return None, None
    dr = priced((other or spec["drafter"], spec["W"]))
    spec = dict(spec, drafter=dr[0])
    return PL.TablePolicy(spec), dr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--cost", required=True)
    ap.add_argument("--calibration", default="")
    ap.add_argument("--policies", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", default="table")
    ap.add_argument("--catchup", type=int, default=R.H100_CATCHUP)
    ap.add_argument("--tuning", default="", help="tuning trace dir: also apply the best-fixed rule (fixed_h100.json's two "
                    "arms, replay-predicted on tuning under this grid)")
    ap.add_argument("--fixed", default="fixed_h100.json", help="fixed-settings file in --policies")
    ap.add_argument("--drafts", default="", help="dir of teacher-forced drafter arrays on run texts: <arm dir>/<problem>.npz")
    a = ap.parse_args()
    off = json.load(open(a.calibration))["offsets_ms"] if a.calibration else 0.0
    cm = Cost(a.cost, mode=a.mode, host_offset=off)
    ids_of = json.load(open(PROMPT_IDS))
    prompts = {x["id"]: dict(x, prompt_ids=ids_of[x["id"]]) for x in json.load(open(PROMPTS))}
    pols = {os.path.basename(f): json.load(open(f)) for f in glob.glob(os.path.join(a.policies, "policy_*.json"))}
    three_W = json.load(open(os.path.join(a.policies, a.fixed)))["three"]["W"]

    def priced(dr):  # a drafter the grid lacks (L10lc on node2641) is priced as the 10-layer drafter of the same window
        return dr if dr is None or dr in cm._d else ("L10", dr[1])
    arms = sorted(d for d in os.listdir(a.runs) if not d.startswith("plain"))
    name = {d: json.load(open(sorted(glob.glob(os.path.join(a.runs, d, "*.json")))[0]))["arm"] for d in arms}
    load = lambda arm, pid: json.load(open(os.path.join(a.runs, arm, pid + ".json")))
    toks = lambda arm, pid: np.load(os.path.join(a.runs, arm, pid + ".tokens.npy"))
    ids = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(a.runs, "plain", "*.json")))
    rep = {"cost": a.cost, "calibration": a.calibration, "rows": [], "same_text": [], "by_r": {}}
    if a.tuning:
        fx = json.load(open(os.path.join(a.policies, a.fixed)))
        tune = [t for t in load_dir(a.tuning) if t["split"] == "tuning"]
        sp = {k: PL.speeds(tune, PL.TablePolicy(v), cm, catchup=a.catchup) for k, v in fx.items()}
        rep["best_fixed_rule"] = {"tuning_speedup": {k: PL.geomean([x["speedup"] for x in v]) for k, v in sp.items()},
                                  "three_over_copy": PL.ratio_ci(sp["three"], sp["copy"])}
        rep["best_fixed_rule"]["best"] = max(sp, key=lambda k: rep["best_fixed_rule"]["tuning_speedup"][k])
    def run_drafts(d, pid):
        """Teacher-forced drafter arrays on run d's own tokens (--drafts/<arm dir>/<pid>.npz), or None."""
        f = os.path.join(a.drafts, d, pid + ".npz") if a.drafts else ""
        if not os.path.exists(f):
            return None
        z = np.load(f)
        assert "tokens" in z.files and np.array_equal(z["tokens"], toks(d, pid)), f"{f}: tokens differ from the run's (stale after a rerun?)"
        draft, dmargin = drafter_arrays(z)
        return {"draft": draft, "dmargin": dmargin}

    def replay_on(d_pol, d_text, pid, P, pr):
        """Predicted ms of arm d_pol's policy replayed on arm d_text's tokens; None if its drafter is unknown there."""
        pol, dr = arm_policy(name[d_pol], pols, three_W, priced)
        true_dr = arm_policy(name[d_pol], pols, three_W)[1]
        t = trace_of(pr["prompt_ids"], toks(d_text, pid), pr["kind"])
        if pol is None:
            return None
        if dr is not None:
            src = run_drafts(d_text, pid)
            if src is None or not put_drafts(t, src, true_dr, dr, pol):
                return None
        return float(R.price(R.replay(t, pol, catchup=a.catchup), cm).sum())

    def same_text(pid, P, pr, d_a, d_b):
        """Adaptive arm d_a against fixed arm d_b: measured (the runs' speedups, different texts); on d_a's text
        (forward: d_b replayed there against d_a's logged cycles, both priced; also against d_a's measured time); on
        d_b's text (reverse: d_b's logged cycles against d_a replayed there, both priced); both divided by the pricing
        bias (each arm's logged price / measured time on its own text, b's over a's)."""
        if not all(os.path.exists(os.path.join(a.runs, d, pid + ".json")) for d in (d_a, d_b)):
            return None
        ra, rb = load(d_a, pid), load(d_b, pid)
        if "speedup_vs_plain" not in ra or "speedup_vs_plain" not in rb:
            return None
        ms_a, ms_b = float(np.sum(ra["cycles"]["ms"])), float(np.sum(rb["cycles"]["ms"]))
        fwd, rev = replay_on(d_b, d_a, pid, P, pr), replay_on(d_a, d_b, pid, P, pr)
        logged = {d: float(R.price(run_of_log(r, P, priced(arm_policy(name[d], pols, three_W, priced)[1])), cm).sum())
                  for d, r in ((d_a, ra), (d_b, rb))}
        bias = (logged[d_b] / ms_b) / (logged[d_a] / ms_a)  # both priced = same-text truth x bias, if each arm's error carries over
        return {"problem": pid, "kind": pr["kind"], "arm": name[d_a], "baseline": name[d_b],
                "n_tokens": ra["n_tokens"], "baseline_n_tokens": rb["n_tokens"],
                "measured": ra["speedup_vs_plain"] / rb["speedup_vs_plain"],
                "forward": fwd / ms_a if fwd else None, "forward_model": fwd / logged[d_a] if fwd else None,
                "pricing_bias": bias, "forward_model_corrected": fwd / logged[d_a] / bias if fwd else None,
                "reverse": logged[d_b] / rev / bias if rev else None,
                "both_texts": float(np.sqrt(fwd / logged[d_a] * logged[d_b] / rev)) / bias if fwd and rev else None}

    # held-out traces on the plain run's tokens with teacher-forced drafter arrays: replay predicts the arm exactly there
    held = {t["id"]: t for t in load_dir(a.tuning) if t["split"] == "heldout"} if a.tuning else {}
    by_r = {}
    for pid in ids:
        pr = prompts[pid]
        P = len(pr["prompt_ids"])
        plain = load("plain", pid)
        if "cycles" not in plain:
            continue
        plain_tok = toks("plain", pid)
        plain_pred_ms = float(cm.plain(np.arange(P, P + len(plain_tok), dtype=float)).sum())
        for arm in arms:
            f = os.path.join(a.runs, arm, pid + ".json")
            if not os.path.exists(f):
                continue
            r = load(arm, pid)
            if "speedup_vs_plain" not in r:  # run still being written
                continue
            pol, dr = arm_policy(name[arm], pols, three_W, priced)
            run = run_of_log(r, P, priced(dr))
            logged_ms = float(R.price(run, cm).sum())
            row = {"problem": pid, "kind": pr["kind"], "arm": name[arm], "n_tokens": r["n_tokens"], "measured": r["speedup_vs_plain"],
                   "logged": (r["n_tokens"] / logged_ms) / (len(plain_tok) / plain_pred_ms),
                   "ms_measured_over_logged": float(np.sum(r["cycles"]["ms"])) / logged_ms}
            ht = held.get(pid)
            if pol is not None and ht is not None and list(ht["tokens"]) == [int(x) for x in plain_tok]:
                t = trace_of(ht["prompt"], ht["tokens"], pr["kind"])
                if dr is None or put_drafts(t, ht, arm_policy(name[arm], pols, three_W)[1], dr, pol):
                    row["plain_pred"] = R.summary(R.replay(t, pol, catchup=a.catchup), cm)["speedup"]
            if pol is not None:
                bounds = []
                for fill in (("lo", "hi") if dr else (None,)):
                    t = trace_of(pr["prompt_ids"], plain_tok, pr["kind"], dr, fill)
                    bounds.append(R.summary(R.replay(t, pol, catchup=a.catchup), cm)["speedup"])
                row["plain_lo"], row["plain_hi"] = min(bounds), max(bounds)
            rep["rows"].append(row)
            if name[arm].startswith("copy"):
                c = r["cycles"]
                pred = R.price(run, cm)
                for rr, m, pp in zip(c["r"], c["ms"], pred):
                    by_r.setdefault(int(rr), [0.0, 0.0, 0])
                    by_r[int(rr)][0] += m
                    by_r[int(rr)][1] += pp
                    by_r[int(rr)][2] += 1
        for arm in arms:
            if not name[arm].startswith("adaptive"):
                continue
            for base in arms:
                if base == arm or name[base].startswith("adaptive"):
                    continue
                st = same_text(pid, P, pr, arm, base)
                if st:
                    rep["same_text"].append(st)
    rep["by_r"] = {r: {"n": v[2], "measured_over_predicted": v[0] / v[1]} for r, v in sorted(by_r.items())}
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "prelim", f"heldout_{a.tag}.json")

    md = [f"Runs {a.runs}; cost {a.cost}" + (f" + offsets {a.calibration}" if a.calibration else "") + ". Speedup over plain per problem "
          "(each run on its own text). logged = the run's logged cycles priced by the cost model; plain = the arm replayed on the plain "
          "run's tokens (lo-hi: drafter cells with every drafter token wrong / right).", "",
          "| problem | arm | tokens | measured | logged | plain replay | plain replay, real drafts |", "|---|---|---|---|---|---|---|"]
    for x in rep["rows"]:
        pl = "" if "plain_lo" not in x else (f"{x['plain_lo']:.3f}" if abs(x["plain_hi"] - x["plain_lo"]) < 5e-4 else f"{x['plain_lo']:.3f}-{x['plain_hi']:.3f}")
        real = f"{x['plain_pred']:.3f}" if "plain_pred" in x else ""
        md.append(f"| {x['problem']} | {x['arm']} | {x['n_tokens']} | {x['measured']:.3f} | {x['logged']:.3f} | {pl} | {real} |")
    md += ["", "Per arm, out of sample: replay on the held-out plain traces (real drafter arrays) and logged-cycle pricing "
           "against measured, geometric mean (rms log error) over problems:", "",
           "| arm | problems | measured | plain replay, real drafts | predicted / measured (rms) | logged / measured (rms) |",
           "|---|---|---|---|---|---|"]
    for arm in sorted({x["arm"] for x in rep["rows"]}):
        s_ = [x for x in rep["rows"] if x["arm"] == arm]
        g = lambda v: float(np.exp(np.mean(np.log(v))))
        rms = lambda v: float(np.sqrt(np.mean(np.square(np.log(v)))))
        lm = [x["logged"] / x["measured"] for x in s_]
        pp = [x for x in s_ if "plain_pred" in x]
        pm = [x["plain_pred"] / x["measured"] for x in pp]
        pred = f"{g([x['plain_pred'] for x in pp]):.3f}" if pp else "-"
        pe = f"{g(pm):.3f} ({rms(pm):.3f})" if pp else "-"
        md.append(f"| {arm} | {len(s_)} | {g([x['measured'] for x in s_]):.3f} | {pred} | {pe} | {g(lm):.3f} ({rms(lm):.3f}) |")
    def ci(vals):
        x = [{"id": i, "speedup": v} for i, v in vals]
        return PL.ratio_ci(x, [{"id": i, "speedup": 1.0} for i, _ in vals]) if x else None

    def fmt(c):
        return "-" if c is None else f"{c['geomean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] ({c['ahead']}/{c['n']})"

    md += ["", "Same-text ratios (adaptive over fixed baseline). forward = the baseline replayed on the adaptive run's tokens "
           "against the adaptive run's measured time; both priced = against its logged cycles priced (headline: cancels a "
           "cost-model error common to all cycles); reverse = the baseline's logged cycles priced against the adaptive "
           "policy replayed on the baseline run's tokens (both priced, bias-corrected); both texts = geometric mean of the corrected "
           "forward and reverse; '-' where the replayed policy's drafter has no arrays on that text.", "",
           "| problem | adaptive | baseline | tokens (adaptive / baseline) | measured (different texts) | forward | both priced | reverse |",
           "|---|---|---|---|---|---|---|---|"]
    f3 = lambda v: "-" if v is None else f"{v:.3f}"
    for x in rep["same_text"]:
        md.append(f"| {x['problem']} | {x['arm']} | {x['baseline']} | {x['n_tokens']} / {x['baseline_n_tokens']} | {x['measured']:.3f} | "
                  f"{f3(x['forward'])} | {f3(x['forward_model'])} | {f3(x['reverse'])} |")
    rep["same_text_summary"] = {}
    md += ["", "Bootstrap over problems (geometric mean [95%], problems ahead):", "",
           "| adaptive | baseline | problems | measured (pre-registered) | forward | both priced | pricing bias | both priced, bias-corrected | reverse, bias-corrected | both texts |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted({(x["arm"], x["baseline"]) for x in rep["same_text"]}):
        for k in ("all", "math", "code"):
            s_ = [x for x in rep["same_text"] if (x["arm"], x["baseline"]) == key and (k == "all" or x["kind"] == k)]
            if not s_:
                continue
            row = {m: ci([(x["problem"], x[m]) for x in s_ if x[m]])
                   for m in ("measured", "forward", "forward_model", "pricing_bias", "forward_model_corrected", "reverse", "both_texts")}
            if k == "all":
                row["stats"] = {m: paired_stats([x[m] for x in s_ if x[m]], [x["kind"] for x in s_ if x[m]])
                                for m in ("measured", "forward_model_corrected", "reverse", "both_texts") if all(x[m] for x in s_)}
            rep["same_text_summary"][f"{key[0]} / {key[1]} / {k}"] = row
            md.append(f"| {key[0]} | {key[1]} | {k} | {fmt(row['measured'])} | {fmt(row['forward'])} | {fmt(row['forward_model'])} | "
                      f"{fmt(row['pricing_bias'])} | {fmt(row['forward_model_corrected'])} | {fmt(row['reverse'])} | {fmt(row['both_texts'])} |")
    # both arms replayed on the same held-out plain trace with real drafter arrays: same text, both modeled
    pred = {(x["arm"], x["problem"]): x for x in rep["rows"] if "plain_pred" in x}
    pred_arms = sorted({x for x, _ in pred})
    rep["plain_text_replay_ratios"] = {}
    md += ["", "Same text, both replayed on the held-out plain trace (real drafter arrays):", "",
           "| arm | baseline | problems | ratio |", "|---|---|---|---|"]
    for x in pred_arms:
        for y in pred_arms:
            if x == y or x.startswith("copy") or y.startswith("adaptive") or (x.startswith("three") and not y.startswith("copy")):
                continue
            for k in ("all", "math", "code"):
                ps = [p for (u, p) in pred if u == x and (y, p) in pred and (k == "all" or pred[(x, p)]["kind"] == k)]
                if not ps:
                    continue
                c = PL.ratio_ci([{"id": p, "speedup": pred[(x, p)]["plain_pred"]} for p in ps],
                                [{"id": p, "speedup": pred[(y, p)]["plain_pred"]} for p in ps])
                rep["plain_text_replay_ratios"][f"{x} / {y} / {k}"] = {m: c[m] for m in ("geomean", "lo", "hi", "ahead", "n")}
                md.append(f"| {x} | {y} | {k} | {fmt(c)} |")
    md += ["", "Task-stratified bootstrap, t interval on logs and sign test (all problems):", "",
           "| adaptive | baseline | estimator | geomean | stratified 95% | t 95% | ahead | sign p |", "|---|---|---|---|---|---|---|---|"]
    for key, row in rep["same_text_summary"].items():
        for m, st in row.get("stats", {}).items():
            md.append(f"| {key.split(' / ')[0]} | {key.split(' / ')[1]} | {m} | {st['geomean']:.3f} | [{st['strat_lo']:.3f}, {st['strat_hi']:.3f}] | "
                      f"[{st['t_lo']:.3f}, {st['t_hi']:.3f}] | {st['ahead']}/{st['n']} | {st['sign_p']:.4f} |")
    json.dump(rep, open(out, "w"), indent=1)
    md += ["", "Copy-only cycles, measured / predicted ms by verify rows r: " +
           ", ".join(f"r={r} {v['measured_over_predicted']:.3f} (n={v['n']})" for r, v in rep["by_r"].items() if v["n"] >= 50) + "."]
    if "best_fixed_rule" in rep:
        b = rep["best_fixed_rule"]
        md += ["", f"Best-fixed rule under this grid (tuning replay): copy {b['tuning_speedup']['copy']:.3f}, three-level "
               f"{b['tuning_speedup']['three']:.3f} (three / copy {b['three_over_copy']['geomean']:.3f} [{b['three_over_copy']['lo']:.3f}, "
               f"{b['three_over_copy']['hi']:.3f}], {b['three_over_copy']['ahead']}/{b['three_over_copy']['n']}): best fixed = {b['best']}."]
    write_section(f"heldout_{a.tag}", md, f"Held-out runs, {a.tag}: predicted vs measured")
    print("\n".join(md))


if __name__ == "__main__":
    main()
