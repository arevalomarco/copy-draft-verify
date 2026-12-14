"""PRELIMINARY dry run on the data that existed before the trace captures. Writes model/out/prelim/.

It needs the outputs of two earlier cluster runs that are not in this repository (experiments/results/R/A and
experiments/results/H_pos), so it documents how the first estimates were made rather than something a fresh
clone can rerun.

Traces: 12 plain traces an earlier SGLang run made on the H100 (up to 29K tokens; SGLang's sampler, so copy
statistics only) and the 32 laptop plain traces (24 bench + 8 dev, 2,500 tokens, M3 Pro). AIME 2024 train/val
problems ('unused' in shared/split.json) are dropped.
Costs (FORMATS.md section 2 files synthesized here, also written out):
  m3pro  mlx/out/superrun/cost_m3pro.json (the measured laptop grid); verify priced at the next measured row
         count (the kernel steps sit between measured counts: 4/6/8 cost the same, 12/16, 24/32).
  h100   experiments/results/cap/cost_h100_<node>.json when it exists; before that, synthesized for the engine
         in h100/engine.py from an earlier run of the fixed-setting decoder on two problems
         (experiments/results/H_pos): plain(L) fitted to the 1,024-token timing
         marks, v(r, L) = plain(L) + delta (r - 1) with delta from the 1- and 8-row passes at 4K (linear past
         8 rows: an assumption), host overhead per copy cycle calibrated on the copy_m8 runs.
Policies: copy drafts only (no drafter arrays exist yet): best fixed m and the threshold policy, both fitted on
tuning problems, compared per problem on held-out problems.

  uv run --python 3.11 --with numpy --with transformers --with jinja2 python model/prelim.py
"""

import datetime
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import policy as PL  # noqa: E402
import replay as R  # noqa: E402
import stats as S  # noqa: E402
from costmodel import Cost  # noqa: E402
from data import ROOT, load_dir, load_jobA, split_of  # noqa: E402

OUT = os.path.join(HERE, "out", "prelim")
FIXED_M = (1, 2, 3, 4, 6, 8, 12, 16)
MODE = {"h100": "table", "m3pro": "table_ceil"}  # the H100 file is linear by construction; the laptop's has steps
LGRID = (512, 1024, 2048, 4096, 8192, 16384, 24576, 32768)
RGRID = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)


def m3pro_cost():
    c = json.load(open(os.path.join(ROOT, "mlx", "out", "superrun", "cost_m3pro.json")))
    c["note"] = "measured grid mlx/out/superrun/cost_m3pro.json (attn auto), priced by table with the next measured row count's cost"
    return c


def h100_cost():
    """The measured grid from the capture job when it exists, else the synthesized one below."""
    real = sorted(glob.glob(os.path.join(ROOT, "experiments", "results", "cap", "cost_h100_*.json")))
    if real:
        c = json.load(open(real[-1]))
        c["note"] = f"measured grid {os.path.relpath(real[-1], ROOT)} (job cap), priced by linear table"
        return c
    return h100_cost_synth()


def h100_cost_synth():
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ROOT, "experiments", "results", "H_pos", "three", "*.json")))]
    xs, ys = [], []
    for d in runs:
        t = np.diff([0.0] + d["plain_marks"]) * 1e3 / 1024
        xs += [d["prompt_len"] + 1024 * (k + 0.5) for k in range(len(t))]
        ys += t.tolist()
    c1, c0 = np.polyfit(xs, ys, 1)
    p4k = [json.load(open(f))["pass_ms_at_4k"] for f in glob.glob(os.path.join(ROOT, "h100", "out", "L1[04]", "three", "*.json"))]
    delta = float(np.median([(p["target_8row_ms"] - p["target_1row_ms"]) / 7 for p in p4k]))
    plain = lambda L: c0 + c1 * L  # noqa: E731
    verify = [{"r": r, "L": L, "ms": plain(L) + delta * (r - 1)} for L in LGRID for r in RGRID]
    host = []
    for f in glob.glob(os.path.join(ROOT, "h100", "out", "L1[04]", "three", "*.json")):
        d = json.load(open(f))
        cm = d["runs"]["copy_m8"]
        L = d["prompt_len"] + cm["N"] / 2
        ms = 1e3 * cm["N"] / cm["tok_s"] / cm["passes"]
        host.append(ms - (plain(L) + delta * (cm["rows_per_pass"] - 1)))
    return {"device": "h100", "node": "prelim", "versions": {"engine": "h100/engine.py, graph"}, "verify": verify,
            "plain": [{"L": L, "ms": plain(L)} for L in LGRID],
            "overhead": [{"what": "host_per_cycle", "ms": max(0.0, float(np.median(host)))}],
            "note": (f"PRELIMINARY: plain(L) = {c0:.3f} + {c1 * 1e3:.4f} ms per 1K tokens (H_pos timing marks); "
                     f"delta = {delta:.4f} ms per extra row (1- vs 8-row pass at 4K, linear past 8 rows assumed); "
                     f"host per copy cycle beyond the plain step {np.median(host):+.3f} ms (median over {len(host)} copy_m8 runs; used as 0)")}


def laptop_traces():
    from transformers import AutoTokenizer

    sys.path.insert(0, os.path.join(ROOT, "mlx"))
    import traces as MT

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    sp = split_of()
    return [{"id": t["id"], "kind": t["kind"], "split": sp.get(t["id"], "dev" if t["set"] == "dev" else None),
             "prompt": list(t["prompt"]), "tokens": list(t["gen"]), "draft": {}, "finished": "cap", "source": "mlx/data"}
            for t in MT.load_traces(tok)]


def laptop_measured():
    """Measured copy-only speedups of the dev prompts (mlx/out/decoder3_stock, M3 Pro, stock attention)."""
    out = {}
    for f in glob.glob(os.path.join(ROOT, "mlx", "out", "decoder3_stock", "*.json")):
        d = json.load(open(f))
        out[d["id"]] = {k: v["speedup"] for k, v in d["runs"].items() if k.startswith("copy_m")}
    return out


def m_tables(pol, cost, edges):
    """m*(g) per position bin, at the bin's middle context."""
    out = {}
    for b in range(len(edges) - 1):
        L = (edges[b] + edges[b + 1]) / 2
        out[f"{edges[b]}-{edges[b + 1]}"] = list(pol.table(b, L)[1:])
    return out


def compact(stats):
    """Drop the per-bin x g survival arrays from the markdown-facing summary (kept in the JSON)."""
    return {k: v for k, v in stats.items() if k != "surv_by_bin_g"}


def fmt(ci, i=None, k=None):
    e, lo, hi = (np.array(ci[x]) for x in ("est", "lo", "hi"))
    if i is not None:
        e, lo, hi = e[i], lo[i], hi[i]
    if k is not None:
        e, lo, hi = e[k], lo[k], hi[k]
    return f"{float(e):.3f} [{float(lo):.3f}, {float(hi):.3f}]"


def load_sets():
    """Trace sets that exist now; AIME 2024 train/val ('unused') dropped. m3pro_long: the laptop's 8,000-token traces."""
    A = os.path.join(ROOT, "experiments", "results", "R", "A")
    sets = {"h100_sglang": load_jobA(os.path.join(A, "plain_t0.6", "requests.jsonl"), os.path.join(A, "prompts.jsonl")),
            "m3pro": laptop_traces()}
    new = load_dir(os.path.join(ROOT, "mlx", "out", "superrun", "traces"))
    if new:
        sets["m3pro_long"] = new
    return {k: [t for t in v if t["split"] != "unused"] for k, v in sets.items()}


def write_section(name, lines, title):
    """Replace (or append) one dated section of the local notes file prelim.md, leaving the others."""
    path = os.path.join(OUT, "prelim.md")
    txt = open(path).read() if os.path.exists(path) else "# PRELIMINARY results from model/ (dry runs before the full captures)\n"
    start, end = f"<!-- section:{name} -->", f"<!-- end:{name} -->"
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    body = f"{start}\n## {title} ({stamp})\n\n" + "\n".join(lines) + f"\n{end}"
    if start in txt:
        txt = txt[:txt.index(start)] + body + txt[txt.index(end) + len(end):]
    else:
        txt = txt.rstrip("\n") + "\n\n" + body + "\n"
    open(path, "w").write(txt)


def main():
    os.makedirs(OUT, exist_ok=True)
    sets = load_sets()
    sets.pop("m3pro_long", None)
    costs = {"h100": h100_cost(), "m3pro": m3pro_cost()}
    md = ["Everything here is preliminary: H100 traces are SGLang samples (copy statistics valid, not the PyTorch "
          "engine's trajectory), laptop traces stop at 2,500 tokens, the H100 costs are job cap's measured grid (synthesized before it existed), and "
          "the traces here carry no drafter arrays, so only copy drafts are priced. "
          "Intervals are 95% bootstrap over problems.", ""]
    fits = {}
    for dev, c in costs.items():
        if dev == "h100" and c["note"].startswith("PRELIMINARY"):
            json.dump(c, open(os.path.join(OUT, "cost_h100_prelim.json"), "w"), indent=1)
        cm = Cost(c)
        fits[dev] = cm.report
        rep = cm.report["verify"]
        worst = max(rep["cells"], key=lambda x: abs(x["fit_rel_err"]))
        md.append(f"- cost {dev}: {c['note']}. Verify fit: steps at r = {rep['steps']}, held-out rms {rep['cv_rms']:.2%} "
                  f"(table interpolation {rep['table_cv_rms']:.2%}), worst cell r = {worst['r']}, L = {worst['L']}: "
                  f"{worst['fit_rel_err']:+.1%}; form {rep['form']}.")
    json.dump(fits, open(os.path.join(OUT, "cost_fits.json"), "w"), indent=1)
    md.append("")

    # copy statistics
    allstats = {}
    md += ["### Copy statistics (all generated positions)", "",
           "S_k = P(first k copied tokens right | hit). Loop = inside a period-p stretch of 3+ periods and >= 32 tokens "
           "(model/data.py loops), repeats only.", "",
           "| traces | kind | problems | tokens | hit rate | loop share | S_1 | S_4 | S_8 | S_1 outside loops | S_1 in loops |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, trs in sets.items():
        allstats[name] = {}
        for kind in ("math", "code", "all"):
            sel = [t for t in trs if kind == "all" or t["kind"] == kind]
            st = S.copy_stats(sel)
            if st is None:
                continue
            allstats[name][kind] = st

            def pooled_s(part, k):
                # survival pooled over g, weighted by the match-length distribution
                surv, dist = np.array(st[part]["surv_by_g"]["est"]), np.array(st[part]["match_len_dist"]["est"])
                return float(np.nansum(surv[1:, k] * dist))

            hit_all = np.array(st["all"]["hit_by_bin"]["est"])
            md.append(f"| {name} | {kind} | {st['problems']} | {st['tokens']:,} | {np.nanmean(hit_all):.3f} | "
                      f"{fmt(st['loop_share'])} | {pooled_s('all', 0):.3f} | {pooled_s('all', 3):.3f} | {pooled_s('all', 7):.3f} | "
                      f"{pooled_s('no_loop', 0):.3f} | {pooled_s('loop', 0):.3f} |")
    json.dump(allstats, open(os.path.join(OUT, "copy_stats.json"), "w"))
    md += ["", "Survival S_1 by match length g (all traces of the set, outside loops), with intervals:", "",
           "| traces | g=1 | g=2 | g=3 | g=4 | g=6 | g=8 |", "|---|---|---|---|---|---|---|"]
    for name in sets:
        st = allstats[name]["all"]["no_loop"]["surv_by_g"]
        md.append(f"| {name} | " + " | ".join(fmt(st, g, 0) for g in (1, 2, 3, 4, 6, 8)) + " |")
    md += ["", "S_1 by position bin (generated tokens; all g; H100 SGLang traces, outside loops / in loops):", ""]
    st = allstats["h100_sglang"]["all"]
    edges = st["edges"]
    md += ["| bin | hit rate | S_1 outside loops | S_1 in loops |", "|---|---|---|---|"]
    for b in range(len(edges) - 1):
        nl, lp = np.array(st["no_loop"]["surv_by_bin_g"]["est"])[b, 1:, 0], np.array(st["loop"]["surv_by_bin_g"]["est"])[b, 1:, 0]
        dist = np.array(st["all"]["match_len_dist"]["est"])
        md.append(f"| {edges[b]}-{edges[b + 1]} | {fmt(st['all']['hit_by_bin'], b)} | {np.nansum(nl * dist):.3f} | "
                  f"{np.nansum(np.nan_to_num(lp) * dist):.3f} |")
    md.append("")

    # copy-only policies
    res = {}
    md += ["### Copy-only: best fixed m vs threshold policy (fitted on tuning, compared on held-out)", "",
           "| traces | cost | tuning / held-out | best fixed m (tuning) | fixed speedup, held-out | threshold speedup, held-out | "
           "threshold / fixed per problem, held-out | ahead | in-sample (tuning) gain |",
           "|---|---|---|---|---|---|---|---|---|"]
    for tname, trs in sets.items():
        tune = [t for t in trs if t["split"] == "tuning"]
        held = [t for t in trs if t["split"] == "heldout"]
        for dev in costs:
            if tname == "m3pro" and dev == "h100":
                continue
            cm = Cost(costs[dev], mode=MODE[dev])
            mmax = 16
            best, grid = PL.best_fixed(tune, cm, [R.Action(m=m) for m in FIXED_M if m <= mmax])
            pol, log = PL.fit_copy(tune, cm, best, mmax=mmax)
            pol_w, _ = PL.fit_copy(tune, cm, best, mmax=mmax, rule="while")
            ins = PL.paired(tune, pol, R.fixed(best), cm)
            out = PL.paired(held, pol, R.fixed(best), cm)
            out_w = PL.paired(held, pol_w, R.fixed(best), cm)
            gm = lambda xs: PL.geomean([x["speedup"] for x in xs])  # noqa: E731
            key = f"{tname}|{dev}"
            res[key] = {"best_fixed_m": best.m, "fixed_grid_tuning": {str(a.m): v for a, v in grid.items()},
                        "dinkelbach_log": log, "m_star": m_tables(pol, cm, S.EDGES), "m_star_while": m_tables(pol_w, cm, S.EDGES),
                        "heldout": {k: v for k, v in out.items() if k not in ("a", "b")},
                        "heldout_while": {k: v for k, v in out_w.items() if k not in ("a", "b")},
                        "tuning": {k: v for k, v in ins.items() if k not in ("a", "b")},
                        "heldout_speed": {"threshold": gm(out["a"]), "fixed": gm(out["b"])},
                        "heldout_bins": {"threshold": [s["bins"] for s in out["a"]], "fixed": [s["bins"] for s in out["b"]]}}
            md.append(f"| {tname} | {dev} | {len(tune)} / {len(held)} | {best.m} | {gm(out['b']):.3f} | {gm(out['a']):.3f} | "
                      f"{out['geomean']:.3f} [{out['lo']:.3f}, {out['hi']:.3f}] | {out['ahead']}/{out['n']} | "
                      f"{ins['geomean']:.3f} [{ins['lo']:.3f}, {ins['hi']:.3f}] |")
    json.dump(res, open(os.path.join(OUT, "copy_policy.json"), "w"), indent=1)
    md += ["", "Rate-optimal m*(g) per position bin (g = 1..8), threshold policy fitted on tuning. m* jumps to 7 or 15 "
           "on the laptop because verify rows are bucketed: r = 4, 6, 8 cost the same, as do 12 and 16 and 24 and 32, so "
           "once the first row of a bucket is paid for the rest of it is free and m + 1 goes to the top of the bucket. "
           "This is the policy using the measured steps, not noise. The H100 file is linear in r (synthesized), so no "
           "bucketing there.", ""]
    for key, r in res.items():
        md.append(f"- {key}: " + "; ".join(f"{b}: {m}" for b, m in r["m_star"].items()))
    md.append("")

    # laptop validation: predicted vs measured copy-only speedup on the dev prompts
    meas = laptop_measured()
    cm = Cost(costs["m3pro"], mode="table_ceil")
    dev_tr = {t["id"]: t for t in sets["m3pro"] if t["split"] == "dev"}
    rows = []
    for pid, runs in sorted(meas.items()):
        if pid not in dev_tr:
            continue
        for k, sp in sorted(runs.items()):
            m = int(k.split("m")[-1])
            pred = R.summary(R.replay(dev_tr[pid], R.fixed(R.Action(m=m))), cm)["speedup"]
            rows.append((pid, m, sp, pred))
    if rows:
        err = np.array([p / s - 1 for _, _, s, p in rows])
        md += ["### Check: predicted vs measured copy-only speedup (laptop dev prompts; measured with stock attention in mlx/out/decoder3_stock, priced with the attn-auto grid and its overheads)", "",
               f"{len(rows)} runs: mean predicted/measured - 1 = {err.mean():+.1%}, max |error| {np.abs(err).max():.1%}. "
               "Predictions use the plain trajectory; measured runs drift from it after the first multi-row near-tie.", ""]
        json.dump([{"id": a, "m": b, "measured": c, "predicted": d} for a, b, c, d in rows], open(os.path.join(OUT, "check_laptop.json"), "w"), indent=1)
    write_section("copy", md, "Copy-only statistics and policies")
    print("\n".join(md))


if __name__ == "__main__":
    main()
