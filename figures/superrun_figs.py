"""Every figure, generated table and number of the report (its LaTeX source is not in this repository).

  uv run --with numpy --with matplotlib python figures/superrun_figs.py --out <dir>

Writes <out>/numbers.tex (one macro per number, read as \\V{key}; a key with no value prints a red
"pending: key"), <out>/figs/*.pdf and <out>/figs/tab_*.tex. Every value is read from a result file in this
repository; the SOURCES list says which. A result that has not landed yet (held-out runs, laptop position
runs, laptop policy) leaves its keys undefined and its figure or table as a marked placeholder, so rerunning
after new results land updates every document. Per-trace copy and drafter counts are cached in
figures/.cache/ (keyed by trace file size and mtime; gitignored, outside <out>).
"""

import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))

import matplotlib  # noqa: E402

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

R = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
SOURCES = {
    "cost_h100": R("experiments/results/cap/cost_h100_node2641.json"),
    "cost_m3": R("mlx/out/superrun/cost_m3pro.json"),
    "cost_fits": R("model/out/prelim/cost_fits.json"),
    "rep_h100": R("experiments/results/cap/reproduce.json"),
    "rep_m3": R("mlx/out/superrun/reproduce.json"),
    "calib": R("model/out/policy/calibration_node2900.json"),
    "validate": R("experiments/results/cap/validate"),
    "traces_h100": R("experiments/results/cap/traces"),
    "traces_h100_margin": R("experiments/results/cap_local/traces"),
    "traces_m3": R("mlx/out/superrun/traces"),
    "bound_h100": R("model/out/prelim/bound_h100.json"),
    "bound_m3": R("model/out/prelim/bound_m3pro.json"),
    "report_h100": R("model/out/policy/cap/report_h100.json"),
    "margin_h100": R("model/out/prelim/margin_h100.json"),
    "margin_acc_h100": R("model/out/prelim/margin_acc_h100.json"),
    "margin_copy_h100": R("model/out/prelim/margin_copy_h100.json"),
    "three_m3_halves": R("model/out/prelim/three_m3pro_halves.json"),
    "accept_lc": R("experiments/results/dist/acceptance.json"),
    "distill_log": R("h100/drafters/L10lc/distill_log.json"),
    "split": R("shared/split.json"),
    # pending results: read if present
    "eval_h100": R("experiments/results/cap/eval"),
    "lc_h100": R("experiments/results/cap/lc"),
    "eval2_h100": R("experiments/results/eval2/heldout"),
    "eval3_h100": R("experiments/results/eval3/heldout_s1"),
    "decode_lc": R("experiments/results/dist/decode"),
    "pos_m3": R("mlx/out/superrun/position"),
    "heldout_m3": R("mlx/out/superrun/heldout/summary"),
    "same_cap": R("model/out/prelim/heldout_cap.json"),
    "same_eval2": R("model/out/prelim/heldout_eval2.json"),
    "same_m3": R("model/out/prelim/heldout_m3pro.json"),
    "same_eval3": R("model/out/prelim/heldout_eval3.json"),
    "gate_rule_m3": R("model/out/prelim/gate_rule_m3pro.json"),
    "margin_m3": R("model/out/prelim/margin_m3pro.json"),
    "node_vs_task": R("model/out/prelim/node_vs_task.json"),
    "final": R("model/out/prelim/final_tables.json"),
    "upper_h100": R("model/out/prelim/upper_h100_node2904.json"),
    "upper_m3": R("model/out/prelim/upper_m3pro.json"),
    "gate_derive_h100": R("model/out/prelim/gate_derive_h100.json"),
    "gate_derive_m3": R("model/out/prelim/gate_derive_m3pro.json"),
    "margin_device": R("model/out/prelim/margin_device_h100.json"),
    "policy_m3": R("model/out/policy"),  # searched for report_m3pro.json
}
BINS = ["0-2K", "2-4K", "4-8K", "8-16K", "16-32K"]
GRAY = ["0.0", "0.45", "0.7"]
MARK = ["o", "s", "^", "D", "v", "x"]
LS = ["-", "--", ":", "-."]

N = {}  # key -> LaTeX string


def put(key, val, d=3):
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return
    N[key] = f"{val:.{d}f}" if isinstance(val, (float, np.floating)) else str(val)


def pct(key, frac, d=1):
    if frac is not None and np.isfinite(frac):
        N[key] = f"{100 * frac:.{d}f}"


def load(key):
    p = SOURCES[key]
    return json.load(open(p)) if os.path.exists(p) else None


def geo(x):
    x = np.asarray(x, dtype=float)
    return float(np.exp(np.mean(np.log(x)))) if len(x) else float("nan")


def boot_geo(ratios):
    """Geometric mean of per-problem ratios and its 95% bootstrap interval (model/policy.ratio_ci)."""
    from policy import ratio_ci

    r = ratio_ci([{"speedup": x, "id": i} for i, x in enumerate(ratios)], [{"speedup": 1.0}] * len(ratios))
    return r["geomean"], r["lo"], r["hi"]


def sign_p(ahead, n):
    """Two-sided sign test p-value for `ahead` of `n` problems."""
    k = max(ahead, n - ahead)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def put_ci(key, v, d=3):
    """Keys for a precomputed ratio_ci dict (geomean, lo, hi, ahead, n)."""
    put(key, v["geomean"], d)
    put(key + "-lo", v["lo"], d)
    put(key + "-hi", v["hi"], d)
    N[key + "-ci"] = f"[{v['lo']:.{d}f}, {v['hi']:.{d}f}]"
    put(key + "-ahead", v["ahead"])
    put(key + "-n", v["n"])
    N[key + "-signp"] = f"{sign_p(v['ahead'], v['n']):.2g}"


def put_ratio(key, ratios, d=3):
    """key, key-lo, key-hi, key-ahead, key-n, key-ci ('[lo, hi]') from per-problem ratios."""
    if not len(ratios):
        return
    g, lo, hi = boot_geo(ratios)
    put(key, g, d)
    put(key + "-lo", lo, d)
    put(key + "-hi", hi, d)
    put(key + "-ahead", int(np.sum(np.asarray(ratios) > 1)))
    put(key + "-n", len(ratios))
    N[key + "-signp"] = f"{sign_p(int(np.sum(np.asarray(ratios) > 1)), len(ratios)):.2g}"
    N[key + "-ci"] = f"[{lo:.{d}f}, {hi:.{d}f}]"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="0.88", lw=0.6)
    ax.set_axisbelow(True)


def save(fig, out, name):
    if len(fig.axes) > 1:
        fig.subplots_adjust(wspace=0.38)
    fig.savefig(os.path.join(out, "figs", name), bbox_inches="tight")
    plt.close(fig)


def placeholder(out, name, text, size=(5.5, 1.6)):
    fig, ax = plt.subplots(figsize=size)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0.01, 0.02), 0.98, 0.96, fill=False, ls="--", ec="0.4", transform=ax.transAxes))
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=8, color="0.25", transform=ax.transAxes, wrap=True)
    save(fig, out, name)


def tex_esc(s):
    return s.replace("_", r"\_")


# ---------------------------------------------------------------------------------------------- costs
def cost_grid(c):
    V = {(x["r"], x["L"]): x["ms"] for x in c["verify"]}
    return V, sorted({r for r, _ in V}), sorted({L for _, L in V})


def costs(out):
    ch, cm = load("cost_h100"), load("cost_m3")
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.1), sharey=False)
    for ax, c, dev, title in ((axs[0], ch, "h100", "H100 (bf16, node2641)"), (axs[1], cm, "m3", "M3 Pro (MLX, 4-bit)")):
        V, rs, Ls = cost_grid(c)
        for i, L in enumerate([512, 4096, 16384, 32768]):
            r = [x for x in rs if (x, L) in V]
            ax.plot(r, [V[(x, L)] / V[(1, L)] for x in r], color=GRAY[min(i, 2)] if i < 3 else "0.0", ls=LS[i],
                    marker=MARK[i], ms=3, lw=1, label=f"L = {L // 1024}K" if L >= 1024 else f"L = {L}")
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("rows verified r", fontsize=8)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.set_xticklabels(["1", "2", "4", "8", "16", "32"])
        ax.tick_params(labelsize=7)
        style(ax)
        for L in (512, 32768):
            for r in (2, 8, 9, 16, 17, 32):
                if (r, L) in V:
                    put(f"cost-{dev}-v{r}-L{L}", V[(r, L)] / V[(1, L)], 2)
        for L in Ls:
            put(f"cost-{dev}-v1ms-L{L}", V[(1, L)], 1 if dev == "m3" else 2)
        for p in c["plain"]:
            put(f"cost-{dev}-plainms-L{p['L']}", p["ms"], 1 if dev == "m3" else 2)
        # drafter pass cost relative to a one-row verify pass at the same context (r = 1, W = 1024)
        Lref = 8192
        for d in c["drafter"]:
            if d["W"] == 1024 and d["r"] == 1 and d["L"] == Lref and (1, Lref) in V:
                put(f"cost-{dev}-d-{d['name']}-ms", d["ms"], 2)
                put(f"cost-{dev}-d-{d['name']}-rel", d["ms"] / V[(1, Lref)], 2)
    axs[0].set_ylabel("cost / one-row pass", fontsize=8)
    axs[1].legend(fontsize=6.5, frameon=False, loc="upper left")
    save(fig, out, "fig_cost.pdf")
    put("cost-h100-reps", ch["reps"])
    put("cost-m3-reps", cm["reps"])
    f = load("cost_fits")
    if f:
        pct("costfit-h100-cv", f["h100"]["verify"]["cv_rms"])
        pct("costfit-m3-cv", f["m3pro"]["verify"]["cv_rms"])
        pct("costfit-m3-tablecv", f["m3pro"]["verify"]["table_cv_rms"])
        N["costfit-h100-steps"] = ", ".join(map(str, f["h100"]["verify"]["steps"]))
        N["costfit-m3-steps"] = ", ".join(map(str, f["m3pro"]["verify"]["steps"]))
    # the rows a laptop verify pass gets for free inside a bucket: r = 5..8 and 9..16 at 32K
    V, _, _ = cost_grid(cm)
    put("cost-m3-bucket58-lo", min(V[(r, 32768)] for r in (5, 6, 7, 8) if (r, 32768) in V), 0)
    put("cost-m3-bucket58-hi", max(V[(r, 32768)] for r in (5, 6, 7, 8) if (r, 32768) in V), 0)
    put("cost-m3-bucket916-lo", min(V[(r, 32768)] for r in range(9, 17) if (r, 32768) in V), 0)
    put("cost-m3-bucket916-hi", max(V[(r, 32768)] for r in range(9, 17) if (r, 32768) in V), 0)


# ---------------------------------------------------------------------------------------------- reproduce
def reproduce():
    h = load("rep_h100")
    if h:
        for k, lab in (("copy_m8", "copy"), ("three_8:2:15", "three"), ("ratio", "ratio")):
            put(f"rep-h100-{lab}", h["mean"]["new"][k])
            put(f"rep-h100-{lab}-rec", h["mean"]["H_pos"][k])
        put("rep-h100-n", len(h["per_problem"]))
    m = load("rep_m3")
    if m:
        for p, v in m["prompts"].items():
            put(f"rep-m3-{p}-ratio", v["new"]["three_over_copy"])
            put(f"rep-m3-{p}-ratio-rec", v["recorded"]["three_over_copy"])
            put(f"rep-m3-{p}-three", v["new"]["three_2:2:7"])
            put(f"rep-m3-{p}-copy", v["new"]["copy_m2"])
            pct(f"rep-m3-{p}-change", abs(v["ratio_change"]))


# ---------------------------------------------------------------------------------------------- validation
def validation(out):
    c = load("calib")
    if not c:
        return
    for k, v in c["offsets_ms"].items():
        if k != "d":
            put(f"cal-off-{k.replace('_', '')}", v, 2)
    put("cal-logerr-rms", c["log_error_rms"], 3)
    put("cal-geo-ratio", float(np.exp(c["log_error_mean"])), 3)
    arms = sorted(c["arms"])
    probs = sorted({p for a in arms for p in c["arms"][a]})
    put("cal-narms", len(arms))
    put("cal-nprob", len(probs))
    meas = {(a, p): c["arms"][a][p]["measured"] for a in arms for p in c["arms"][a]}
    pred = {(a, p): c["arms"][a][p]["predicted"] for a in arms for p in c["arms"][a]}
    conc = tot = 0
    for p in probs:
        aa = [a for a in arms if (a, p) in meas]
        for i in range(len(aa)):
            for j in range(i + 1, len(aa)):
                tot += 1
                conc += np.sign(meas[aa[i], p] - meas[aa[j], p]) == np.sign(pred[aa[i], p] - pred[aa[j], p])
    put("cal-pairs-conc", int(conc))
    put("cal-pairs-tot", tot)
    tc = [(p, meas["three:L10:8:2:15", p] / meas["copy:m8", p], pred["three:L10:8:2:15", p] / pred["copy:m8", p])
          for p in probs if ("three:L10:8:2:15", p) in meas and ("copy:m8", p) in meas]
    put("cal-tc-agree", sum(np.sign(m - 1) == np.sign(q - 1) for _, m, q in tc))
    put("cal-tc-n", len(tc))
    worst = max(meas, key=lambda k: abs(np.log(pred[k] / meas[k])))
    N["cal-worst-arm"] = tex_esc(worst[0])
    N["cal-worst-prob"] = tex_esc(worst[1])
    put("cal-worst-meas", meas[worst])
    put("cal-worst-pred", pred[worst])
    tpc = [abs(c["arms"][a][p]["acc_per_cycle_measured"] / c["arms"][a][p]["acc_per_cycle_replay"] - 1)
           for a in arms for p in c["arms"][a] if c["arms"][a][p].get("acc_per_cycle_replay")]
    pct("cal-tpc-maxdiff", max(tpc), 0)
    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    lo, hi = 1.3, 2.1
    ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.8)
    ax.fill_between([lo, hi], [lo * 0.95, hi * 0.95], [lo * 1.05, hi * 1.05], color="0.92", lw=0)
    for kind_, mk, fc in (("copy", "o", "0.2"), ("three", "^", "none")):
        pts = [(meas[a, p], pred[a, p]) for a in arms if a.startswith(kind_) for p in probs if (a, p) in meas]
        if pts:
            ax.scatter(*zip(*pts), marker=mk, s=16, facecolor=fc, edgecolor="0.0", lw=0.7,
                       label={"copy": "copy drafts", "three": "three levels"}[kind_])
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("measured speedup over plain", fontsize=8)
    ax.set_ylabel("replay prediction", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, frameon=False, loc="upper left")
    style(ax)
    save(fig, out, "fig_validate.pdf")
    # drift of drafted runs from the plain trajectory (validate runs)
    fd, drift = [], []
    for f in glob.glob(os.path.join(SOURCES["validate"], "runs", "*", "*.json")):
        arm = os.path.basename(os.path.dirname(f))
        d = json.load(open(f))
        if not arm.startswith("plain") and d.get("first_diff_vs_plain") is not None:
            fd.append(d["first_diff_vs_plain"])
        if arm == "plain_after" or arm.startswith("plain"):
            continue
        drift.append(d.get("plain_drift", np.nan))
    if fd:
        put("drift-first-min", int(min(fd)))
        put("drift-first-max", int(max(fd)))
        put("drift-nruns", len(fd))
    dr = [abs(x - 1) for x in drift if np.isfinite(x)]
    if dr:
        pct("drift-plain-max", max(dr), 1)


def prediction(out):
    """Held-out check of the cost model, per problem and fixed setting: the replay of the plain answer and the
    run's own priced cycles, each against the measured speedup."""
    d = load("same_eval2")
    if not d:
        return
    arms = (("copy:m7", "o", "0.2", "copy drafts"), ("three:L10:7:2:15", "^", "none", "three levels"))
    rows = [r for r in d["rows"] if r.get("plain_pred") and r.get("logged")]
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.7), sharey=True)
    lo, hi = 1.1, 2.4
    for ax, key, title in ((axs[0], "plain_pred", "replay of the plain answer"),
                           (axs[1], "logged", "the run's own cycles, priced")):
        ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.8)
        ax.fill_between([lo, hi], [lo * 0.95, hi * 0.95], [lo * 1.05, hi * 1.05], color="0.92", lw=0)
        for arm, mk, fc, lab in arms:
            pts = [(r["measured"], r[key]) for r in rows if r["arm"] == arm]
            ax.scatter(*zip(*pts), marker=mk, s=18, facecolor=fc, edgecolor="0.0", lw=0.7, label=lab)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("measured speedup over plain")
        ax.set_title(title, fontsize=8)
        style(ax)
    axs[0].set_ylabel("predicted speedup over plain")
    axs[0].legend(fontsize=7, frameon=False, loc="upper left")
    save(fig, out, "fig_pred.pdf")


def _est(key):
    """(mean, lo, hi) of a ratio already in N, or None if it has not landed."""
    if key not in N or key + "-ci" not in N:
        return None
    lo, hi = (float(x) for x in N[key + "-ci"].strip("[]").split(","))
    return float(N[key]), lo, hi


def summary_figs(out):
    """The report's result tables as figures, from numbers already in N: speedup over plain of the fixed settings
    (fig_speed), and the adaptive decoders' speed ratios with their intervals (fig_ratios)."""
    fams = ("", "-math", "-code")
    panels = (("H100", (("hoE-copy-m7", "copy drafts, m = 7"), ("hoE-three-7-2-15", "three levels, 7:2:15"))),
              ("M3 Pro laptop", (("hoM-copy-m2", "copy drafts, m = 2"), ("hoM-three-base-3-2-7", "three levels, 3:2:7"))))
    if all(f"{k}-speed{f}" in N for _, arms in panels for k, _ in arms for f in fams):
        fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.0), sharey=True)
        for ax, (title, arms) in zip(axs, panels):
            for i, (k, lab) in enumerate(arms):
                v = [float(N[f"{k}-speed{f}"]) for f in fams]
                x = np.arange(3) + (i - 0.5) * 0.36
                ax.bar(x, [y - 1 for y in v], 0.34, bottom=1, color=("0.8", "0.3")[i], edgecolor="0", lw=0.5, label=lab)
                for xx, y in zip(x, v):
                    ax.text(xx, y + 0.015, f"{y:.2f}", ha="center", va="bottom", fontsize=6)
            ax.set_xticks(range(3))
            ax.set_xticklabels(["all", "math", "code"])
            ax.set_ylim(1.0, 2.35)
            ax.set_title(title, fontsize=8)
            ax.legend(fontsize=6.5, frameon=False, loc="upper right")
            style(ax)
        axs[0].set_ylabel("speedup over plain")
        save(fig, out, "fig_speed.pdf")
    top = (("H100: table policy vs. copy drafts", "hoE-adaptive-thr-h100-vsref", "st-eval2-adaptive-thr-h100"),
           ("H100: gate vs. copy drafts", "ft-h100-mg-gate-h100-vs-copy-m7-m2", "st-eval2-adaptive-mg-gate-h100"),
           ("H100: gate vs. three levels", "ft-h100-mg-gate-h100-vs-three-L10-7-2-15-m2",
            "st-eval2-adaptive-mg-gate-h100-vs-three-L10-7-2-15"),
           ("laptop: table policy vs. three levels", "hoM-adaptive-thr-m3pro-vsref",
            "st-m3-adaptive-thr-m3pro-vs-three-base-3-2-7"),
           ("laptop: gate vs. three levels", "hoM-adaptive-mg-gate-m3pro-vsref",
            "st-m3-adaptive-mg-gate-m3pro-vs-three-base-3-2-7"))
    bot = [(f"gate vs. {b}, {kd}", f"ft-h100-mg-gate-h100-vs-{k}-{kd}-m2", None)
           for b, k in (("three levels", "three-L10-7-2-15"), ("copy drafts", "copy-m7")) for kd in ("math", "code")]
    if any(_est(k) is None for _, km, ks in top + tuple(bot) for k in (km, ks) if k):
        return
    fig, axs = plt.subplots(2, 1, figsize=(5.5, 3.3), sharex=True, gridspec_kw={"height_ratios": [6, 4]})
    kinds_ = (("measured", "o", "0.2", -0.19), ("same text", "^", "none", 0.19))
    for ax, rows, title in ((axs[0], top, "all held-out problems"), (axs[1], bot, "H100 gate by problem family")):
        ax.axvline(1, color="0.5", lw=0.8)
        for y, (_, km, ks) in enumerate(rows):
            for (lab, mk, fc, dy), k in zip(kinds_, (km, ks)):
                if not k:
                    continue
                m, lo, hi = _est(k)
                yy = y + (dy if ks else 0)
                ax.plot([lo, hi], [yy, yy], color="0", lw=0.9)
                ax.scatter([m], [yy], marker=mk, s=20, facecolor=fc, edgecolor="0", lw=0.7, zorder=3,
                           label=lab if y == 0 else None)
                ax.text(hi + 0.006, yy, f"{m:.3f}", va="center", ha="left", fontsize=6)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows], fontsize=7)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_title(title, fontsize=8, loc="left")
        ax.grid(axis="x", color="0.88", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].legend(fontsize=6.5, frameon=False, loc="lower right")
    axs[1].set_xlabel("speed of the adaptive decoder over the fixed setting")
    axs[1].set_xlim(0.82, 1.2)
    fig.subplots_adjust(hspace=0.32)
    save(fig, out, "fig_ratios.pdf")


# ---------------------------------------------------------------------------------------------- traces
def trace_summary(dev, d):
    from data import load_dir

    trs = load_dir(d)
    trs = [t for t in trs if t["split"] == "tuning"]
    toks = [len(t["tokens"]) for t in trs]
    put(f"tr-{dev}-n", len(trs))
    put(f"tr-{dev}-tokens", f"{sum(toks):,}".replace(",", "{,}"))
    put(f"tr-{dev}-ktokens", sum(toks) / 1000, 0)
    put(f"tr-{dev}-nmath", sum(t["kind"] == "math" for t in trs))
    put(f"tr-{dev}-ncode", sum(t["kind"] == "code" for t in trs))
    put(f"tr-{dev}-maxlen", f"{max(toks):,}".replace(",", "{,}"))
    put(f"tr-{dev}-ncap", sum(t["finished"] == "cap" for t in trs))
    put(f"tr-{dev}-n16k", sum(x >= 16384 for x in toks))
    put(f"tr-{dev}-median", int(np.median(toks)))
    nodes = {}
    for t in trs:
        nodes[t.get("node")] = nodes.get(t.get("node"), 0) + 1
    N[f"tr-{dev}-nodes"] = ", ".join(f"{v} on {k}" for k, v in sorted(nodes.items(), key=lambda kv: -kv[1]))
    return trs


def cached_counts(tr, out):
    """Copy and drafter counts of one trace (model/stats.py), cached by the trace file's size and mtime."""
    from stats import copy_counts, drafter_counts

    st = os.stat(tr["source"])
    dev = "h100" if "experiments" in tr["source"] else "m3"
    f = os.path.join(ROOT, "figures", ".cache", f"{dev}_{tr['id']}_{st.st_size}_{int(st.st_mtime)}.npz")
    if os.path.exists(f):
        z = np.load(f)
        return {k: z[k] for k in z.files}
    res = {}
    cc = copy_counts(tr)
    res["n"], res["s"] = cc["n"], cc["s"]
    for name, W in tr["draft"]:
        if W in (1024, 4096):
            dc = drafter_counts(tr, (name, W))
            for k, v in dc.items():
                res[f"{name}_w{W}_{k}"] = v
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez(f, **res)
    return res


def div(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.maximum(b, 1e-300), np.nan)


def copy_and_drafter(out, trs_by_dev):
    per = {dev: [cached_counts(t, out) for t in trs] for dev, trs in trs_by_dev.items()}
    # copy survival vs match length, outside loops and inside summed (loops are < 0.1% of positions)
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.0))
    for i, (dev, lab) in enumerate((("h100", "H100 traces"), ("m3", "M3 Pro traces"))):
        n = sum(p["n"] for p in per[dev]).sum(0)  # [bin, g]
        s = sum(p["s"] for p in per[dev]).sum(0)  # [bin, g, k]
        ng, sg = n.sum(0), s.sum(0)
        g = np.arange(1, ng.shape[0])
        for j, k in enumerate((1, 2, 4, 8)):
            surv = div(sg[1:, k - 1], ng[1:])
            axs[0].plot(g, surv, color=GRAY[i] if i < 2 else "0", ls=LS[i], marker=MARK[j], ms=3, lw=1,
                        label=f"{lab}" if j == 0 else None)
            if k in (1, 4):
                for gg in (1, 2, 4, 8):
                    put(f"copy-{dev}-S{k}-g{gg}", float(surv[gg - 1]), 2)
        hit = div(n[:, 1:].sum(1), n.sum(1))
        s1b = div(s[:, 1:, 0].sum(1), n[:, 1:].sum(1))
        put(f"copy-{dev}-hit", float(n[:, 1:].sum() / n.sum()), 2)
        put(f"copy-{dev}-S1", float(s[:, 1:, 0].sum() / n[:, 1:].sum()), 2)
        nl = sum(p["n"] for p in per[dev])
        pct(f"copy-{dev}-loopshare", float(nl[1].sum() / nl.sum()), 2)
        for b, (h, x) in enumerate(zip(hit, s1b)):
            put(f"copy-{dev}-hit-b{b}", float(h), 2)
            put(f"copy-{dev}-S1-b{b}", float(x), 2)
        axs[1].plot(range(len(BINS)), s1b, color=GRAY[i], ls=LS[i], marker="o", ms=3, lw=1, label=lab)
    axs[0].set_xlabel("match length g (tokens)", fontsize=8)
    axs[0].set_ylabel(r"$P$(first $k$ copied right)", fontsize=8)
    axs[0].text(8.2, 0.75, "k = 1", fontsize=6.5, va="center")
    axs[0].text(8.2, 0.08, "k = 8", fontsize=6.5, va="center")
    axs[0].set_xlim(0.5, 9.3)
    axs[0].legend(fontsize=6.5, frameon=False, loc="upper left")
    axs[1].set_xticks(range(len(BINS)))
    axs[1].set_xticklabels(BINS)
    axs[1].set_xlabel("position in the answer", fontsize=8)
    axs[1].set_ylabel(r"$P$(first copied right)", fontsize=8)
    for ax in axs:
        ax.tick_params(labelsize=7)
        style(ax)
    save(fig, out, "fig_copy.pdf")

    # drafter acceptance by position bin (depth 1) and by depth (all positions)
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.0))
    lines = [("h100", "L10", 1024, "H100 L10"), ("h100", "base", 1024, "H100 base 0.6B"),
             ("m3", "L10", 1024, "M3 L10"), ("m3", "base", 1024, "M3 base 0.6B")]
    for j, (dev, name, W, lab) in enumerate(lines):
        key = f"{name}_w{W}"
        pp = [p for p in per[dev] if f"{key}_atrisk" in p]
        if not pp:
            continue
        ar = sum(p[f"{key}_atrisk"] for p in pp)  # [bin, k]
        rt = sum(p[f"{key}_right"] for p in pp)
        a_bin = div(rt[:, 0], ar[:, 0])
        a_k = div(rt.sum(0), ar.sum(0))
        col = "0.0" if dev == "h100" else "0.55"
        axs[0].plot(range(len(BINS)), a_bin, color=col, ls=LS[j % 2], marker=MARK[j], ms=3, lw=1, label=lab)
        axs[1].plot(range(1, 9), a_k[:8], color=col, ls=LS[j % 2], marker=MARK[j], ms=3, lw=1, label=lab)
        put(f"dr-{dev}-{name}-a1", float(a_k[0]), 2)
        put(f"dr-{dev}-{name}-a4", float(a_k[3]), 2)
        for b, x in enumerate(a_bin):
            put(f"dr-{dev}-{name}-a1-b{b}", float(x), 2)
        ag = sum(p[f"{key}_agree"] for p in pp).sum(0)  # [agrees, copy right]
        put(f"dr-{dev}-{name}-cagree", float(ag[1, 1] / ag[1].sum()), 2)
        put(f"dr-{dev}-{name}-cdis", float(ag[0, 1] / ag[0].sum()), 2)
        put(f"dr-{dev}-{name}-pagree", float(ag[1].sum() / ag.sum()), 2)
    axs[0].set_xticks(range(len(BINS)))
    axs[0].set_xticklabels(BINS)
    axs[0].set_xlabel("position in the answer", fontsize=8)
    axs[0].set_ylabel("first-token agreement", fontsize=8)
    axs[1].set_xlabel(r"depth $k$ (tokens after the first $k-1$ right)", fontsize=8)
    axs[1].set_ylabel(r"$P$(token $k$ right $\mid$ first $k-1$)", fontsize=8)
    axs[1].legend(fontsize=6, frameon=False, loc="lower right")
    for ax in axs:
        ax.tick_params(labelsize=7)
        style(ax)
    save(fig, out, "fig_drafter.pdf")


def margins():
    """Drafter margin statistics on the H100 tuning traces (margins recomputed on the laptop CPU in fp32)."""
    from data import load_dir

    d = SOURCES["traces_h100_margin"]
    if not os.path.isdir(d):
        return
    theta = (load("margin_h100") or {}).get("theta_by_L", [1.5])[0]
    inf = fin_lo = fin_hi = 0
    right = {"inf": 0, "lo": 0, "hi": 0}
    for t in load_dir(d):
        key = ("L10", 4096)
        if key not in t["dmargin"] or key not in t["draft"]:
            continue
        mu = t["dmargin"][key]
        ok = t["draft"][key] == np.asarray(t["tokens"])
        isinf = ~np.isfinite(mu)
        lo = np.isfinite(mu) & (mu < theta)
        hi = np.isfinite(mu) & (mu >= theta)
        inf, fin_lo, fin_hi = inf + isinf.sum(), fin_lo + lo.sum(), fin_hi + hi.sum()
        right["inf"] += ok[isinf].sum()
        right["lo"] += ok[lo].sum()
        right["hi"] += ok[hi].sum()
    tot = inf + fin_lo + fin_hi
    if tot:
        pct("mg-inf-share", inf / tot, 0)
        pct("mg-lo-share", fin_lo / tot, 0)
        put("mg-p-inf", right["inf"] / max(inf, 1), 2)
        put("mg-p-lo", right["lo"] / max(fin_lo, 1), 2)
        put("mg-p-hi", right["hi"] / max(fin_hi, 1), 2)


# ---------------------------------------------------------------------------------------------- bound, policy
def bound(out):
    fig, ax = plt.subplots(figsize=(5.5, 2.0))
    w = 0.2
    for i, (dev, lab) in enumerate((("h100", "H100"), ("m3", "M3 Pro"))):
        b = load(f"bound_{dev}")
        if not b:
            continue
        sg = [x["schedule_gain"] for x in b["bins"]]
        tg = [x["table_gain_over_fixed"] for x in b["bins"]]
        x = np.arange(len(sg))
        ax.bar(x + (2 * i - 1.5) * w, [100 * (v - 1) for v in sg], w, color="0.3" if i == 0 else "0.75", ec="0",
               lw=0.5, label=f"{lab}: best schedule in L found (lower estimate)")
        ax.bar(x + (2 * i - 0.5) * w, [100 * (v - 1) for v in tg], w, color="white", ec="0", lw=0.5,
               hatch="////" if i == 0 else "....", label=f"{lab}: best (g, acc) table found (lower estimate)")
        u = load(f"upper_{dev}")
        if u:
            ax.axhline(100 * u["upper_over_best_fixed"]["cells"], color="0.3" if i == 0 else "0.6", lw=0.8,
                       ls="--" if i == 0 else ":", label=f"{lab}: upper estimate, cell policies, whole answer")
        for k, v in enumerate(sg):
            pct(f"bd-{dev}-sched-b{k}", v - 1, 1)
        for k, v in enumerate(tg):
            pct(f"bd-{dev}-table-b{k}", v - 1, 1)
        pct(f"bd-{dev}-sched-32k", b["answer_32k"]["schedule_gain"] - 1, 1)
        pct(f"bd-{dev}-table-32k", b["answer_32k"]["table_gain_over_overall"] - 1, 1)
        put(f"bd-{dev}-n", len(b["problems"]))
        mat = np.array(b["matrix_speedup"])
        pct(f"bd-{dev}-shortbest-loss-long", 1 - mat[0, -1] / mat[-1, -1], 1)
        pct(f"bd-{dev}-longbest-loss-short", 1 - mat[-1, 0] / mat[0, 0], 1)
        pct(f"bd-{dev}-tablemax", max(tg) - 1, 1)
        pct(f"bd-{dev}-schedmax", max(sg) - 1, 1)
    ax.axhline(0, color="0", lw=0.6)
    ax.set_xticks(range(len(BINS)))
    ax.set_xticklabels(BINS)
    ax.set_xlabel("context bin (every cycle repriced at the bin's middle)", fontsize=8)
    ax.set_ylabel("gain (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, frameon=False, loc="upper right")
    style(ax)
    save(fig, out, "fig_bound.pdf")

    r = load("report_h100")
    if r:
        put("pol-h100-n", len(r["tuning_ids"]))
        put("pol-h100-copy", r["tuning_in_sample"]["speedup"]["fixed_copy"])
        put("pol-h100-three", r["tuning_in_sample"]["speedup"]["fixed_three"])
        put("pol-h100-table", r["tuning_in_sample"]["speedup"]["policy"])
        for k, lab in (("fixed_three", "three-vs-copy"), ("policy", "table-ins")):
            v = r["tuning_in_sample"]["vs_fixed_best"][k]
            put(f"pol-h100-{lab}", v["geomean"])
            N[f"pol-h100-{lab}-ci"] = f"[{v['lo']:.3f}, {v['hi']:.3f}]"
            put(f"pol-h100-{lab}-ahead", v["ahead"])
        for k in ("table", "schedule"):
            v = r["crossfit_vs_fixed"][k]
            put(f"pol-h100-{k}-cf", v["geomean"])
            N[f"pol-h100-{k}-cf-ci"] = f"[{v['lo']:.3f}, {v['hi']:.3f}]"
            put(f"pol-h100-{k}-cf-ahead", v["ahead"])
        pct("pol-h100-halves-agree", r["halves"]["action_agreement_visit_weighted"], 0)
        single = r["host_offset_by_node"].get(r["node"])
        put("cal-single-off", single, 2)
        put("cal-single-over-L10", single / r["host_offset_applied"]["d_L10"], 1)
        put("pol-h100-catchup", r["catchup"])

    m = load("margin_h100")
    if m:
        put("mg-theta", m["theta_by_L"][0], 2)
        put("mg-maxpasses", m["max_passes"])
        for k, lab in (("tuning_in_sample", "vs-three"), ("gate_vs_best_copy", "vs-copy"),
                       ("fixed_three_vs_best_copy", "three-vs-copy"), ("extra_only_in_sample", "extra")):
            v = m[k]
            put(f"mg-{lab}", v["geomean"])
            N[f"mg-{lab}-ci"] = f"[{v['lo']:.3f}, {v['hi']:.3f}]"
            put(f"mg-{lab}-ahead", v["ahead"])
            put(f"mg-{lab}-n", v["n"])
            pct(f"mg-{lab}-pct", v["geomean"] - 1, 1)
        put("mg-half-ab", m["halves"]["A_on_B"]["geomean"])
        put("mg-half-ba", m["halves"]["B_on_A"]["geomean"])
        bins = m["bin_ratio_tuning"]["gate/fixed"]
        pct("mg-bin-min", min(bins) - 1, 1)
        pct("mg-bin-max", max(bins) - 1, 1)
        # which tuning problems lose with three levels against copy drafts, by task
        split = load("split")
        kind = {i: k for k in ("math", "code") for i in split["tuning"][k]}
        pp = m["fixed_three_vs_best_copy"]["per_problem"]
        put("task-three-lose-n", sum(v < 1 for v in pp.values()))
        put("task-three-lose-code", sum(v < 1 and kind.get(p) == "code" for p, v in pp.items()))
        put("task-three-lose-math", sum(v < 1 and kind.get(p) == "math" for p, v in pp.items()))
        put("task-three-win-math", sum(v > 1 and kind.get(p) == "math" for p, v in pp.items()))
        put("task-ncode", sum(kind.get(p) == "code" for p in pp))
        put("task-nmath", sum(kind.get(p) == "math" for p in pp))
        for k in ("math", "code"):
            put_ratio(f"task-three-vs-copy-{k}", [v for p, v in pp.items() if kind.get(p) == k])
        bh = load("bound_h100")
        if bh:  # the node2641 bound's problems, priced on node2900
            put_ratio("task-three-vs-copy-sub", [pp[p] for p in bh["problems"] if p in pp])
            put("task-sub-nmath", sum(kind.get(p) == "math" for p in bh["problems"]))
            put("task-sub-ncode", sum(kind.get(p) == "code" for p in bh["problems"]))
        gp = m["gate_vs_best_copy"]["per_problem"]
        g3 = dict(re.findall(r"\b(m|passes|cap)=(\d+)", m["base"]))
        base3 = f"{g3['m']}:{g3['passes']}:{g3['cap']}"
        N["mg-base"] = base3
        fig, ax = plt.subplots(figsize=(5.5, 1.9))
        ids = sorted(pp, key=lambda p: (kind.get(p) != "math", p))
        x = np.arange(len(ids))
        ax.scatter(x, [pp[p] for p in ids], marker="o", s=14, facecolor="0.2", edgecolor="0", lw=0.5,
                   label=f"fixed three levels ({base3}) / copy drafts (m = 7)")
        ax.scatter(x, [gp[p] for p in ids], marker="^", s=16, facecolor="none", edgecolor="0", lw=0.7,
                   label="gate / copy drafts (m = 7)")
        ax.axhline(1, color="0.4", lw=0.7)
        nm = sum(kind.get(p) == "math" for p in ids)
        ax.axvline(nm - 0.5, color="0.6", lw=0.6, ls=":")
        ax.text(nm / 2 - 0.5, 1.29, "AIME 2025 (math)", ha="center", fontsize=7)
        ax.text(nm + (len(ids) - nm) / 2 - 0.5, 1.29, "LiveCodeBench (code)", ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([str(i + 1) for i in range(len(ids))], fontsize=5.5)
        ax.set_xlabel("tuning problem", fontsize=7)
        ax.set_ylabel("ratio (replay)", fontsize=8)
        ax.set_ylim(0.78, 1.33)
        ax.tick_params(axis="y", labelsize=7)
        ax.legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
        style(ax)
        save(fig, out, "fig_task.pdf")
    a = load("margin_acc_h100")
    if a:
        v = a["crossfit_vs_copy"]
        put("mg-accswitch-cf", v["geomean"])
        N["mg-accswitch-cf-ci"] = f"[{v['lo']:.3f}, {v['hi']:.3f}]"
    t = load("three_m3_halves")
    if t:
        put("m3h-fixed-vs-copy", t["fixed_vs_copy"]["geomean"])
        N["m3h-fixed-vs-copy-ci"] = f"[{t['fixed_vs_copy']['lo']:.3f}, {t['fixed_vs_copy']['hi']:.3f}]"
        put("m3h-plugin-vs-fixed", t["plugin_vs_fixed"]["geomean"])
        N["m3h-plugin-vs-fixed-ci"] = f"[{t['plugin_vs_fixed']['lo']:.3f}, {t['plugin_vs_fixed']['hi']:.3f}]"
        put("m3h-oracle-vs-fixed", t["oracle_vs_fixed"]["geomean"], 2)
        put("m3h-n", t["plugin_vs_fixed"]["n"])
        N["m3h-best"] = t["best_fixed"]


# ---------------------------------------------------------------------------------------------- drafter L10lc
def l10lc(out):
    a = load("accept_lc")
    lg = load("distill_log")
    if lg:
        dd = lg["data"]
        put("lc-traces", dd["train_traces"])
        put("lc-mtok", dd["train_tokens"] / 1e6, 2)
        put("lc-mtok-code", dd["train_by_kind"]["code"] / 1e6, 2)
        put("lc-mtok-math", dd["train_by_kind"]["math"] / 1e6, 2)
        put("lc-mtok-long", dd["train_long_tokens"] / 1e6, 2)
        put("lc-best-step", lg["best_step"])
        put("lc-total-step", lg["total"])
        put("lc-lr", f"{lg['args']['lr']:.0e}".replace("e-0", r"\times 10^{-") + "}")
        put("lc-minutes", lg["args"]["minutes"], 0)
        put("lc-val-traces", dd["val_traces"])
    if not a:
        return
    fig, axs = plt.subplots(1, 3, figsize=(5.5, 1.9), sharey=True)
    order = ["0-4K", "4-8K", "8-16K", "16-32K"]
    for split in ("tuning", "heldout"):
        s = a["splits"][split]
        for task in ("all", "math", "code"):
            for b in order + ["all"]:
                k = f"{task}|{b}"
                if k in s["L10"]["summary"] and k in s["L10lc"]["summary"]:
                    x, y = s["L10"]["summary"][k]["accept"], s["L10lc"]["summary"][k]["accept"]
                    tag = f"lc-{split}-{task}-{b.replace('-', '').replace('K', 'k')}"
                    put(tag + "-L10", x, 3)
                    put(tag + "-lc", y, 3)
                    N[tag + "-gain"] = f"{100 * (y - x):+.1f}"
                    put(tag + "-np", s["L10"]["summary"][k]["problems"])
    s = a["splits"]["heldout"]
    for ax, task in zip(axs, ("math", "code", "all")):
        x = np.arange(len(order))
        y0 = [s["L10"]["summary"].get(f"{task}|{b}", {}).get("accept", np.nan) for b in order]
        y1 = [s["L10lc"]["summary"].get(f"{task}|{b}", {}).get("accept", np.nan) for b in order]
        npb = [s["L10"]["summary"].get(f"{task}|{b}", {}).get("problems", 0) for b in order]
        ax.bar(x - 0.2, y0, 0.4, color="0.75", ec="0", lw=0.5, label="L10")
        ax.bar(x + 0.2, y1, 0.4, color="0.25", ec="0", lw=0.5, label="L10lc")
        for xi, n in zip(x, npb):
            ax.text(xi, 0.765, f"n={n}", ha="center", fontsize=5.5, color="0.2")
        ax.set_xticks(x)
        ax.set_xticklabels([b.replace("K", "") for b in order], fontsize=6.5)
        ax.set_xlabel("position (K tokens)", fontsize=7)
        ax.set_title({"all": "all held-out", "math": "AIME 2024 test", "code": "LiveCodeBench"}[task], fontsize=8)
        ax.set_ylim(0.5, 0.79)
        ax.tick_params(labelsize=7)
        style(ax)
    axs[0].set_ylabel("first-token agreement", fontsize=8)
    h, lb = axs[0].get_legend_handles_labels()
    fig.legend(h, lb, fontsize=6.5, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    save(fig, out, "fig_l10lc.pdf")


# ---------------------------------------------------------------------------------------------- pending results
POLICY_LABEL = {"thr_h100": r"table on $(L, g, \bar a)$", "thr_schedule_h100": r"schedule in $L$",
                "thr_ctl_h100": "one-cell control (copy m7)", "mg_gate_h100": "margin gate",
                "thr_m3pro": r"table on $(L, g, \bar a)$", "thr_schedule_m3pro": r"schedule in $L$",
                "thr_ctl_m3pro": "one-cell control", "mg_gate_m3pro": "margin gate"}


def arm_label(k, first=""):
    """Readable arm name; `first` names the drafter of unprefixed three-level keys (the run's first drafter)."""
    if k.startswith("copy_m"):
        return "copy drafts, m = " + k[6:]
    if k.startswith("adaptive_"):
        pid, _, dr = k[9:].partition("@")
        return POLICY_LABEL.get(pid, tex_esc(pid)) + (f" with {tex_esc(dr)}" if dr else "")
    if k.startswith("three_"):
        rest = k[6:]
        if "_" in rest:  # mlx key with the drafter name: three_<name>_<m:k:T>
            name, cfg = rest.split("_", 1)
            return f"three levels, {tex_esc(name)} {cfg}"
        parts = rest.split(":")
        if len(parts) == 4:
            return f"three levels, {tex_esc(parts[0])} {':'.join(parts[1:])}"
        return f"three levels, {tex_esc(first)} {rest}".replace("  ", " ")
    return tex_esc(k)


def records(d):
    """Complete per-problem records (decoder summary JSONs: h100 <dir>/three/*_s0.json, mlx <dir>/*.json)."""
    fs = sorted(glob.glob(os.path.join(d, "three", "*.json"))) or sorted(glob.glob(os.path.join(d, "*.json")))
    out = []
    for f in fs:
        try:
            r = json.load(open(f))
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(r, dict) and r.get("runs"):
            out.append(r)
    return out


def action_key(s, first="L10"):
    """'Action(m=7, passes=0, ...)' -> the decoder's run key (copy_m7 or three_7:1:15)."""
    g = dict(re.findall(r"\b(m|passes|cap)=(\d+)", s))
    if not g:
        return None
    return f"copy_m{g['m']}" if g["passes"] == "0" else f"three_{g['m']}:{g['passes']}:{g['cap']}"


def kind_of():
    s = load("split")
    return {i: k for part in ("tuning", "heldout") for k in ("math", "code") for i in s[part][k]}


def akey(a):
    return re.sub(r"[^A-Za-z0-9]+", "-", a).strip("-")


def same_text(tag, key, ref_arm="copy:m7"):
    """Same-text ratios (model/heldout.py): copy replayed on each adaptive run's own tokens, both priced by the cost
    model; also the measured ratio of the two runs (different texts) and the cost model's error on logged cycles."""
    d = load(key)
    if not d:
        return {}
    res = {}
    # summary key '<arm> / <baseline> / <split>' -> estimator -> ratio_ci dict (model/heldout.py)
    for name, est in d.get("same_text_summary", {}).items():
        arm, base, split = name.split(" / ")
        a = arm.replace("adaptive:", "adaptive_")
        k = f"st-{tag}-{akey(a)}" + ("" if base == ref_arm else "-vs-" + akey(base.replace(":", "_")))
        sp = "" if split == "all" else "-" + split
        # headline: both texts (forward and reverse, bias-corrected), else corrected forward, else forward
        head = next((est[e] for e in ("both_texts", "forward_model_corrected", "forward_model") if est.get(e)), None)
        for suffix, v in (("", head), ("-meas", est.get("measured")), ("-fwd", est.get("forward_model_corrected")),
                          ("-rev", est.get("reverse")), ("-bias", est.get("pricing_bias"))):
            if v and "geomean" in v:
                put_ci(k + suffix + sp, v)
        if split == "all" and base == ref_arm and head:
            res[a] = list(head["per_problem"].values())
    if not d.get("same_text_summary"):
        return res
    for name, v in d.get("plain_text_replay_ratios", {}).items():  # both arms replayed on the plain trace
        k = f"st-{tag}-plain-" + akey(name.replace("adaptive:", ""))
        put(k, v["geomean"])
        N[k + "-ci"] = f"[{v['lo']:.3f}, {v['hi']:.3f}]"
        put(k + "-ahead", v["ahead"])
        put(k + "-n", v["n"])
    # logged cycles priced over measured, as speedups over plain: raw ms would carry node speed drift
    e = [r["logged"] / r["measured"] for r in d["rows"] if r.get("logged") and r.get("measured")]
    if e:
        le = np.log(e)
        put(f"st-{tag}-logged-geo", float(np.exp(le.mean())))
        pct(f"st-{tag}-logged-rms", float(np.sqrt((le ** 2).mean())), 1)
        pct(f"st-{tag}-logged-max", float(np.abs(np.asarray(e) - 1).max()), 1)
        put(f"st-{tag}-logged-n", len(e))
    lg = {}
    for r in d["rows"]:  # cost-model bias per arm: logged cycles priced over measured speedup
        if r.get("logged") and r.get("measured"):
            lg.setdefault(r["arm"], []).append(r["logged"] / r["measured"])
    for arm, v in lg.items():
        put(f"st-{tag}-logged-" + akey(arm.replace("adaptive:", "")), geo(v))
    pr = {}
    for r in d["rows"]:  # out of sample: replay on the held-out plain trace, before the run, over measured
        if r.get("plain_pred"):
            pr.setdefault(r["arm"], []).append(r["plain_pred"] / r["measured"])
    for arm, v in pr.items():
        k = f"st-{tag}-pred-" + akey(arm.replace("adaptive:", ""))
        put(k, geo(v))
        pct(k + "-rms", float(np.sqrt((np.log(v) ** 2).mean())), 1)
    cp = [r["measured"] / r["plain_lo"] for r in d["rows"] if r["arm"].startswith("copy") and r.get("plain_lo")]
    if cp:
        put(f"st-{tag}-copyplain", geo(cp))
        pct(f"st-{tag}-copyplain-rms", float(np.sqrt((np.log(cp) ** 2).mean())), 1)
    bf = d.get("best_fixed_rule", {}).get("three_over_copy")
    if bf:
        kinds = kind_of()
        pp = bf["per_problem"]
        for kd in ("math", "code"):
            put_ratio(f"st-{tag}-tune-three-vs-copy-{kd}", [v for p, v in pp.items() if kinds.get(p) == kd])
    return res


def heldout_table(out, tag, d, ref, caption_bits, fig=None, pairs=(), same=None):
    """Table (and optional per-problem figure) of every arm over the reference arm, paired per problem; `pairs`
    adds keys for other arm-over-arm ratios, `same` the same-text ratio column (arm -> per-problem ratios)."""
    same = same or {}
    recs = records(d) if os.path.isdir(d) else []
    path = os.path.join(out, "figs", f"tab_{tag}.tex")
    kinds = kind_of()
    if not recs:
        open(path, "w").write(
            "% written by figures/superrun_figs.py\n"
            f"\\multicolumn{{6}}{{l}}{{\\pending{{{tex_esc(os.path.relpath(d, ROOT))}: no complete problem yet}}}} \\\\\n")
        if fig:
            placeholder(out, fig, f"pending: {os.path.relpath(d, ROOT)} (no complete problem yet)")
        return
    arms = sorted({k for r in recs for k in r["runs"]}, key=lambda k: (not k.startswith("copy"), not k.startswith("three"), k))
    first = os.path.basename(str(recs[0].get("drafter", "")).split(",")[0].rstrip("/"))
    first = "base" if first in ("Qwen3-0.6B", "") else first
    lab = lambda k: arm_label(k, first)  # noqa: E731
    if ref not in arms:  # mlx names the drafter in the key when several are loaded
        cfg = ref.split("_", 1)[-1]
        ref = next((a for a in arms if a.startswith("three") and a.endswith("_" + cfg)), None) or \
            next((a for a in arms if a.startswith("copy")), arms[0])
    put(f"{tag}-nprob", len(recs))
    put(f"{tag}-nmath", sum(kinds.get(r["id"]) == "math" for r in recs))
    put(f"{tag}-ncode", sum(kinds.get(r["id"]) == "code" for r in recs))
    N[f"{tag}-node"] = ", ".join(sorted({str(r.get("host", "laptop")) for r in recs}))
    N[f"{tag}-ref"] = lab(ref)
    drift = [abs(r["plain_drift"] - 1) for r in recs if r.get("plain_drift")]
    if drift:
        pct(f"{tag}-plaindrift-max", max(drift), 1)
    rows = []
    per = {}
    for a in arms:
        both = [r for r in recs if a in r["runs"] and ref in r["runs"]]
        sp = [r["runs"][a]["speedup"] for r in recs if a in r["runs"]]
        ak = re.sub(r"[^A-Za-z0-9]+", "-", a).strip("-")
        put(f"{tag}-{ak}-speed", geo(sp))
        for kind in ("math", "code"):
            spk = [r["runs"][a]["speedup"] for r in recs if a in r["runs"] and kinds.get(r["id"]) == kind]
            if spk:
                put(f"{tag}-{ak}-speed-{kind}", geo(spk))
        if a == ref or not both:
            rows.append(f"{lab(a)} & {geo(sp):.3f} & {len(sp)} & reference & & \\\\")
            continue
        rat = [r["runs"][a]["speedup"] / r["runs"][ref]["speedup"] for r in both]
        per[a] = {r["id"]: x for r, x in zip(both, rat)}
        put_ratio(f"{tag}-{ak}-vsref", rat)
        g, lo, hi = boot_geo(rat)
        by = []
        for k in ("math", "code"):
            rk = [x for r, x in zip(both, rat) if kinds.get(r["id"]) == k]
            if rk:
                put_ratio(f"{tag}-{ak}-vsref-{k}", rk)
                by.append(f"{geo(rk):.3f}")
            else:
                by.append("--")
        st = same.get(a)
        stc = f"{geo(st):.3f} ({len(st)})" if st else "--"
        rows.append(f"{lab(a)} & {geo(sp):.3f} & {len(both)} & {g:.3f} [{lo:.3f}, {hi:.3f}], "
                    f"{int(np.sum(np.asarray(rat) > 1))}/{len(rat)} & {stc} & {' / '.join(by)} \\\\")
    for a, b in pairs:
        both = [r for r in recs if a in r["runs"] and b in r["runs"]]
        if both:
            rat = [r["runs"][a]["speedup"] / r["runs"][b]["speedup"] for r in both]
            put_ratio(f"{tag}-{akey(a)}-over-{akey(b)}", rat)
            for k in ("math", "code"):
                rk = [x for r, x in zip(both, rat) if kinds.get(r["id"]) == k]
                if rk:
                    put_ratio(f"{tag}-{akey(a)}-over-{akey(b)}-{k}", rk)
    open(path, "w").write("% written by figures/superrun_figs.py from " + os.path.relpath(d, ROOT) + "\n" +
                          "\n".join(rows) + "\n")
    if fig:
        f, ax = plt.subplots(figsize=(5.5, 1.9))
        ids = sorted({p for v in per.values() for p in v}, key=lambda p: (kinds.get(p) != "math", p))
        for i, (a, v) in enumerate(per.items()):
            ax.scatter([ids.index(p) + (i - len(per) / 2) * 0.12 for p in v], list(v.values()), marker=MARK[i % 6],
                       s=14, facecolor="none" if i % 2 else "0.2", edgecolor="0", lw=0.6,
                       label=re.sub(r"\$[^$]*\$", "", lab(a)).replace("\\", ""))
        ax.axhline(1, color="0.4", lw=0.7)
        ax.set_xticks(range(len(ids)))
        ax.set_xticklabels([p.replace("aime-2024-", "").replace("lcb-", "").replace("lcb_hard-", "h") for p in ids],
                           rotation=90, fontsize=5.5)
        ax.set_ylabel("over " + re.sub(r"\$[^$]*\$", "", lab(ref)), fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.legend(fontsize=5.5, frameon=False, ncol=2, loc="best")
        style(ax)
        save(f, out, fig)


def pending(out):
    r = load("report_h100")
    ref = action_key(r["top_fixed"][0][0]) if r else "copy_m7"
    heldout_table(out, "hoH", SOURCES["eval_h100"], ref, "", fig="fig_heldout_h100.pdf",
                  pairs=[("three_L10lc:7:1:15", "three_7:1:15")], same=same_text("cap", "same_cap"))
    fx = R("model/out/policy/cap/fixed_h100.json")
    three = "three_%d:%d:%d" % tuple(json.load(open(fx))["three"]["table"][0][0][0]) if os.path.exists(fx) else ref
    heldout_table(out, "hoLC", SOURCES["lc_h100"], three, "")
    heldout_table(out, "hoE", SOURCES["eval2_h100"], ref, "", fig="fig_heldout_eval2.pdf",
                  pairs=[("adaptive_mg_gate_h100", "three_7:2:15"), ("adaptive_mg_gate_h100@L10lc", "three_L10lc:7:2:15"),
                         ("three_L10lc:7:2:15", "three_7:2:15"), ("adaptive_mg_gate_h100@L10lc", "three_7:2:15")],
                  same=same_text("eval2", "same_eval2"))
    heldout_table(out, "hoS", SOURCES["eval3_h100"], ref, "",  # seed 1: new texts, same 21 problems
                  pairs=[("adaptive_mg_gate_h100", "three_7:2:15"), ("adaptive_mg_gate_h100@L10lc", "three_L10lc:7:2:15"),
                         ("three_L10lc:7:2:15", "three_7:2:15")],
                  same=same_text("eval3", "same_eval3"))
    heldout_table(out, "dec", SOURCES["decode_lc"], "three_8:2:15", "")
    # laptop: held-out runs, reference from the laptop policy report if one exists
    rep = sorted(glob.glob(os.path.join(SOURCES["policy_m3"], "**", "report_m3pro.json"), recursive=True))
    ref_m3 = "copy_m2"
    if rep:
        rm = json.load(open(rep[-1]))
        ref_m3 = action_key(rm["top_fixed"][0][0]) or ref_m3
        N["pol-m3-file"] = tex_esc(os.path.relpath(rep[-1], ROOT))
        put("pol-m3-n", len(rm.get("tuning_ids", [])))
        for k in ("table", "schedule"):
            v = rm.get("crossfit_vs_fixed", {}).get(k)
            if v:
                put(f"pol-m3-{k}-cf", v["geomean"])
                N[f"pol-m3-{k}-cf-ci"] = f"[{v['lo']:.3f}, {v['hi']:.3f}]"
                put(f"pol-m3-{k}-cf-ahead", v["ahead"])
        g = dict(re.findall(r"\b(m|passes|cap)=(\d+)", rm["top_fixed"][0][0]))
        dr = re.search(r"drafter=\('(\w+)', (\d+)\)", rm["top_fixed"][0][0])
        N["pol-m3-best"] = (f"{dr.group(1)} $W = {int(dr.group(2)):,}$ ".replace(",", "{,}") if dr else "copy ") + \
            (f"{g['m']}:{g['passes']}:{g['cap']}" if g.get("passes") != "0" else f"m{g['m']}")
        sp = rm["tuning_in_sample"]["speedup"]
        put("pol-m3-fixed", sp["fixed_best"])
        put("pol-m3-copy", sp["fixed_copy"])
        put("pol-m3-table", sp["policy"])
        vs = rm["tuning_in_sample"]["vs_fixed_best"]
        for k, lab in (("policy", "table-ins"), ("fixed_copy", "copy-vs-best")):
            put(f"pol-m3-{lab}", vs[k]["geomean"])
            N[f"pol-m3-{lab}-ci"] = f"[{vs[k]['lo']:.3f}, {vs[k]['hi']:.3f}]"
            put(f"pol-m3-{lab}-ahead", vs[k]["ahead"])
        h = rm["halves"]
        pct("pol-m3-halves-agree", h["action_agreement_visit_weighted"], 0)
        put("pol-m3-half-ab", h["A_on_B_vs_fixed"]["geomean"])
        put("pol-m3-half-ba", h["B_on_A_vs_fixed"]["geomean"])
        pct("pol-m3-table-cf-pct", rm["crossfit_vs_fixed"]["table"]["geomean"] - 1, 1)
        by = rm["tuning_in_sample"]["by_L"]
        for b, (x, y) in enumerate(zip(by["policy"], by["fixed_best"])):
            pct(f"pol-m3-table-b{b}", x / y - 1, 1)
    same_text("m3", "same_m3", ref_arm="copy:m2")  # keys only: the hoM (laptop held-out) table's reference is three levels
    heldout_table(out, "hoM", SOURCES["heldout_m3"], ref_m3, "", fig="fig_heldout_m3.pdf",
                  pairs=[("adaptive_mg_gate_m3pro", "adaptive_thr_m3pro")])
    gate_m3()
    node_vs_task()
    upper()
    final_tables()
    two_seeds(out)
    # laptop position-resolved timing: records with prefix_tokens (mlx/decoder.py --prefix_from --at N)
    recs = records(SOURCES["pos_m3"]) if os.path.isdir(SOURCES["pos_m3"]) else []
    path = os.path.join(out, "figs", "tab_posM.tex")
    if not recs:
        open(path, "w").write("% written by figures/superrun_figs.py\n\\multicolumn{6}{l}{\\pending{"
                              + tex_esc(os.path.relpath(SOURCES["pos_m3"], ROOT)) + ": no runs yet}} \\\\\n")
        placeholder(out, "fig_pos_m3.pdf", f"pending: {os.path.relpath(SOURCES['pos_m3'], ROOT)} (laptop speed at 2K/8K/16K/24K)")
        return
    Ns = sorted({r["prefix_tokens"] for r in recs})
    probs = sorted({r["problem"] for r in recs}, key=lambda p: (kind_of().get(p) != "math", p))
    rows = ["problem, arm & " + " & ".join(f"$N$ = {n / 1000:g}K" for n in Ns) + " \\\\", "\\midrule"]
    fig, axs = plt.subplots(1, len(probs), figsize=(5.5, 2.0), squeeze=False)
    for ax, p in zip(axs[0], probs):
        rp = [r for r in recs if r["problem"] == p]
        first = str(rp[0].get("drafter", "")).split(",")[0]
        arms = sorted({k for r in rp for k in r["runs"]})
        for i, a in enumerate(arms):
            ys = []
            for n in Ns:
                sp = [r["runs"][a]["speedup"] for r in rp if r["prefix_tokens"] == n and a in r["runs"]]
                ys.append(geo(sp) if sp else np.nan)
                put(f"posM-{akey(p)}-{akey(a)}-N{n}", ys[-1])
            rows.append(f"{tex_esc(p)}, {arm_label(a, first)} & " +
                        " & ".join("--" if not np.isfinite(y) else f"{y:.2f}" for y in ys) + " \\\\")
            ax.plot([n / 1000 for n in Ns], ys, marker=MARK[i % 6], color=GRAY[i % 3], ls=LS[i % 4], lw=1, ms=3,
                    label=re.sub(r"\$[^$]*\$", "", arm_label(a, first)))
        ax.set_title(p, fontsize=7)
        ax.set_xlabel("position N (K tokens)", fontsize=7)
        ax.tick_params(labelsize=7)
        style(ax)
    axs[0][0].set_ylabel("speedup over plain after N", fontsize=7)
    axs[0][-1].legend(fontsize=5.5, frameon=False)
    put("posM-nprob", len(probs))
    N["posM-Ns"] = ", ".join(f"{n / 1000:g}K" for n in Ns)
    put("posM-tokens", int(recs[0].get("N", 0)))
    open(path, "w").write("% written by figures/superrun_figs.py\n" + "\n".join(rows) + "\n")
    save(fig, out, "fig_pos_m3.pdf")


def gate_m3():
    g = load("gate_rule_m3")
    if g:
        put("mg3-theta", g["theta_corrected"][0], 2)
        put("mg3-theta-long", g["theta_corrected"][-1], 2)
        put("mg3-points", g["points"])
        v = g["corrected_vs_fixed"]
        put("mg3-corr", v["geomean"])
        N["mg3-corr-ci"] = f"[{v['lo']:.3f}, {v['hi']:.3f}]"
        put("mg3-n", v["n"])
        put("mg3-corr-ahead", v["ahead"])
        cf = g["crossfit"]
        for k, lab in (("combined_vs_fixed", "comb"), ("combined_vs_gate", "comb-vs-gate"), ("gate_vs_fixed", "gate"),
                       ("table_vs_fixed", "table")):
            put(f"mg3-cf-{lab}", cf[k]["geomean"])
            N[f"mg3-cf-{lab}-ci"] = f"[{cf[k]['lo']:.3f}, {cf[k]['hi']:.3f}]"
        dec = g["by_margin_decile"]
        put("mg3-dx-low", dec[0]["dx_measured"], 2)
        put("mg3-dxplug-low", dec[0]["dx_plugin"], 2)
        put("mg3-dk-low", dec[0]["lambda_dk_measured"], 2)
    m = load("margin_m3")
    if m:
        v = m["tuning_in_sample"]
        put("mg3-ins", v["geomean"])
        N["mg3-ins-ci"] = f"[{v['lo']:.3f}, {v['hi']:.3f}]"
        put("mg3-half-ab", m["halves"]["A_on_B"]["geomean"])
        put("mg3-half-ba", m["halves"]["B_on_A"]["geomean"])
        put("mg3-lambda", m["lambda_rule_in_sample"]["geomean"])
        put("mg3-extra", m["extra_only_in_sample"]["geomean"])


def final_tables():
    """Final per-test tables (model/out/prelim/final_tables.json): ft-<dev>-<arm>-vs-<baseline>[-<split>]-<est>."""
    d = load("final")
    if not d:
        return
    est = {"measured seed 0": "m0", "measured seed 1": "m1", "measured two seeds": "m2",
           "same text seed 0": "s0", "same text seed 1": "s1"}
    for dev, t in d.items():
        for r in t["rows"]:
            k = f"ft-{dev}-{akey(r['adaptive'].replace('adaptive:', ''))}-vs-{akey(r['baseline'])}"
            N[k + "-verdict"] = r["verdict"]
            N[k + "-basis"] = r.get("verdict_basis", "")
            for split, v in r["splits"].items():
                sp = "" if split == "all" else "-" + split
                for name, e in est.items():
                    if v.get(name):
                        put_ci(f"{k}{sp}-{e}", v[name])


def two_seeds(out):
    """Seed 0 and seed 1 per problem, geometric mean of the two seeds' measured ratios (problem as the unit)."""
    r0 = {r["id"]: r for r in records(SOURCES["eval2_h100"])}
    r1 = {r["id"]: r for r in records(SOURCES["eval3_h100"])}
    kinds = kind_of()
    for a, b in (("three_L10lc:7:2:15", "three_7:2:15"),):
        ids = [i for i in r0 if i in r1 and all(x in r0[i]["runs"] and x in r1[i]["runs"] for x in (a, b))]
        rat = {i: float(np.sqrt(np.prod([r[i]["runs"][a]["speedup"] / r[i]["runs"][b]["speedup"] for r in (r0, r1)])))
               for i in ids}
        k = f"ho2-{akey(a)}-over-{akey(b)}"
        put_ratio(k, list(rat.values()))
        for kd in ("math", "code"):
            put_ratio(f"{k}-{kd}", [x for i, x in rat.items() if kinds.get(i) == kd])


def upper():
    """Upper estimate of adaptive gain under model (A) (model/upper.py), the gate threshold derived from the fixed
    setting (gate_derive_*), and the H100 drafter margins on the device against the local ones."""
    for dev, key in (("h100", "upper_h100"), ("m3", "upper_m3")):
        u = load(key)
        if not u:
            continue
        pct(f"up-{dev}-cells", u["upper_over_best_fixed"]["cells"], 1)
        pct(f"up-{dev}-perfect", u["upper_over_best_fixed"]["per_state"], 0)
        pct(f"up-{dev}-copycells", u["families"]["copy_only"]["upper_over_best_fixed"]["cells"], 1)
        put_ci(f"up-{dev}-select", u["per_problem_choice"])
        v = u["per_problem_choice"]
        pct(f"up-{dev}-select-pct", v["geomean"] - 1, 1)
        N[f"up-{dev}-select-pct-ci"] = f"[{100 * (v['lo'] - 1):.1f}, {100 * (v['hi'] - 1):.1f}]"
        for t, v in u.get("tables", {}).items():
            tk = "gate" if "gate" in t else "table"
            put_ci(f"up-{dev}-{tk}-ins", v)
            pct(f"up-{dev}-{tk}-ins-pct", v["geomean"] - 1, 1)
    for dev, key in (("h100", "gate_derive_h100"), ("m3", "gate_derive_m3")):
        g = load(key)
        if not g:
            continue
        put_ci(f"gd-{dev}-derived", g["derived_vs_fixed_crossfit"])
        put_ci(f"gd-{dev}-searched", g["searched_vs_fixed_same_problems"])
        put(f"gd-{dev}-theta-searched", g["theta_searched"][0], 2)
        th = [t for h in g["halves"].values() for t in h["theta"]]
        put(f"gd-{dev}-theta-min", min(th), 1)
        put(f"gd-{dev}-theta-max", max(th), 1)
    m = load("margin_device")
    if m:
        put("md-theta", float(m["theta"]), 2)
        for dr, v in m["drafters"].items():
            for src in ("device", "local"):
                if src in v:
                    k = f"md-{akey(dr)}-{src}"
                    put(k + "-below", v[src]["p_right_below_theta"], 2)
                    put(k + "-above", v[src]["p_right_above_theta"], 2)
                    pct(k + "-share-below", v[src]["share_below_theta"], 0)


def node_vs_task():
    """Three levels over copy drafts on the 21 H100 tuning traces under two nodes' costs, and as measured on the
    validation runs (model/out/prelim/node_vs_task.json)."""
    d = load("node_vs_task")
    if not d:
        return
    for name, v in d["predicted"].items():
        node = name.split()[0]
        for k in ("math", "code", "all"):
            put(f"nt-{node}-{k}", v[k]["geomean"])
            N[f"nt-{node}-{k}-ci"] = f"[{v[k]['lo']:.3f}, {v[k]['hi']:.3f}]"
            put(f"nt-{node}-{k}-ahead", v[k]["ahead"])
        # per-problem oracle choice between the two fixed settings, over copy drafts: headroom a task-aware policy has
        pct(f"nt-{node}-select-pct", geo([max(1.0, x) for x in v["all"]["per_problem"].values()]) - 1, 1)
    for k in ("math", "code", "all"):
        v = d["measured"][k]  # validation runs: few problems per kind, no interval
        put(f"nt-measured-{k}", v["geomean"])
        put(f"nt-measured-{k}-ahead", v["ahead"])
        put(f"nt-measured-{k}-n", v["n"])
    N["nt-measured-node"] = d["node"]
    N["nt-measured-pair"] = " over ".join(tex_esc(x) for x in d["pair"])
    for k in ("math", "code"):
        a, b = N.get(f"nt-node2641-{k}"), N.get(f"nt-node2900-{k}")
        if a and b:
            put(f"nt-{k}-diff", 100 * (float(a) - float(b)), 1)


# ---------------------------------------------------------------------------------------------- main
def write_numbers(out):
    lines = ["% Written by project_single_stream/figures/superrun_figs.py; do not edit. \\V{key} prints a value;",
             "% a key that is not defined here prints a red pending marker.",
             r"\providecommand{\pending}[1]{\textcolor{red}{[pending: #1]}}",
             r"\providecommand{\V}[1]{\ifcsname sr@#1\endcsname\csname sr@#1\endcsname\else\pending{#1}\fi}"]
    for k in sorted(N):
        lines.append(f"\\expandafter\\def\\csname sr@{k}\\endcsname{{{N[k]}}}")
    open(os.path.join(out, "numbers.tex"), "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="folder for numbers.tex and figs/")
    ap.add_argument("--no_traces", action="store_true", help="skip the trace statistics (slow on the first run)")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "figs"), exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42, "font.size": 8, "axes.linewidth": 0.6,
                         "hatch.linewidth": 0.5})
    costs(a.out)
    reproduce()
    validation(a.out)
    prediction(a.out)
    bound(a.out)
    l10lc(a.out)
    if not a.no_traces:
        trs = {"h100": trace_summary("h100", SOURCES["traces_h100"]), "m3": trace_summary("m3", SOURCES["traces_m3"])}
        copy_and_drafter(a.out, trs)
        margins()
    pending(a.out)
    summary_figs(a.out)
    write_numbers(a.out)
    print(f"{len(N)} numbers -> {os.path.join(a.out, 'numbers.tex')}")


if __name__ == "__main__":
    main()
