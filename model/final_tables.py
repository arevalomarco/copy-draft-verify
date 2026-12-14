"""Final per-device tables for the report from the heldout_<tag>.json files.

  uv run --python 3.11 --with numpy python model/final_tables.py

Per comparison (adaptive arm over a fixed arm): measured (the pre-registered test) for each seed and for the two
seeds with the problem as the unit (per-problem geometric mean of the seeds' ratios), and the model-priced
same-text ratio (both texts when both directions exist, else the corrected forward), all / math / code, with the
95% bootstrap over problems. Verdict = the pre-set test: measured, interval above 1.
"""

import json
import os

import numpy as np
import policy as PL
from prelim import OUT, write_section

SETS = {"h100": {"seed 0": "eval2", "seed 1": "eval3"}, "laptop": {"seed 0": "m3pro"}}
RULE = {"h100": "copy:m7", "laptop": "three:base:3:2:7"}
SAME_DRAFTER = {"adaptive:mg_gate_h100": "three:L10:7:2:15", "adaptive:mg_gate_h100@L10lc": "three:L10lc:7:2:15",
                "adaptive:thr_h100": "three:L10:7:2:15", "adaptive:thr_h100@L10lc": "three:L10lc:7:2:15",
                "adaptive:mg_gate_m3pro": "three:base:3:2:7", "adaptive:thr_m3pro": "three:base:3:2:7"}
NAMED = {"adaptive:thr_h100": "fitted on tuning; the H100 table named before any held-out run (cap)",
         "adaptive:mg_gate_h100": "fitted on tuning before eval2; arm fixed before eval2 ran",
         "adaptive:mg_gate_h100@L10lc": "arm fixed before eval2 ran; chosen as headline after eval2 (post hoc)",
         "adaptive:thr_h100@L10lc": "arm fixed before eval2 ran",
         "adaptive:mg_gate_m3pro": "fitted on tuning before the laptop held-out runs",
         "adaptive:thr_m3pro": "fitted on tuning before the laptop held-out runs"}


def ci(pairs):
    if not pairs:
        return None
    c = PL.ratio_ci([{"id": p, "speedup": v} for p, v in pairs], [{"id": p, "speedup": 1.0} for p, _ in pairs])
    return {k: c[k] for k in ("geomean", "lo", "hi", "ahead", "n")}


def main():
    out = {}
    md = ["Measured = ratio of measured speedups over plain (pre-registered); same text = model-priced, bias-corrected, both texts "
          "where both directions have drafter arrays, else forward only (n shown). Two seeds: per-problem geometric mean of the two "
          "seeds' measured ratios, problem as the unit. Verdict: pre-set test, measured interval above 1.", ""]
    for dev, sets in SETS.items():
        H = {s: json.load(open(os.path.join(OUT, f"heldout_{t}.json"))) for s, t in sets.items()}
        pairs = sorted({(x["arm"], x["baseline"]) for h in H.values() for x in h["same_text"]
                        if x["baseline"] in (RULE[dev], SAME_DRAFTER.get(x["arm"])) and "ctl" not in x["arm"]})
        rows = []
        md += [f"### {dev}", "", "| adaptive | baseline | split | measured seed 0 | measured seed 1 | measured, two seeds | same text seed 0 | same text seed 1 | verdict (pre-set) |",
               "|---|---|---|---|---|---|---|---|---|"]
        for arm, base in pairs:
            per = {s: {x["problem"]: x for x in h["same_text"] if (x["arm"], x["baseline"]) == (arm, base)} for s, h in H.items()}
            row = {"adaptive": arm, "baseline": base, "baseline_kind": "rule-chosen fixed" if base == RULE[dev] else "fixed three-level, same drafter",
                   "named": NAMED.get(arm, ""), "splits": {}}
            for k in ("all", "math", "code"):
                sel = {s: {p: x for p, x in v.items() if k == "all" or x["kind"] == k} for s, v in per.items()}
                r = {}
                for s, v in sel.items():
                    r[f"measured {s}"] = ci([(p, x["measured"]) for p, x in v.items()])
                    st = [(p, x["both_texts"] or x["forward_model_corrected"]) for p, x in v.items() if x["both_texts"] or x["forward_model_corrected"]]
                    r[f"same text {s}"] = ci(st)
                    if r[f"same text {s}"]:
                        r[f"same text {s}"]["both_texts_n"] = sum(1 for x in v.values() if x["both_texts"])
                if len(sel) == 2:
                    a, b = sel["seed 0"], sel["seed 1"]
                    r["measured two seeds"] = ci([(p, float(np.sqrt(a[p]["measured"] * b[p]["measured"]))) for p in a if p in b])
                row["splits"][k] = r
            two = row["splits"]["all"].get("measured two seeds")
            row["verdict_basis"] = "two seeds" if two else "seed 0"
            m = two or row["splits"]["all"]["measured seed 0"]
            row["verdict"] = "pass" if m and m["lo"] > 1 else "fail"
            rows.append(row)

            def f(c):
                if not c:
                    return "-"
                both = f"; both texts on {c['both_texts_n']}" if "both_texts_n" in c else ""
                return f"{c['geomean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] ({c['ahead']}/{c['n']}{both})"
            for k in ("all", "math", "code"):
                r = row["splits"][k]
                md.append(f"| {arm} | {base} | {k} | {f(r.get('measured seed 0'))} | {f(r.get('measured seed 1'))} | {f(r.get('measured two seeds'))} | "
                          f"{f(r.get('same text seed 0'))} | {f(r.get('same text seed 1'))} | "
                          f"{row['verdict'] + ' (' + row['verdict_basis'] + ')' if k == 'all' else ''} |")
        out[dev] = {"rule_chosen_fixed": RULE[dev], "sources": {s: f"model/out/prelim/heldout_{t}.json" for s, t in sets.items()}, "rows": rows}
        md += ["", "Named before held-out: " + "; ".join(f"{a}: {NAMED[a]}" for a in sorted({r['adaptive'] for r in rows}) if a in NAMED) + ".", ""]
    json.dump(out, open(os.path.join(OUT, "final_tables.json"), "w"), indent=1)
    write_section("final", md, "Final tables (report)")
    print("\n".join(md))


if __name__ == "__main__":
    main()
