"""Tables for decoder.py runs (one JSON per problem in <run dir>/three/): python summarize.py <run dir> [<run dir> ...]"""

import glob
import json
import os
import random
import sys


def boot(xs, n=2000, seed=0):
    r = random.Random(seed)
    ys = sorted(sum(xs[r.randrange(len(xs))] for _ in xs) / len(xs) for _ in range(n))
    return ys[int(0.025 * n)], ys[int(0.975 * n) - 1]


def main(dirs):
    out = []
    for d in dirs:
        recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "three", "*.json")))]
        if not recs:
            out.append(f"## {d}: no runs")
            continue
        r0 = recs[0]
        name = r0["drafter"]  # a saved folder .../<run>/model is reported as <run>
        if name.rstrip("/").endswith("/model"):
            name = os.path.basename(os.path.dirname(name.rstrip("/")))
        c = r0["pass_ms_at_4k"]
        out += [f"## {os.path.basename(os.path.normpath(d))}: drafter {name}, {r0['drafter_layers']} layers, window {r0['window']}, "
                f"{r0['gpu']}, {len(recs)} problems, {sum(r['N_plain'] for r in recs):,} plain tokens", "",
                f"Pass at 4K context: target {c['target_1row_ms']:.2f} ms (8 rows {c['target_8row_ms']:.2f}); drafter "
                f"{c['drafter_1row_ms']:.2f} ms = {c['drafter_1row_ms'] / c['target_1row_ms']:.2f} of a target pass (3 rows {c['drafter_3row_ms']:.2f}).",
                f"Plain decoding {sum(r['plain_tok_s'] for r in recs) / len(recs):.0f} tok/s; plain after / before per problem: "
                + ", ".join(f"{r['plain_drift']:.3f}" for r in recs), "",
                "| decoder | speedup over plain [95%] | tokens per target pass | target accepts | drafter passes per cycle |", "|---|---|---|---|---|"]
        cfgs = [k for k in r0["runs"] if all(k in r["runs"] for r in recs)]  # a restart can change the arm set
        mean = {}
        for k in cfgs:
            v = [r["runs"][k]["speedup"] for r in recs]
            lo, hi = boot(v)
            mean[k] = sum(v) / len(v)
            q = [r["runs"][k] for r in recs]
            n = "cycles" if "cycles" in q[0] else "passes"
            tpp = sum(x["N"] for x in q) / sum(x[n] for x in q)
            acc = f"{sum(x['accepted'] for x in q) / max(1, sum(x['tentative'] for x in q)):.3f}" if n == "cycles" else ""
            dp = f"{sum(x['drafter_passes'] for x in q) / sum(x['cycles'] for x in q):.2f}" if n == "cycles" else ""
            out.append(f"| {k} | {mean[k]:.3f} [{lo:.3f}, {hi:.3f}] | {tpp:.2f} | {acc} | {dp} |")
        bc = max((k for k in cfgs if k.startswith("copy")), key=mean.get, default=None)
        bt = max((k for k in cfgs if k.startswith("three")), key=mean.get, default=None)
        if bc is None or bt is None:
            out.append("")
            continue
        ratio = [r["runs"][bt]["speedup"] / r["runs"][bc]["speedup"] for r in recs]
        lo, hi = boot(ratio)
        out += ["", f"Best three-level setting {bt} over {bc}, per problem: mean {sum(ratio) / len(ratio):.3f} [{lo:.3f}, {hi:.3f}], "
                f"ahead on {sum(x > 1 for x in ratio)} of {len(ratio)} (setting picked on these problems).",
                "Per problem (" + bt + " / " + bc + "): " + ", ".join(f"{r['id'].replace('aime-2024-', '')} {x:.2f}" for r, x in zip(recs, ratio)), ""]
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1:])
