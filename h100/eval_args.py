"""decoder.py arguments for an evaluation from a policy folder (fixed_h100.json as model/compile.py writes it:
{"copy": one-cell policy, "three": one-cell policy}; policy_h100*.json, docs/FORMATS.md section 4).

  python eval_args.py <policy dir> <split.json> [--copy] [--lc <drafter dir> [--lc_policies]] [--pattern glob] [--ids a,b]

Arms: copy drafts at the best fixed m (--copy), the best fixed three-level setting (its window is --window),
every policy with its own drafter and window; with --lc also the best fixed setting with that drafter (named by its folder), and with --lc_policies
every policy with it. Without --ids: the held-out problems, math and code interleaved.
"""

import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pol")
    ap.add_argument("split")
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--lc", default="")
    ap.add_argument("--lc_policies", action="store_true")
    ap.add_argument("--max_policies", type=int, default=0, help="0 = all")
    ap.add_argument("--pattern", default="policy_h100*.json", help="policy files in the folder")
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    fx = json.load(open(os.path.join(a.pol, "fixed_h100.json")))
    m = fx["copy"]["table"][0][0][0][0]
    d, c = fx["three"]["drafter"], "%d:%d:%d" % tuple(fx["three"]["table"][0][0][0])
    pols = sorted(glob.glob(os.path.join(a.pol, a.pattern)))
    pols = pols[:a.max_policies] if a.max_policies else pols
    pj = {f: json.load(open(f)) for f in pols}
    pdr = {f: p.get("drafter") for f, p in pj.items()}
    drafts = {f for f, p in pj.items() if any(c[1] for a in p["table"] for b in a for c in b)}  # some cell runs the drafter
    drafters, cfg = [d] + sorted({x for x in pdr.values() if x and x != d}), [f"{d}:{c}"]
    if a.lc:
        lc = os.path.basename(a.lc.rstrip("/"))
        drafters.append(a.lc)
        cfg.append(f"{lc}:{c}")
        if a.lc_policies:
            pols += [f"{f}@{lc}" for f in pols if f in drafts]
    if a.ids:
        ids = a.ids.split(",")
    else:
        s = json.load(open(a.split))["heldout"]
        ids = [i for pair in zip(s["math"], s["code"]) for i in pair] + s["code"][len(s["math"]):]
    print(" ".join(["--ids", ",".join(ids), "--copy_m", str(m) if a.copy else ",", "--drafter", ",".join(drafters),
                    "--cfg", ",".join(cfg), "--window", str(fx["three"].get("W") or 1024), "--policy", ",".join(pols) or ","]))


if __name__ == "__main__":
    main()
