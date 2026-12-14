"""Drafter-margin calibration on the H100 itself vs the local fp32 traces the gate was fitted on.

  uv run --python 3.11 --with numpy python model/margin_device.py --device experiments/results/rtx/eval2_heldout/adaptive:mg_gate_h100 \
      --local experiments/results/cap/traces --theta 1.5127

device: teacher-forced drafter samples and margins computed on the H100 on one arm's texts (held-out problems);
local: the tuning traces' margins (fp32, off-device). Per drafter: P(drafter token right) by the local margin
deciles, the share of positions below theta and P(right) on each side of it.
"""

import argparse
import glob
import json
import os

import margin as MG
import numpy as np
from data import drafter_arrays, load_dir
from prelim import OUT, write_section

PROMPT_IDS = os.path.join(OUT, "prompt_ids.json")


def summary(trs, key, edges, theta):
    m = np.concatenate([np.asarray(t["dmargin"][key], dtype=float) for t in trs])
    right = np.concatenate([np.asarray(t["draft"][key]) == np.asarray(t["tokens"]) for t in trs])
    fin = np.isfinite(m)
    dec = [float(right[fin & (m >= lo) & (m < hi)].mean()) if (fin & (m >= lo) & (m < hi)).any() else None
           for lo, hi in zip(edges[:-1], edges[1:])]
    lo, hi = fin & (m < theta), (m >= theta) | ~fin
    return {"positions": int(len(m)), "share_inf": float(1 - fin.mean()), "share_below_theta": float(lo.mean()),
            "p_right_below_theta": float(right[lo].mean()), "p_right_above_theta": float(right[hi].mean()),
            "p_right_overall": float(right.mean()), "p_right_by_local_decile": dec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True, help="dir of <problem>.npz with tokens, draft_*, dmargin_*")
    ap.add_argument("--local", required=True, help="trace dir with local margins (tuning split)")
    ap.add_argument("--theta", type=float, required=True)
    a = ap.parse_args()
    ids = json.load(open(PROMPT_IDS))
    dev = []
    for f in sorted(glob.glob(os.path.join(a.device, "*.npz"))):
        z = np.load(f)
        draft, dmargin = drafter_arrays(z)
        pid = os.path.basename(f)[:-4]
        dev.append({"id": pid, "prompt": ids[pid], "tokens": z["tokens"].tolist(), "draft": draft, "dmargin": dmargin})
    loc = [t for t in load_dir(a.local) if t["split"] == "tuning" and t.get("dmargin")]
    rep = {"device": a.device, "local": a.local, "theta": a.theta, "drafters": {}}
    md = [f"Device margins: {a.device} ({len(dev)} held-out problems, that arm's texts, H100); local: {a.local} ({len(loc)} tuning "
          f"traces, fp32). theta = {a.theta:.2f} (the gate's threshold, fitted on local margins).", "",
          "| drafter | source | positions | share margin inf | share below theta | P(right) below / above theta | P(right) by local margin decile |",
          "|---|---|---|---|---|---|---|"]
    for key in sorted(set.intersection(*[set(t["dmargin"]) for t in dev])):
        ref = key if all(key in t["dmargin"] for t in loc) else (("L10", key[1]) if all(("L10", key[1]) in t["dmargin"] for t in loc) else None)
        if ref is None:
            continue
        edges = np.array(MG.calibration(loc, ref)["edges"][:-2] + [np.inf])  # drop the local maximum and the inf bin's edge
        out = {"device": summary(dev, key, edges, a.theta)}
        if ref == key:
            out["local"] = summary(loc, key, edges, a.theta)
        out["local_edges_from"] = f"{ref[0]}_w{ref[1]}"
        rep["drafters"][f"{key[0]}_w{key[1]}"] = out
        for src, v in out.items():
            if isinstance(v, dict):
                md.append(f"| {key[0]} W{key[1]} | {src} | {v['positions']} | {v['share_inf']:.2f} | {v['share_below_theta']:.2f} | "
                          f"{v['p_right_below_theta']:.2f} / {v['p_right_above_theta']:.2f} | "
                          + ", ".join("-" if x is None else f"{x:.2f}" for x in v["p_right_by_local_decile"]) + " |")
    json.dump(rep, open(os.path.join(OUT, "margin_device_h100.json"), "w"), indent=1)
    md.append("")
    md.append("Deciles are the local L10 margin deciles of the same window (for L10lc too, which has no local traces).")
    write_section("margin_device_h100", md, "Drafter margins on the H100 vs local fp32")
    print("\n".join(md))


if __name__ == "__main__":
    main()
