"""Turn one decoder.py recording (plain, fixed three levels 3:2:7, confidence gate) into demo/gate_data.js.

  uv run --python 3.11 --with mlx==0.32.5 --with mlx-lm --with numpy python demo/record_gate.py --raw <dir> --id aime-2024-I-10

<dir> holds decoder.py's --out (summary/) and --runs (runs/) for that problem; record_gate.sh makes both. No
model is loaded: every timing, token source and gate decision comes from the decoder's per-cycle log.
"""

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MLX = os.path.dirname(HERE)
ROOT = os.path.dirname(MLX)
sys.path.insert(0, MLX)
import models as C  # noqa: E402
from record import pieces  # noqa: E402

ARMS = [("plain", "plain", "Plain decoding", "One token per pass of the full model."),
        ("fixed", "three_base_3_2_7", "Three levels, fixed",
         "Copy up to 3 tokens, the small model always takes two passes, then the full model verifies."),
        ("gate", "adaptive_mg_gate_m3pro", "Three levels with the gate",
         "Copy up to 3 tokens, one small-model pass, a second only if it is sure, then the full model verifies.")]
POLICY = os.path.join(ROOT, "model", "out", "policy", "policy_m3pro_mg_gate.json")


def lane(key, name, how, run, toks, tok):
    cy = run["cycles"]
    src = "".join(cy["src"])
    assert len(src) == len(toks), (key, len(src), len(toks))
    t, n, events = 0.0, 0, []
    for ms, s in zip(cy["ms"], cy["src"]):
        t += ms
        n += len(s)
        events.append([round(t, 1), n])
    out = {"key": key, "name": name, "how": how, "tokens": len(toks), "seconds": t / 1e3, "tok_s": len(toks) / (t / 1e3),
           "pieces": pieces(tok, toks), "src": src, "events": events, "share": {k: src.count(k) / len(src) for k in "cdf"}}
    if key != "plain":
        # per cycle: drafter passes, tentative tokens, whether the full model accepted all of them, the margin on
        # the drafter's last own token (gate only; None = infinite: the sampler had a single candidate)
        mu = [None if m is None or m > 1e6 or math.isinf(m) else round(m, 2) for m in cy.get("mu_last", [None] * len(cy["r"]))]
        out["cycles"] = {"passes": cy["passes"], "tent": [r - 1 for r in cy["r"]],
                         "all": [int(a >= r) for a, r in zip(cy["accepted"], cy["r"])], "mu": mu}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "gate_data.js"))
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(C.TARGET)
    summ = json.load(open(glob.glob(os.path.join(a.raw, "summary", f"{a.id}_s0_*.json"))[0]))
    lanes, toks = [], {}
    for key, arm, name, how in ARMS:
        d = os.path.join(a.raw, "runs", arm)
        run = json.load(open(os.path.join(d, f"{a.id}.json")))
        toks[key] = np.load(os.path.join(d, f"{a.id}.tokens.npy")).tolist()
        lanes.append(lane(key, name, how, run, toks[key], tok))
    pol = json.load(open(POLICY))
    texts = {}
    for f in (os.path.join(ROOT, "h100", "data", "aime30.json"), os.path.join(MLX, "data", "problems.json")):
        texts.update({p["id"]: p["text"] for p in json.load(open(f))})
    final = json.load(open(os.path.join(ROOT, "model", "out", "prelim", "final_tables.json")))["laptop"]["rows"]
    head = next(r for r in final if r["adaptive"] == "adaptive:mg_gate_m3pro")["splits"]["all"]["measured seed 0"]
    by = {L["key"]: L for L in lanes}
    fd = next((i for i, (x, y) in enumerate(zip(toks["fixed"], toks["gate"])) if x != y), min(len(toks["fixed"]), len(toks["gate"])))
    base = 0.5 * (summ["plain_tok_s"] + summ["plain_repeat_tok_s"])
    meta = {"prompt_id": a.id, "prompt": texts.get(a.id, ""), "kind": summ["kind"], "cap": max(L["tokens"] for L in lanes),
            "chip": "applegpu_g15s", "mlx": summ["mlx"], "target": C.TARGET, "drafter": C.STUDENT + ", 4-bit",
            "theta": pol["margin_stop"][0], "theta_edges": pol["L_edges"], "theta_all": pol["margin_stop"],
            "max_passes": pol["max_passes"], "ratio": by["gate"]["tok_s"] / by["fixed"]["tok_s"],
            "plain_base_tok_s": base, "plain_drift": summ["plain_drift"], "same_until": fd,
            "report": {"ratio": head["geomean"], "lo": head["lo"], "hi": head["hi"], "n": head["n"], "ahead": head["ahead"]},
            "recorded": time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(os.path.join(a.raw, "runs", "plain", f"{a.id}.json"))))}
    with open(a.out, "w") as f:
        f.write("// written by demo/record_gate.py; replayed by the Gate tab of demo/race.html\nwindow.GATE = ")
        json.dump({"meta": meta, "runs": lanes}, f, separators=(",", ":"))
        f.write(";\n")
    print(f"{a.id}: gate/fixed {meta['ratio']:.3f} (tok/s plain {by['plain']['tok_s']:.1f}, fixed {by['fixed']['tok_s']:.1f}, "
          f"gate {by['gate']['tok_s']:.1f}); plain drift x{summ['plain_drift']:.3f}; texts agree for {fd} tokens; "
          f"wrote {a.out} ({os.path.getsize(a.out) // 1024} KB)")


if __name__ == "__main__":
    main()
