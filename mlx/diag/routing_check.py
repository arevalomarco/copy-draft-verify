"""Whole-pass effect of the tuned attention routing on the 4-bit 4B: time of an n-row pass with stock MLX
routing and with attn_routing installed, and how closely the two passes agree on a real trace.

  python diag/routing_check.py        (needs out/attn_table_<arch>.json from `python attn_routing.py tune`)
"""

import json
import os
import random
import sys

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import attn_routing
import models as C
from cost import extend, timed
from traces import load_traces

REPS = 15


def main():
    mx.set_cache_limit(int(1e9))
    model, tok = C.load_model(C.TARGET)
    random.seed(0)
    ctxs, rows = (4096, 16384, 30000), (1, 2, 4, 5, 6, 8)
    toks = [random.randrange(1000, 100000) for _ in range(max(ctxs) + 64)]
    cache = C.make_cache(model)
    have, out = 0, {}
    print("n-row pass over a one-row pass (stock routing -> tuned routing)")
    for L in ctxs:
        have = extend(model, cache, toks, L, have)
        rt = toks[L:L + max(rows)]
        res = {}
        for name in ("stock", "tuned"):
            attn_routing.install() if name == "tuned" else attn_routing.uninstall()
            for _ in range(3):
                timed(model, cache, rt, 1)
            res[name] = {n: float(np.median([timed(model, cache, rt, n) for _ in range(REPS)])) for n in rows}
        attn_routing.uninstall()
        out[L] = res
        t1 = res["stock"][1]
        print(f"context {L:6d} (one row {t1:.1f} ms): " + "  ".join(
            f"n={n}: {res['stock'][n] / t1:.2f} -> {res['tuned'][n] / t1:.2f}" for n in rows if n > 1), flush=True)
    del cache
    mx.clear_cache()
    # agreement on a real trace: 8-row passes at many positions, stock against tuned
    t = [x for x in load_traces(tok) if x["id"] == "m2"][0]
    seq = list(t["prompt"]) + list(t["gen"])
    P = len(t["prompt"])
    same = tot = 0
    worst = []
    for name in ("stock", "tuned"):
        attn_routing.install() if name == "tuned" else attn_routing.uninstall()
        cache = C.make_cache(model)
        model(mx.array(seq[:P])[None], cache=cache)
        outs = []
        for a in range(P, len(seq) - 8, 8):
            lg = model(mx.array(seq[a:a + 8])[None], cache=cache)[0].astype(mx.float32)
            mx.eval(lg)
            outs.append((np.array(mx.argmax(lg, axis=-1)), lg))
        if name == "stock":
            ref = outs
        else:
            for (a1, l1), (a2, l2) in zip(ref, outs):
                same += int((a1 == a2).sum())
                tot += len(a1)
                worst.append(float(mx.abs(l1 - l2).max()))
    attn_routing.uninstall()
    print(f"8-row passes over trace m2: argmax equal at {same}/{tot} rows ({100 * same / tot:.2f}%), "
          f"max abs logit difference median {np.median(worst):.3f}, largest {max(worst):.3f}")
    out["agreement"] = {"same": same, "total": tot, "median_max_abs_logit_diff": float(np.median(worst)), "max": max(worst)}
    json.dump(out, open(os.path.join(C.HERE, "out", f"kwhole_{attn_routing.arch()}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
