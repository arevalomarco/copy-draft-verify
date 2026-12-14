"""Where does the cost of extra rows come from on this machine? Times an n-row pass of the 4-bit 4B three ways:
whole, with attention replaced by a no-op (so only the quantized layers and the head remain), and without
the output head. Differences give the share of attention, of the head and of the layer stack by row count.

  uv run --python 3.11 --with mlx==0.32.5 --with mlx-lm --with numpy python diag/row_cost.py
"""

import json
import os
import random
import sys
import time

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import models as C
import mlx_lm.models.qwen3 as Q3

REPS = 15
STOCK = Q3.scaled_dot_product_attention


def no_attn(queries, keys, values, cache=None, scale=1.0, mask=None):
    """Same output shape as attention, no reads of the cache: each query head gets its KV head's last
    n value rows."""
    G = queries.shape[1] // values.shape[1]
    n = queries.shape[2]
    return mx.repeat(values[:, :, -n:, :], G, axis=1) + queries * 0


def timed(fn, cache, toks, n):
    x = mx.array(toks[:n])[None]
    t0 = time.perf_counter()
    y = fn(x, cache)
    mx.eval(y, [c.keys for c in cache])
    dt = time.perf_counter() - t0
    for c in cache:
        c.trim(n)
    return dt * 1e3


def main():
    mx.set_cache_limit(int(1e9))
    model, _ = C.load_model(C.TARGET)
    whole = lambda x, c: mx.argmax(model(x, cache=c)[0], axis=-1)  # noqa: E731
    nohead = lambda x, c: model.model(x, cache=c)[0, :, :8].sum()  # noqa: E731
    random.seed(0)
    ctxs, rows = (64, 4096, 30000), (1, 2, 3, 4, 8, 9)
    toks = [random.randrange(1000, 100000) for _ in range(max(ctxs) + 64)]
    cache = C.make_cache(model)
    have, out = 0, {}
    for L in ctxs:
        while have < L:
            j = min(have + 512, L)
            model(mx.array(toks[have:j])[None], cache=cache)
            mx.eval([c.keys for c in cache])
            mx.clear_cache()
            have = j
        rt = toks[L:L + max(rows)]
        res = {}
        for name, fn, attn in (("whole", whole, STOCK), ("no_attention", whole, no_attn), ("no_head", nohead, STOCK),
                               ("no_attention_no_head", nohead, no_attn)):
            Q3.scaled_dot_product_attention = attn
            for _ in range(3):
                timed(fn, cache, rt, 1)
            res[name] = {n: float(np.median([timed(fn, cache, rt, n) for _ in range(REPS)])) for n in rows}
        Q3.scaled_dot_product_attention = STOCK
        out[L] = res
        t1 = res["whole"][1]
        print(f"\ncontext {L}: one-row pass {t1:.2f} ms. Columns: ms (as a multiple of that one-row pass)")
        print("rows | whole | attention | output head | 36 layers without attention")
        for n in rows:
            att = res["whole"][n] - res["no_attention"][n]
            head = res["no_attention"][n] - res["no_attention_no_head"][n]
            rest = res["no_attention_no_head"][n]
            print(f"{n:4d} | {res['whole'][n]:6.2f} ({res['whole'][n] / t1:.2f}) | {att:6.2f} ({att / t1:.2f}) | {head:6.2f} ({head / t1:.2f}) | {rest:6.2f} ({rest / t1:.2f})", flush=True)
    json.dump(out, open(os.path.join(C.HERE, "out", "kdiag_m1max.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
