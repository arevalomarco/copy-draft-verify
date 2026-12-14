"""Pick the fastest multi-row attention path per pass shape, on the machine this runs on.

MLX chooses its attention kernel from the number of query rows, the group size and the chip, and for 5 to 8
rows its choice is not the fastest one available: padding each KV head's query group with zero heads routes
the call to MLX's split kernel, which costs the same for any 2 to 8 rows (measured on
the M3 Pro; it holds on an M1 Max too). Which row counts gain depends on the machine, the model's group
size and the context length, so this module measures instead of assuming:

  python attn_routing.py tune            # times stock and padded calls per (group size, context, rows), a few minutes
  attn_routing.install()                 # in a decoder: route mlx-lm's attention through the measured table

The table is stored per chip (out/attn_table_<arch>.json). Timings are chained (each call depends on
the previous one), because MLX overlaps independent kernels and unchained timings mislead. Padded and stock
calls agree to rounding (max abs error against a float32 reference is printed by the tuner); neither is
bit-identical to a one-row pass, which is already true of every stock multi-row pass.
"""

import json
import os
import sys
import time

import mlx.core as mx

HERE = os.path.dirname(os.path.abspath(__file__))
HKV, D = 8, 128
TABLE = None


def arch():
    return mx.device_info().get("architecture", "unknown")


def table_path():
    return os.path.join(HERE, "out", f"attn_table_{arch()}.json")


def split_pad(q, k, v, scale, gpad):
    """Pad each KV head's query group with zero heads up to gpad (gpad * rows > 32), call MLX's fused
    attention (which then takes its split kernel), and drop the padding."""
    _, H, n, Dh = q.shape
    Hkv = k.shape[1]
    G = H // Hkv
    qg = q.reshape(1, Hkv, G, n, Dh)
    qg = mx.concatenate([qg, mx.zeros((1, Hkv, gpad - G, n, Dh), dtype=q.dtype)], axis=2)
    o = mx.fast.scaled_dot_product_attention(qg.reshape(1, Hkv * gpad, n, Dh), k, v, scale=scale, mask="causal")
    return o.reshape(1, Hkv, gpad, n, Dh)[:, :, :G].reshape(1, H, n, Dh)


def gpad_for(n, G):
    g = G
    while g * n <= 32:
        g += 1
    return g


def choose(table, G, n, N):
    """Variant for G heads per KV head, n rows, N keys: "stock" or "split"."""
    t = table.get(str(G))
    if not t or not (2 <= n <= 8):
        return "stock"
    Ls = sorted(int(x) for x in t)
    L = min(Ls, key=lambda x: abs((x + 1) / (N + 1) - 1) if x <= N else (x / max(N, 1)))  # nearest tuned context
    return t[str(L)].get(str(n), {}).get("best", "stock")


def install(table=None):
    """Route mlx-lm's Qwen3 attention through the table. Returns False (and changes nothing) if this chip
    has not been tuned."""
    global TABLE
    import mlx_lm.models.qwen3 as Q3

    if table is None:
        if not os.path.exists(table_path()):
            return False
        table = json.load(open(table_path()))
    TABLE = table
    stock = getattr(Q3, "_stock_sdpa", Q3.scaled_dot_product_attention)
    Q3._stock_sdpa = stock

    def sdpa(queries, keys, values, cache, scale, mask):
        n = queries.shape[2]
        if isinstance(mask, str) and mask == "causal" and 2 <= n <= 8 and queries.shape[-1] == D:
            G = queries.shape[1] // keys.shape[1]
            if choose(TABLE, G, n, keys.shape[2]) == "split":
                return split_pad(queries, keys, values, scale, gpad_for(n, G))
        return stock(queries, keys, values, cache=cache, scale=scale, mask=mask)

    Q3.scaled_dot_product_attention = sdpa
    return True


def uninstall():
    import mlx_lm.models.qwen3 as Q3

    if hasattr(Q3, "_stock_sdpa"):
        Q3.scaled_dot_product_attention = Q3._stock_sdpa


def _chained(fn, qs):
    outs, x = [], None
    for j, q in enumerate(qs):
        o = fn(q if x is None else q + x, j)
        outs.append(o)
        x = (o[:, :1, :1, :1] * 0).astype(o.dtype)
    return outs


def _bench(fn, qs, iters=3, repeats=5):
    mx.eval(_chained(fn, qs))
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(iters):
            mx.eval(_chained(fn, qs))
        ts.append((time.perf_counter() - t0) / (iters * len(qs)))
    return sorted(ts)[len(ts) // 2] * 1e3


def tune(groups=(4, 2), Ls=(1024, 4096, 16384, 30000), rows=(2, 3, 4, 5, 6, 7, 8), P=12):
    """Time stock and padded attention for every shape and write the table for this chip."""
    scale = D**-0.5
    DT = mx.bfloat16
    mx.random.seed(0)
    table = {"_arch": arch(), "_mlx": mx.__version__}
    for G in groups:
        H = G * HKV
        table[str(G)] = {}
        for L in Ls:
            alloc = (-(-(L + max(rows)) // 256) + 1) * 256
            bufs = []
            for _ in range(P):
                kb = mx.zeros((1, HKV, alloc, D), dtype=DT)
                vb = mx.zeros((1, HKV, alloc, D), dtype=DT)
                kb[:, :, :L + max(rows)] = (mx.random.normal((1, HKV, L + max(rows), D)) * 1.5).astype(DT)
                vb[:, :, :L + max(rows)] = mx.random.normal((1, HKV, L + max(rows), D)).astype(DT)
                mx.eval(kb, vb)
                bufs.append((kb, vb))
            cells = {}
            q1 = [mx.random.normal((1, H, 1, D)).astype(DT) for _ in range(P)]
            t1 = _bench(lambda q, j: mx.fast.scaled_dot_product_attention(q, bufs[j][0][:, :, :L + 1], bufs[j][1][:, :, :L + 1], scale=scale), q1)
            for n in rows:
                N = L + n
                ks = [b[0][:, :, :N] for b in bufs]
                vs = [b[1][:, :, :N] for b in bufs]
                qs = [mx.random.normal((1, H, n, D)).astype(DT) for _ in range(P)]
                mx.eval(qs)
                qf = qs[0].astype(mx.float32).reshape(HKV, G * n, D) * scale
                s = (qf @ ks[0][0].astype(mx.float32).transpose(0, 2, 1)).reshape(HKV, G, n, N)
                s = mx.where((mx.arange(N)[None, :] <= N - n + mx.arange(n)[:, None]), s, -float("inf"))
                ref = (mx.softmax(s, axis=-1).reshape(HKV, G * n, N) @ vs[0][0].astype(mx.float32)).reshape(1, H, n, D)
                f_stock = lambda q, j: mx.fast.scaled_dot_product_attention(q, ks[j], vs[j], scale=scale, mask="causal")  # noqa: E731
                gp = gpad_for(n, G)
                f_split = lambda q, j: split_pad(q, ks[j], vs[j], scale, gp)  # noqa: E731
                c = {"stock_ms": _bench(f_stock, qs), "split_ms": _bench(f_split, qs),
                     "stock_err": float(mx.abs(f_stock(qs[0], 0).astype(mx.float32) - ref).max()),
                     "split_err": float(mx.abs(f_split(qs[0], 0).astype(mx.float32) - ref).max())}
                c["best"] = "split" if c["split_ms"] < 0.97 * c["stock_ms"] else "stock"  # switch only for a clear gain
                cells[str(n)] = c
                mx.clear_cache()
            cells["_one_row_ms"] = t1
            table[str(G)][str(L)] = cells
            print(f"G={G} L={L:6d} one row {t1:.3f} ms | " + "  ".join(
                f"n={n}: {cells[str(n)]['stock_ms']:.2f}/{cells[str(n)]['split_ms']:.2f} {cells[str(n)]['best']}" for n in rows), flush=True)
            del bufs
            mx.clear_cache()
    os.makedirs(os.path.dirname(table_path()), exist_ok=True)
    json.dump(table, open(table_path(), "w"), indent=1)
    print("wrote", table_path(), "(cells: stock ms / padded ms per attention call, and the choice)")
    return table


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "tune":
        tune()
    else:
        print(__doc__)
