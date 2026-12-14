"""Record a demo race: the same prompt decoded three ways, one after another, with a timestamp for every commit.

  uv run --python 3.11 --with mlx==0.32.5 --with mlx-lm --with numpy python demo/record.py [--id m7] [--tokens 1200]

Runs plain decoding, copy drafts with full verification, and the three-level decoder on one prompt, each alone
(so their speeds are the measured ones), then plain decoding again as a drift check. Writes demo/demo_data.js,
which demo/race.html replays side by side at the recorded speed. The runs are decoder.py's; its cycle log gives
the time of every commit and where each written token came from (c = a copy, d = the small model, f = the full
model).
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import mlx.core as mx  # noqa: E402

import decoder as D  # noqa: E402
import models as C  # noqa: E402


def events(st):
    """(seconds since the start, sources of the tokens committed) per cycle, from decoder.py's cycle log."""
    t, ev = 0.0, []
    for ms, src in zip(st["cycle_log"]["ms"], st["cycle_log"]["src"]):
        t += ms / 1e3
        ev.append((t, src))
    return ev


def pieces(tok, ids):
    """The text each token adds (a token that ends inside a multi-byte character adds nothing until it is complete)."""
    out, prev = [], ""
    for i in range(len(ids)):
        cur = tok.decode(ids[:i + 1])
        if cur.endswith("�"):
            out.append("")
        else:
            out.append(cur[len(prev):])
            prev = cur
    return out


def pack(key, name, how, tok, gen, ev):
    src = "".join(s for _, s in ev)
    assert len(src) == len(gen), (key, len(src), len(gen))
    n, events = 0, []
    for t, s in ev:
        n += len(s)
        events.append([round(1000 * t, 1), n])
    sec = ev[-1][0]
    return {"key": key, "name": name, "how": how, "tokens": len(gen), "seconds": sec, "tok_s": len(gen) / sec,
            "passes": len(ev), "pieces": pieces(tok, gen), "src": src, "events": events,
            "share": {k: src.count(k) / len(src) for k in "cdf"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default="m7", help="a prompt id from prompts.py")
    ap.add_argument("--prompt", default="", help="or your own prompt text")
    ap.add_argument("--tokens", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copy_m", type=int, default=2)
    ap.add_argument("--cfg", default="2:2:7", help="three-level setting m:passes:maxt")
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--attn", default="auto", choices=["auto", "stock"],
                    help="auto: the tuned attention routing if this chip has a table (out/attn_table_*.json)")
    ap.add_argument("--out", default=os.path.join(HERE, "demo_data.js"))
    a = ap.parse_args()
    mx.set_cache_limit(int(1e9))
    target, tok = C.load_model(C.TARGET)
    drafter, _ = C.load_model(C.STUDENT, 4)
    attn = "stock"
    if a.attn == "auto":
        import attn_routing

        if os.path.exists(attn_routing.table_path()) and attn_routing.install():
            attn = "tuned"
    eos = {int(x) for x in getattr(tok, "eos_token_ids", [tok.eos_token_id])}
    eos.add(tok.convert_tokens_to_ids("<|im_end|>"))
    text = a.prompt
    if not text:
        from prompts import ALL

        text = next(t for _, pid, t in ALL if pid == a.id)
    prompt = C.encode(tok, text)
    m, ps, mt = (int(x) for x in a.cfg.split(":"))
    runs = []

    D.plain(target, prompt, 32, a.seed, eos)  # warm-up
    gen, _, st = D.plain(target, prompt, a.tokens, a.seed, eos)
    ev = events(st)
    runs.append(pack("plain", "Plain decoding", "One token per pass of the full model.", tok, gen, ev))
    print(f"plain: {runs[-1]['tok_s']:.1f} tok/s ({len(gen)} tokens)", flush=True)

    D.copy_full(target, prompt, 32, a.seed, eos, a.copy_m)
    gen, _, st = D.copy_full(target, prompt, a.tokens, a.seed, eos, a.copy_m)
    ev = events(st)
    runs.append(pack("copy", "Copy drafts", f"Copies of earlier text ({a.copy_m} at a time), checked by the full model.", tok, gen, ev))
    print(f"copy drafts: {runs[-1]['tok_s']:.1f} tok/s", flush=True)

    D.three(target, drafter, prompt, 32, a.seed, eos, m, ps, mt, a.window)
    gen, _, st = D.three(target, drafter, prompt, a.tokens, a.seed, eos, m, ps, mt, a.window)
    ev = events(st)
    runs.append(pack("three", "Three levels", "Copies, checked by a small model, then by the full model.", tok, gen, ev))
    print(f"three levels: {runs[-1]['tok_s']:.1f} tok/s", flush=True)

    ev2 = events(D.plain(target, prompt, a.tokens, a.seed, eos)[2])
    repeat = len(ev2) / ev2[-1][0]
    base = 0.5 * (runs[0]["tok_s"] + repeat)
    for r in runs:
        r["speedup"] = r["tok_s"] / base
    drift = repeat / runs[0]["tok_s"]
    print(f"plain again: {repeat:.1f} tok/s (x{drift:.3f} of the first run)"
          + ("" if abs(drift - 1) <= 0.03 else "  <-- more than 3% apart: something else was using the machine, record again"), flush=True)
    print("speedup over plain: " + ", ".join(f"{r['name']} {r['speedup']:.2f}x" for r in runs), flush=True)
    meta = {"chip": mx.device_info().get("architecture", "unknown"), "mlx": mx.__version__, "target": C.TARGET,
            "drafter": C.STUDENT + ", 4-bit", "prompt": text, "prompt_id": "" if a.prompt else a.id, "seed": a.seed,
            "cfg": a.cfg, "copy_m": a.copy_m, "window": a.window, "attn": attn, "plain_drift": drift,
            "plain_repeat_tok_s": repeat, "recorded": time.strftime("%Y-%m-%d %H:%M")}
    with open(a.out, "w") as f:
        f.write("// written by demo/record.py; replayed by demo/race.html\nwindow.DEMO = ")
        json.dump({"meta": meta, "runs": runs}, f)
        f.write(";\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
