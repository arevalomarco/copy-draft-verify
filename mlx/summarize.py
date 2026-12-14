"""Summarise decoder.py runs: python summarize.py out/decoder3_stock"""

import glob
import json
import os
import random
import sys


def boot(xs, n=2000, seed=0):
    r = random.Random(seed)
    ys = sorted(sum(xs[r.randrange(len(xs))] for _ in xs) / len(xs) for _ in range(n))
    return ys[int(0.025 * n)], ys[int(0.975 * n) - 1]


BINS = (0, 4096, 8192, 16384, 32768)  # output positions; marks are every 1024 generated tokens


def by_position(recs, cfgs):
    """Speedup per output-position bin: summed plain time (mean of the two plain runs) over summed drafted
    time, counting only the part of each bin that every run of the prompt reached."""
    recs = [r for r in recs if r.get("plain_marks") and r.get("plain_repeat_marks")]
    if not recs:
        return []

    def t(marks, n):  # seconds to generate the first n tokens (n a multiple of 1024)
        return marks[n // 1024 - 1] if n else 0.0

    out = ["", "Speedup by output position (summed over prompts; prompts that stop early drop out of later bins):", "",
           "| config | " + " | ".join(f"{a // 1024}-{b // 1024}K" for a, b in zip(BINS, BINS[1:])) + " |",
           "|---|" + "---|" * (len(BINS) - 1)]
    for c in cfgs:
        cells = []
        for a, b in zip(BINS, BINS[1:]):
            P = D = 0.0
            n = 0
            for r in recs:
                runs = [r["plain_marks"], r["plain_repeat_marks"], r["runs"][c]["marks"]]
                end = min(b, 1024 * min(len(m) for m in runs))
                if end <= a:
                    continue
                P += 0.5 * sum(t(m, end) - t(m, a) for m in runs[:2])
                D += t(runs[2], end) - t(runs[2], a)
                n += 1
            cells.append(f"{P / D:.2f} ({n})" if D else "-")
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    return out


def main(d):
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*.json")))]
    if not recs:
        print("no runs in", d)
        return
    cfgs = list(recs[0]["runs"])
    r0 = recs[0]
    lines = [f"## {d}: drafter {r0['drafter']}, {r0['bits']}-bit, {r0['layers']} layers, window {r0['window'] or 'full'}; MLX {r0['mlx']}", "",
             "| prompt | tokens | plain tok/s | " + " | ".join(cfgs) + " |", "|---|---|---|" + "---|" * len(cfgs)]
    for r in recs:
        lines.append(f"| {r['id']} | {r['N']} | {r['plain_tok_s']:.1f} | " + " | ".join(f"{r['runs'][c]['speedup']:.3f}" for c in cfgs) + " |")
    lines += ["", "Mean speedup over plain decoding (95% bootstrap interval over prompts):"]
    mean = {}
    for c in cfgs:
        xs = [r["runs"][c]["speedup"] for r in recs]
        mean[c] = sum(xs) / len(xs)
        lo, hi = boot(xs) if len(xs) >= 6 else (float("nan"), float("nan"))
        extra = ""
        if c.startswith("three"):
            extra = (f"; {sum(r['runs'][c]['tokens_per_cycle'] for r in recs) / len(recs):.2f} tokens/cycle, target accepts "
                     f"{sum(r['runs'][c]['accepted_per_tentative'] for r in recs) / len(recs):.3f} of tentative tokens")
        lines.append(f"- {c}: {mean[c]:.3f} [{lo:.3f}, {hi:.3f}]{extra}")
    drift = [(r["id"], r.get("plain_drift")) for r in recs if r.get("plain_drift")]
    if drift:
        bad = [f"{i} (x{d:.3f})" for i, d in drift if abs(d - 1) > 0.03]
        lines += ["", "Plain decoding after the drafted runs over plain decoding before them: " + ", ".join(f"{i} {d:.3f}" for i, d in drift) +
                  ". " + ("Moved by more than 3% (rerun these): " + ", ".join(bad) if bad else "All within 3%.")]
    bc = max((c for c in cfgs if c.startswith("copy")), key=mean.get)
    bt = max((c for c in cfgs if c.startswith("three")), key=mean.get)
    ratio = [r["runs"][bt]["speedup"] / r["runs"][bc]["speedup"] for r in recs]
    lo, hi = boot(ratio) if len(ratio) >= 6 else (float("nan"), float("nan"))
    lines += ["", f"Best fixed copy setting {bc} ({mean[bc]:.3f}x); best fixed three-level setting {bt} ({mean[bt]:.3f}x).",
              f"Three levels over copy drafts, per prompt: mean {sum(ratio) / len(ratio):.3f} [{lo:.3f}, {hi:.3f}], "
              f"ahead on {sum(x > 1 for x in ratio)} of {len(ratio)} prompts (both settings picked on these same prompts).",
              "Output identical to plain decoding for the first (tokens): " +
              ", ".join(f"{r['id']} {r['runs'][bt]['first_diff_vs_plain']}" for r in recs)]
    lines += by_position(recs, cfgs)
    txt = "\n".join(lines)
    print(txt)
    open(d.rstrip("/") + ".md", "w").write(txt + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
