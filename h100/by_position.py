"""Speedup over plain decoding by output position, pooled over problems: plain time (mean of the two plain runs)
over drafted time, summed over the problems whose runs all reach the end of each bin.
  python by_position.py <run_dir> [bin edges in K tokens, default 0,4,8,12,16]"""
import glob
import json
import os
import sys

MARK = 1024


def at(marks, k):
    return 0.0 if k == 0 else marks[k - 1]


def main():
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(sys.argv[1], "three", "*.json")))]
    edges = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0,4,8,12,16").split(",")]
    keys = sorted({k for r in recs for k in r["runs"]})
    print("| run | " + " | ".join(f"{a}-{b}K" for a, b in zip(edges, edges[1:])) + " |")
    print("|---" * len(edges) + "|")
    for key in keys:
        cells = []
        for a, b in zip(edges, edges[1:]):
            lo, hi = a * 1024 // MARK, b * 1024 // MARK
            num = den = 0.0
            n = 0
            for r in recs:
                runs = [r["plain_marks"], r["plain_repeat_marks"], r["runs"][key]["marks"]]
                if min(len(m) for m in runs[:2] + [v["marks"] for v in r["runs"].values()]) < hi:
                    continue  # a problem counts in a bin only if every run reaches its end, so rows compare
                num += sum(at(m, hi) - at(m, lo) for m in runs[:2]) / 2
                den += at(runs[2], hi) - at(runs[2], lo)
                n += 1
            cells.append(f"{num / den:.3f} ({n})" if n else "–")
        print(f"| {key} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
