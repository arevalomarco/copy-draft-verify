#!/bin/bash
# Reruns the laptop headline experiment: per held-out problem, in one process, plain decoding, the best fixed
# three-level setting (stock Qwen3-0.6B drafter, 3:2:7), the confidence gate, then plain again; prints tokens/s,
# speedups and gate over fixed next to the recorded run (mlx/out/superrun/heldout/).
#
#   ./run.sh          2 held-out problems (1 math, 1 code), cap 2,000 tokens: about 6 minutes
#   ./run.sh --full   the 18 held-out problems of the report, cap 8,000 tokens: about 4 hours; resumes if stopped
#   ./run.sh --check  the fast tests only (tests/run.sh, no models)
#
# Needs Apple silicon, uv, and about 10 GB of free memory. The models (mlx-community/Qwen3-4B-4bit and
# Qwen/Qwen3-0.6B, quantized to 4 bits on load) are downloaded on first use, about 3.5 GB. Output goes to
# mlx/out/run_sh/<mode>/. Close other GPU-heavy apps and plug in: the timings depend on the power state.
set -euo pipefail
cd "$(dirname "$0")"

MODE=quick
case "${1:-}" in
  "") ;;
  --full) MODE=full ;;
  --check) exec tests/run.sh ;;
  -h | --help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "run.sh: unknown option '$1' (use --full, --check or --help)" >&2; exit 2 ;;
esac

if [ "$(uname -sm)" != "Darwin arm64" ]; then
  echo "run.sh: needs a Mac with Apple silicon (MLX); this is $(uname -sm). For the H100 runs see README.md." >&2
  exit 1
fi
if ! command -v uv >/dev/null; then
  echo "run.sh: needs uv (https://docs.astral.sh/uv/): curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi
if pmset -g batt 2>/dev/null | grep -q "Battery Power"; then
  echo "WARNING: on battery power; plug in and turn Low Power Mode off, or the timings are not comparable." >&2
fi

# held-out problems in the order the recorded run used; arm order is reversed on every second one, as there
if [ $MODE = full ]; then
  IDS=(aime-2024-I-10 lcb-abc387_b aime-2024-I-13 lcb-abc387_f aime-2024-I-1 lcb-abc388_b aime-2024-I-4
       lcb-abc388_d aime-2024-I-7 lcb-abc388_f aime-2024-II-10 lcb-abc389_d aime-2024-II-13 lcb_hard-0001
       aime-2024-II-1 lcb_hard-0003 aime-2024-II-4 lcb_hard-0005)
  TOKENS=8000
else
  IDS=(aime-2024-I-10 lcb-abc387_b)
  TOKENS=2000
fi
OUT=mlx/out/run_sh/$MODE
[ $MODE = quick ] && rm -rf "$OUT"
mkdir -p "$OUT"

HUB=${HF_HOME:-$HOME/.cache/huggingface}/hub
if [ -d "$HUB/models--mlx-community--Qwen3-4B-4bit" ] && [ -d "$HUB/models--Qwen--Qwen3-0.6B" ]; then
  export HF_HUB_OFFLINE=1
fi

PY=(uv run -q --python 3.11 --with mlx==0.32.5 --with mlx-lm --with numpy python)
cd mlx
if ! "${PY[@]}" -c "import attn_routing, os, sys; sys.exit(not os.path.exists(attn_routing.table_path()))"; then
  echo "No attention routing table for this chip; tuning it first (about 5 minutes)."
  "${PY[@]}" attn_routing.py tune | tee "../$OUT/attn_tune.log"
fi
P=../model/out/policy
i=0
for id in "${IDS[@]}"; do
  rev=""
  (( i % 2 )) && rev=--reverse
  i=$((i + 1))
  if compgen -G "../$OUT/summary/${id}_s0_*.json" >/dev/null; then
    echo "$id: already done in $OUT/summary, skipping"
    continue
  fi
  echo "== $id ($i of ${#IDS[@]}, cap $TOKENS tokens) $(date +%H:%M)"
  "${PY[@]}" decoder.py --ids "$id" --tokens $TOKENS --attn auto --drafter= --cfg base@3:2:7 --window 1024 --copy_m= \
    --policy $P/policy_m3pro_mg_gate.json $rev --out "../$OUT/summary" --runs "../$OUT/runs" 2>&1 | tee -a "../$OUT/decoder.log"
done
cd ..

uv run -q --python 3.11 --with numpy python - "$OUT/summary" $TOKENS "${IDS[@]}" <<'EOF'
import glob, json, sys
import numpy as np

new_dir, cap, ids = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
FIX, GATE = "three_base_3:2:7", "adaptive_mg_gate_m3pro"
rec_ratios = json.load(open("mlx/out/superrun/heldout/summary_ratios.json"))["per_problem"]
final = json.load(open("model/out/prelim/final_tables.json"))["laptop"]["rows"]
headline = next(r for r in final if r["adaptive"] == "adaptive:mg_gate_m3pro")["splits"]["all"]["measured seed 0"]


def load(d, pid):
    f = glob.glob(f"{d}/{pid}_s0_*.json")
    return json.load(open(f[0])) if f else None


def gm(x):
    return float(np.exp(np.mean(np.log(x))))


def ci(x):
    lx = np.log(x)
    rng = np.random.default_rng(0)
    bs = [np.mean(lx[rng.integers(0, len(lx), len(lx))]) for _ in range(2000)]
    return float(np.exp(np.percentile(bs, 2.5))), float(np.exp(np.percentile(bs, 97.5)))


rows, new_r, rec_r = [], [], []
for pid in ids:
    s = load(new_dir, pid)
    if s is None:
        print(f"{pid}: no result in {new_dir}")
        continue
    plain = 0.5 * (s["plain_tok_s"] + s["plain_repeat_tok_s"])
    fx, gt = s["runs"][FIX], s["runs"][GATE]
    r = rec_ratios[pid]
    rec_gate = r["fixed_x_plain"] * r[f"{GATE}/fixed"]
    rows.append((pid, s["kind"], s["N"], plain, fx["tok_s"], gt["tok_s"], fx["speedup"], gt["speedup"], gt["speedup"] / fx["speedup"],
                 r["fixed_x_plain"], rec_gate, r[f"{GATE}/fixed"]))
    new_r.append(gt["speedup"] / fx["speedup"])
    rec_r.append(r[f"{GATE}/fixed"])

print()
print(f"Laptop held-out problems: this run (cap {cap:,} tokens) next to the recorded run (cap 8,000)")
print("fixed = three levels 3:2:7, stock drafter; gate = confidence gate; speedups over the mean of the two plain runs")
print()
h = ("problem", "kind", "tokens", "plain t/s", "fixed t/s", "gate t/s", "fixed x", "gate x", "gate/fixed", "rec fixed x", "rec gate x", "rec gate/fixed")
print("| " + " | ".join(h) + " |")
print("|" + "---|" * len(h))
for p in rows:
    print(f"| {p[0]} | {p[1]} | {p[2]} | {p[3]:.1f} | {p[4]:.1f} | {p[5]:.1f} | {p[6]:.3f} | {p[7]:.3f} | {p[8]:.3f} | {p[9]:.3f} | {p[10]:.3f} | {p[11]:.3f} |")
if rows:
    gfix, ggate = gm([p[6] for p in rows]), gm([p[7] for p in rows])
    line = f"| geometric mean ({len(rows)}) | | | | | | {gfix:.3f} | {ggate:.3f} | {gm(new_r):.3f} | {gm([p[9] for p in rows]):.3f} | {gm([p[10] for p in rows]):.3f} | {gm(rec_r):.3f} |"
    print(line)
    print()
    ahead = sum(x > 1 for x in new_r)
    msg = f"This run: gate over fixed {gm(new_r):.3f}, ahead on {ahead} of {len(new_r)}"
    if len(new_r) >= 5:
        lo, hi = ci(np.array(new_r))
        msg += f", 95% bootstrap [{lo:.3f}, {hi:.3f}]"
    print(msg)
print(f"Recorded (report): gate over fixed {headline['geomean']:.3f} [{headline['lo']:.3f}, {headline['hi']:.3f}], "
      f"ahead on {headline['ahead']} of {headline['n']} held-out problems")
EOF
