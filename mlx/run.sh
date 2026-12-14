#!/bin/zsh
# The earlier fixed-setting laptop runs: three-level decoding in MLX (copy drafts -> 4-bit Qwen3-0.6B with a
# sliding-window cache -> 4-bit Qwen3-4B verifies), timed against plain decoding and copy drafts, with stock and
# tuned attention routing, then the laptop cost grid.
#
#   zsh mlx/run.sh            about 100 minutes; close other GPU-heavy apps (video calls, other models)
#
# Needs uv, and Qwen/Qwen3-0.6B and mlx-community/Qwen3-4B-4bit already in the Hugging Face cache (it runs with
# HF_HUB_OFFLINE=1). Everything is written to mlx/out/.
set -e
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
mkdir -p out
# timings depend on the power state: on battery (especially in Low Power Mode) the GPU runs much slower
if pmset -g batt 2>/dev/null | grep -q "Battery Power"; then
  echo "WARNING: running on battery. Plug in and turn Low Power Mode off, then rerun, or the timings are not comparable." | tee out/POWER_WARNING.txt 2>/dev/null || true
fi
pmset -g 2>/dev/null | grep -i "powermode" | tee out/power_state.txt 2>/dev/null || true
PY=(uv run -q --python 3.11 --with mlx==0.32.5 --with mlx-lm --with numpy python)
T=${TOKENS:-2500}
IDS=${IDS:-m1,m2,m4,m5,m7,c1,c3,c5}
# 1. tune the attention routing for this chip (about 5 minutes): writes out/attn_table_<arch>.json
"${PY[@]}" attn_routing.py tune | tee out/attn_tune.log
# 2. the decoders, with stock routing and with the tuned one (about 35 minutes each). Each prompt runs plain
#    decoding before and after its drafted runs; the summary flags prompts where the machine's speed moved.
for A in stock auto; do
  "${PY[@]}" decoder.py --ids $IDS --tokens $T --copy_m 1,2,4 --cfg 2:2:7,1:2:5,4:2:7,0:2:3 --attn $A \
    --out out/decoder3_$A | tee out/decoder3_$A.log
  "${PY[@]}" summarize.py out/decoder3_$A
done
[ -n "$QUICK" ] && exit 0
# 3. whole-pass row costs with stock and tuned routing, and how closely the two agree (about 10 minutes)
"${PY[@]}" diag/routing_check.py | tee out/kwhole.log
# 4. pass costs of the 4B and the drafters, and per-cycle overheads (about 30 minutes), for the cost model
"${PY[@]}" cost.py --out out/superrun/cost_m3pro.json | tee out/superrun/cost.log
echo "done: results are in mlx/out/"
