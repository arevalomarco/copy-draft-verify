#!/bin/zsh
# Record the Gate tab of race.html: plain decoding, fixed three levels (3:2:7, stock drafter) and the confidence
# gate on one held-out problem, with run.sh's decoder invocation, then write gate_data.js next to race.html.
#   zsh mlx/demo/record_gate.sh                          # aime-2024-I-10, cap 2,000 tokens: about 4 minutes
#   ID=lcb-abc387_b TOKENS=1500 zsh mlx/demo/record_gate.sh
# Plug in, turn Low Power Mode off and close other heavy apps: the arms are timed one after another.
set -e
cd "$(dirname "$0")/.."
ID=${ID:-aime-2024-I-10}
TOKENS=${TOKENS:-2000}
RAW=${RAW:-$(mktemp -d)}
HUB=${HF_HOME:-$HOME/.cache/huggingface}/hub
if [ -d "$HUB/models--mlx-community--Qwen3-4B-4bit" ] && [ -d "$HUB/models--Qwen--Qwen3-0.6B" ]; then
  export HF_HUB_OFFLINE=1
fi
if pmset -g batt 2>/dev/null | grep -q "Battery Power"; then
  echo "WARNING: on battery power. The recorded speeds will be lower than the measured results."
fi
PY=(uv run -q --python 3.11 --with mlx==0.32.5 --with mlx-lm --with numpy python)
"${PY[@]}" decoder.py --ids "$ID" --tokens "$TOKENS" --attn auto --drafter= --cfg base@3:2:7 --window 1024 --copy_m= \
  --policy ../model/out/policy/policy_m3pro_mg_gate.json --out "$RAW/summary" --runs "$RAW/runs"
"${PY[@]}" demo/record_gate.py --raw "$RAW" --id "$ID"
echo "Raw runs kept in $RAW. Now open mlx/demo/race.html and pick the Gate tab."
