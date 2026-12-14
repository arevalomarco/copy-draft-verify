#!/bin/zsh
# Record the demo race on this machine, then open demo/race.html and press Start (or the space bar).
#   zsh mlx/demo/record.sh                 # prompt m7, 1,200 tokens: about 2 minutes after the models load
#   TOKENS=2000 ID=m4 zsh mlx/demo/record.sh
# Plug the laptop in, turn Low Power Mode off and close other heavy apps first: the three decoders are timed
# one after another, and the page replays them side by side at the speeds measured here.
set -e
cd "$(dirname "$0")/.."
HUB=${HF_HOME:-$HOME/.cache/huggingface}/hub
if [ -d "$HUB/models--mlx-community--Qwen3-4B-4bit" ] && [ -d "$HUB/models--Qwen--Qwen3-0.6B" ]; then
  export HF_HUB_OFFLINE=1
fi
if pmset -g batt 2>/dev/null | grep -q "Battery Power" || [ "$(pmset -g 2>/dev/null | awk '/powermode|lowpowermode/ {print $2; exit}')" = "1" ]; then
  echo "WARNING: on battery or in Low Power Mode. The recorded speeds will be lower than the measured results."
fi
uv run -q --python 3.11 --with mlx==0.32.5 --with mlx-lm --with numpy python demo/record.py \
  --id "${ID:-m7}" --tokens "${TOKENS:-1200}" "$@"
echo "Now open mlx/demo/race.html in a browser and press Start."
