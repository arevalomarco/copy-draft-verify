#!/bin/bash
# Every test in the repo.
#   tests/run.sh          fast tests, no models (about a minute)
#   tests/run.sh gpu      also checks the MLX decoders against plain decoding with the real models (Apple silicon)
set -euo pipefail
cd "$(dirname "$0")/.."
UV=(uv run -q --python 3.11 --with pytest --with numpy --with matplotlib)
[ "$(uname -sm)" = "Darwin arm64" ] && UV+=(--with mlx==0.32.5 --with mlx-lm)
P=(-q -p no:cacheprovider)
if [ "${1:-}" = gpu ]; then
  "${UV[@]}" pytest "${P[@]}" tests -m gpu
  exit
fi
"${UV[@]}" pytest "${P[@]}" tests
"${UV[@]}" --with torch==2.14.1 --with transformers==5.24.1 pytest "${P[@]}" h100/test_replay.py
