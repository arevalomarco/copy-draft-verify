#!/bin/bash
# Fixed-setting runs: the three-level decoder (copy lookup -> small drafter -> full verification) at five fixed
# settings on one H100, against plain decoding and copy drafts in the same process (h100/out/L10 came from this).
# Restartable: one JSON per problem, and a preempted job resumes inside a problem when it restarts on the same node.
#   cluster/ss submit H_L10 h100/job.sh 03:30:00 DRAFTER=L10
# Env: RUN_DIR (required), CODE_DIR (repo snapshot; defaults to this file's repo),
#      DRAFTER (L10 = a folder of drafters/, or a path, or an HF repo; default the stock
#      Qwen/Qwen3-0.6B), SPLIT, IDS (problem ids joined by +, overrides SPLIT), CAP, CFG.
# The stock Qwen3-0.6B must already be in the node's HF cache: env_torch.sh only provides Qwen/Qwen3-4B.
# drafters/*/model.safetensors come through Git LFS: a snapshot without them holds only pointer files.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${CODE_DIR:-$(cd "$HERE/.." && pwd)}
: "${RUN_DIR:?set RUN_DIR}"
mkdir -p "$RUN_DIR"
# shellcheck disable=SC1091
source "$ROOT/cluster/env_torch.sh"
PY=python
export PYTHONUNBUFFERED=1
exec > >(tee -a "$RUN_DIR/job.log") 2>&1

echo "=== job $(date '+%F %T') host $(hostname) job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0} run_dir $RUN_DIR"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>/dev/null || echo "no nvidia-smi"
$PY "$HERE/decoder.py" --drafter "${DRAFTER:-Qwen/Qwen3-0.6B}" --split "${SPLIT:-test}" ${IDS:+--ids "${IDS//+/,}"} --cap "${CAP:-16000}" \
  --copy_m 8 --cfg "${CFG:-8:2:15,8:3:15,8:4:15,2:3:8,0:3:8}" --engine graph --out "$RUN_DIR"
$PY "$HERE/summarize.py" "$RUN_DIR" > "$RUN_DIR/summary.md"
echo "=== job done $(date '+%F %T')"
