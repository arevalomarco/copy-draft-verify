#!/bin/bash
# Job dist: a 10-layer drafter fine-tuned from h100/drafters/L10 on long and code traces, then a held-out decode
# comparison of L10 and L10lc on the same node (README.md).
#   cluster/ss submit dist h100/distill/job.sh 04:00:00
# Stages prep -> gen (SGLang env) -> targets -> train -> eval -> decode (torch env); each leaves
# <run>/.done_<stage> and is skipped once it exists; gen, train and decode resume inside the stage.
# Budgets are set here, not by the submit's VAR=value: generation 60 min; training whatever leaves DECODE_MIN
# (+ eval) of the job's time limit, at most 80 min. The decode stage runs until the limit kills it; it writes one
# JSON per finished problem.
# Env: RUN_DIR (required), CODE_DIR; STAGES (default prep+gen+targets+train+eval+decode), DATA (targets and
#      checkpoints, default a folder on the cluster's scratch storage).
set -euo pipefail
ROOT=${CODE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
D=$ROOT/h100/distill
: "${RUN_DIR:?set RUN_DIR}"
mkdir -p "$RUN_DIR"
DATA=${DATA:-$HOME/orcd/scratch/ss/distill/$(basename "$RUN_DIR")}
mkdir -p "$DATA"
export PYTHONUNBUFFERED=1
exec > >(tee -a "$RUN_DIR/job.log") 2>&1
echo "=== job dist $(date '+%F %T') host $(hostname) job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0} data $DATA"
STAGES=${STAGES:-prep+gen+targets+train+eval+decode}
GEN_MIN=60 TRAIN_MAX_MIN=80 DECODE_MIN=60 EVAL_MIN=10

stage() {  # stage <name> <command...>: run unless done or not selected
  local name=$1; shift
  [[ "+$STAGES+" == *"+$name+"* ]] || return 0
  if [ -f "$RUN_DIR/.done_$name" ]; then echo "--- $name: done before, skipped"; return 0; fi
  echo "--- $name $(date '+%F %T')"
  "$@"
  touch "$RUN_DIR/.done_$name"
  echo "--- $name done $(date '+%F %T')"
}

minutes_left() {  # until this job's time limit (a large number outside Slurm)
  local end
  end=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %e 2>/dev/null || true)
  if [[ $end =~ ^[0-9]{4}- ]]; then echo $(( ($(date -d "$end" +%s) - $(date +%s)) / 60 )); else echo 100000; fi
}

(
  # shellcheck source=cluster/env_sglang.sh
  source "$ROOT/cluster/env_sglang.sh"
  stage prep python "$D/prep.py" problems --out "$RUN_DIR/problems.jsonl"
  stage gen python "$D/gen.py" --run-dir "$RUN_DIR" --minutes "$GEN_MIN"
)
(
  # shellcheck source=cluster/env_torch.sh
  source "$ROOT/cluster/env_torch.sh"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>/dev/null || echo "no nvidia-smi"
  stage targets python "$D/targets.py" --run-dir "$RUN_DIR" --tgt-dir "$DATA/targets"
  left=$(minutes_left)
  train_min=$(( left - DECODE_MIN - EVAL_MIN ))
  if (( train_min > TRAIN_MAX_MIN )); then train_min=$TRAIN_MAX_MIN; fi
  if (( train_min < 20 )); then train_min=20; fi
  echo "--- $left min left in the job; training budget $train_min min"
  stage train python "$D/train.py" train --run-dir "$RUN_DIR" --tgt-dir "$DATA/targets" --ckpt-dir "$DATA/ckpt" \
    --minutes "$train_min"
  stage eval python "$D/train.py" eval --run-dir "$RUN_DIR" --tgt-dir "$DATA/targets" --ckpt-dir "$DATA/ckpt"
  # The cap job (h100/capture_job.sh) waits for this marker before its own full held-out L10 vs L10lc comparison:
  # written last, once the folder (weights, config, acceptance) is complete.
  [ -f "$RUN_DIR/L10lc/model.safetensors" ] && touch "$RUN_DIR/L10lc/FINAL" && echo "--- final drafter: $RUN_DIR/L10lc"
  # Early look at held-out decoding (the first few problems before the time limit; the cap job runs the full
  # table): same node, plain, copy m=8, three-level 8:2:15 with each drafter, plain again; with the policies in
  # the cap job's policy/ folder (if ready) also every adaptive policy with each drafter.
  ids=$(python "$D/prep.py" heldout --out "$RUN_DIR/heldout.json")
  adaptive=()
  if [ -f "$HOME/ss/runs/cap/policy/ready" ] && compgen -G "$HOME/ss/runs/cap/policy/policy_h100*.json" >/dev/null \
    && python "$ROOT/h100/decoder.py" --help | grep -- --policy >/dev/null; then
    mkdir -p "$RUN_DIR/policy"
    cp "$HOME"/ss/runs/cap/policy/*.json "$RUN_DIR/policy/"
    adaptive=(--policy "$(for f in "$RUN_DIR"/policy/policy_h100*.json; do echo "$f,$f@L10lc"; done | paste -sd, -)")
  fi
  echo "--- decode arms: ${adaptive[*]:-no adaptive policies}"
  stage decode python "$ROOT/h100/decoder.py" --drafter "L10,$RUN_DIR/L10lc" --problems "$RUN_DIR/heldout.json" \
    --ids "$ids" --cap 32000 --copy_m 8 --cfg "L10:8:2:15,L10lc:8:2:15" "${adaptive[@]}" --engine graph \
    --runs --out "$RUN_DIR/decode"
)
echo "=== job dist done $(date '+%F %T')"
