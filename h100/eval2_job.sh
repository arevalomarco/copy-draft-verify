#!/bin/bash
# Job eval2: held-out evaluation of the fitted policies on one H100, then the on-device record of the drafters'
# margins. Policies come with the snapshot (model/out/policy/: policy_h100*.json, fixed_h100.json). Stages run
# in order, each skipped once $RUN_DIR/<stage>.done exists; one JSON per problem and arm, so a pull mid-run gets
# partial data and a resubmitted job resumes:
#   cost      a short cost grid on this node (cost.py -> cost_h100_<node>.json), rerun on every node that has none
#   heldout   every held-out problem (math and code interleaved), cap 32000, back to back in one process: plain,
#             copy at the best fixed m, the best fixed three-level setting, every policy, the same two with
#             $LC_DIR if $LC_DIR/FINAL exists, plain -> heldout/ (decoder.py --runs --timers)
#   validate  the same arms on the 6 validation problems of capture_job.sh (the 3 math and 3 code tuning problems
#             with the longest traces), cap 16000 -> validate/
#   dmargin   dmargin_<L10|base>_w<1024|4096> on copies of the traces capture_job.sh wrote ($CAP_RUN/traces) -> traces/
# The first two stop starting runs STOP_S (default 1200) seconds before the limit, so the dmargin stage (about
# 8 minutes) still runs.
#   cluster/ss submit eval2 h100/eval2_job.sh 03:00:00
# Env: SEED (sampling seed, default 0; outputs of another seed go to <stage>_s<seed>/), STAGES (stages to run,
# joined by +; default heldout+validate+dmargin), POLICIES (policy files in the folder; default policy_h100*.json),
# STOP_S, LIMIT_S (the job's limit in seconds, default 10800). A second seed of the held-out stage only (job eval3):
#   cluster/ss submit eval3 h100/eval2_job.sh 04:00:00 SEED=1 STAGES=heldout POLICIES=policy_h100_mg_gate.json STOP_S=600 LIMIT_S=14400
# Env (local smoke test only): SS_ENV, X (default --engine graph), COST_X, CAP, CAP_SHORT, POL, CAP_RUN, LC_DIR.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${CODE_DIR:-$(cd "$HERE/.." && pwd)}
: "${RUN_DIR:?set RUN_DIR}"
mkdir -p "$RUN_DIR"
# shellcheck disable=SC1090
source "${SS_ENV:-$ROOT/cluster/env_torch.sh}"
PY=${PY:-python}
export PYTHONUNBUFFERED=1
exec > >(tee -a "$RUN_DIR/job.log") 2>&1
X=${X:---engine graph}
CAP=${CAP:-32000}
CAP_SHORT=${CAP_SHORT:-16000}
DEADLINE=$(( $(date +%s) + ${LIMIT_S:-10800} - ${STOP_S:-1200} ))
SEED=${SEED:-0}
SFX=
[ "$SEED" = 0 ] || SFX=_s$SEED
PROBS=$HERE/data/split_prompts.json
POL=${POL:-$ROOT/model/out/policy}
CAP_RUN=${CAP_RUN:-$HOME/ss/runs/cap}
STAGES=${STAGES:-heldout+validate+dmargin}
LC_DIR=${LC_DIR:-$HOME/ss/runs/dist/L10lc}

echo "=== job eval2 $(date '+%F %T') host $(hostname) job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0} run_dir $RUN_DIR"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>/dev/null || echo "no nvidia-smi"
ls -l "$POL" || true
if [ ! -f "$POL/fixed_h100.json" ] || ! compgen -G "$POL/${POLICIES:-policy_h100*.json}" >/dev/null; then
  echo "eval2: $POL needs fixed_h100.json and ${POLICIES:-policy_h100*.json} (model/compile.py writes them); stopping" >&2
  exit 1
fi

stage() {  # stage <name> <command> ...: run the command unless the stage is done; a command that sets UNDONE=1 leaves it undone
  if [ -f "$RUN_DIR/$1.done" ]; then echo "=== $1: done before"; return; fi
  echo "=== $1 $(date '+%F %T')"
  UNDONE=0
  "${@:2}"
  if [ "$UNDONE" = 1 ]; then echo "=== $1: not done"; else touch "$RUN_DIR/$1.done"; fi
}

run_arms() {  # run_arms <out> <cap> [eval_args.py options]: every arm, back to back per problem
  local out=$1 cap=$2 args lc=()
  shift 2
  [ -f "$LC_DIR/FINAL" ] && lc=(--lc "$LC_DIR" --lc_policies)
  args=$($PY "$HERE/eval_args.py" "$POL" "$ROOT/shared/split.json" --copy --pattern "${POLICIES:-policy_h100*.json}" \
    ${lc[@]+"${lc[@]}"} "$@")
  echo "$out: $args"
  # shellcheck disable=SC2086
  $PY "$HERE/decoder.py" --problems "$PROBS" $args --cap "$cap" --seed "$SEED" --runs --timers --deadline "$DEADLINE" $X \
    --out "$RUN_DIR/$out"
  $PY "$HERE/summarize.py" "$RUN_DIR/$out" > "$RUN_DIR/$out/summary.md"
  [ "$(date +%s)" -lt "$DEADLINE" ] || UNDONE=1  # stopped at the deadline
}

validate() {  # capture_job.sh's validation problems: the 3 math and 3 code tuning problems with the longest traces
  local ids
  ids=$($PY -c "
import json, os, sys
s, d = json.load(open(sys.argv[1]))['tuning'], sys.argv[2]
n = lambda i: json.load(open(os.path.join(d, i + '.json')))['n_tokens'] if os.path.exists(os.path.join(d, i + '.json')) else 0
print(','.join(i for k in ('math', 'code') for i in sorted(s[k], key=n, reverse=True)[:3]))" "$ROOT/shared/split.json" "$CAP_RUN/traces")
  run_arms "validate$SFX" "$CAP_SHORT" --ids "$ids"
}

dmargin() {
  local ids
  mkdir -p "$RUN_DIR/traces"
  for f in "$CAP_RUN"/traces/*.json; do
    b=$(basename "$f" .json)
    [ -f "$RUN_DIR/traces/$b.json" ] || cp "$CAP_RUN/traces/$b.npz" "$f" "$RUN_DIR/traces/"
  done
  ids=$(cd "$RUN_DIR/traces" && ls -- *.json | sed 's/\.json$//' | paste -sd, -)
  # shellcheck disable=SC2086
  $PY "$HERE/capture.py" --ids "$ids" --drafter L10,base --windows 1024,4096 --dmargin --cap "$CAP" $X --out "$RUN_DIR/traces"
}

if [ -f "$RUN_DIR/cost_h100_$(uname -n).json" ]; then echo "=== cost: done on $(uname -n) before"; else
  echo "=== cost $(date '+%F %T')"
  lc=L10,base
  [ -f "$LC_DIR/FINAL" ] && lc+=,$LC_DIR
  # shellcheck disable=SC2086
  $PY "$HERE/cost.py" --ids "$($PY -c "import json, sys; s = json.load(open(sys.argv[1]))['tuning']; print(','.join(s['math'] + s['code']))" "$ROOT/shared/split.json")" \
    --drafter "$lc" --windows 1024,4096 --R 1,2,4,8,12,16,24,32 --L 512,2048,8192,16384,32768 --DR 1,4,8,16 --reps 30 \
    $X ${COST_X:-} --out "$RUN_DIR"
fi
for s in ${STAGES//+/ }; do
  case $s in
    heldout) stage "heldout$SFX" run_arms "heldout$SFX" "$CAP" ;;
    validate) stage "validate$SFX" validate ;;
    dmargin) stage dmargin dmargin ;;
    *) echo "eval2: unknown stage $s" >&2; exit 1 ;;
  esac
done
echo "=== job eval2 done $(date '+%F %T')"
