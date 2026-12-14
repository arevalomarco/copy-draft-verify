#!/bin/bash
# Job rtx: the drafters' teacher-forced samples and margins on the texts of measured runs (capture.py --runs_from),
# for the same-text comparison of an adaptive arm against the fixed three-level arm (model/heldout.py --drafts).
# For each runs folder that exists (cap/eval, eval2/heldout and eval3/heldout_s1 under $RUNS), every arm but plain_after,
# per problem: draft_<name>_w<W> and dmargin_<name>_w<W> for L10 and, if $LC_DIR/FINAL exists, L10lc, at W 1024
# and 4096 -> $RUN_DIR/<job>_<stage>/<arm>/<id>.npz (all of L10 first). Runs with identical tokens share one computation; finished
# files are skipped, so a resubmitted job resumes.
#   cluster/ss submit rtx h100/rtx_job.sh 01:00:00
# Env (local smoke test only): SS_ENV, X (default --engine graph), LC_DIR, RUNS (default ~/ss/runs), SOURCES
# (<job>/<stage> folders under RUNS, joined by +).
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
LC_DIR=${LC_DIR:-$HOME/ss/runs/dist/L10lc}
RUNS=${RUNS:-$HOME/ss/runs}
SOURCES=${SOURCES:-cap/eval+eval2/heldout+eval3/heldout_s1}
DRAFTERS=L10
[ -f "$LC_DIR/FINAL" ] && DRAFTERS="L10 $LC_DIR"

echo "=== job rtx $(date '+%F %T') host $(hostname) job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0} run_dir $RUN_DIR drafters $DRAFTERS"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>/dev/null || echo "no nvidia-smi"
for d in $DRAFTERS; do  # L10 on every source first, so a job cut short loses only L10lc arrays
  for src in ${SOURCES//+/ }; do
    runs=$RUNS/$src/runs
    if [ ! -d "$runs" ]; then echo "=== $src: no $runs, skipped"; continue; fi
    echo "=== $src $(basename "$d") $(date '+%F %T')"
    # shellcheck disable=SC2086
    $PY "$HERE/capture.py" $X --runs_from "$runs" --drafter "$d" --windows 1024,4096 --out "$RUN_DIR/${src//\//_}"
  done
done
echo "=== job rtx finished $(date '+%F %T')"
