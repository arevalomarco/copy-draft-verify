#!/bin/bash
# Job cap: the H100 data for offline replay (docs/FORMATS.md) and the held-out evaluation of the fitted
# policies, on one node. Stages run in this order, each skipped once $RUN_DIR/<stage>.done exists; every
# problem is its own file, so `cluster/ss pull cap` gets partial data and a resubmitted job resumes:
#   reproduce  decoder.py at the settings of the earlier fixed-setting runs (L10, 8:2:15 and copy m=8, AIME 2024
#              I-13 and I-10, cap 16000); reproduce.json compares with h100/out/L10 and flags a three-level/copy
#              ratio off by over 5%
#   cost       cost.py -> cost_h100_<node>.json
#   tuning     capture.py on the tuning problems, cap 32000 -> traces/<id>.npz, .json (with teacher-forced drafters)
#   validate   decoder.py on the 3 math and 3 code tuning problems with the longest traces, cap 16000 -> validate/
#   eval       waits up to 30 minutes for policy/ready (policy_h100*.json, fixed_h100.json copied in by hand),
#              then on the held-out problems (math and code interleaved), cap 32000: plain, copy at the best fixed m,
#              the best fixed three-level setting, every adaptive policy, $HOME/ss/runs/dist/L10lc at the best
#              fixed setting if it exists, plain -> eval/. Without policies it is skipped (eval2_job.sh runs it).
#   heldout    capture.py on the held-out problems, reusing eval's plain runs -> traces/
#   grid       the full measured grid on every tuning problem, cap 32000, until 10 minutes before the limit -> grid/;
#              it yields once $LC_DIR/FINAL exists (written by h100/distill/job.sh once L10lc is complete) to
#   lc         held-out: plain, best fixed with L10 and with L10lc, every policy with its drafter and with L10lc,
#              plain -> lc/; then lc_traces: teacher-forced draft_L10lc_w1024 added to every trace
#   cluster/ss submit cap h100/capture_job.sh 06:00:00
# Env (local smoke test only): SS_ENV (environment script), X (extra arguments to every python call; default
# --engine graph), COST_X (extra cost.py arguments), CAP, CAP_SHORT (reproduce and validate cap), POLICY_WAIT (s), LC_DIR,
# LIMIT_S (the job's time limit in seconds).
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
DEADLINE=$(( $(date +%s) + ${LIMIT_S:-21600} - 600 ))
PROBS=$HERE/data/split_prompts.json
POL=$RUN_DIR/policy
LC_DIR=${LC_DIR:-$HOME/ss/runs/dist/L10lc}
LC_READY=${LC_READY:-$LC_DIR/FINAL}  # written by h100/distill/job.sh once the checkpoint is complete

echo "=== job cap $(date '+%F %T') host $(hostname) job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0} run_dir $RUN_DIR"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>/dev/null || echo "no nvidia-smi"

ids() {  # ids <split> ...: the problems of those splits, math then code
  $PY -c "import json, sys; s = json.load(open(sys.argv[1])); print(','.join(i for k in sys.argv[2:] for i in s[k]['math'] + s[k]['code']))" \
    "$ROOT/shared/split.json" "$@"
}

stage() {  # stage <name> <command> ...: run the command unless the stage is done; a command that sets UNDONE=1 leaves it undone
  if [ -f "$RUN_DIR/$1.done" ]; then echo "=== $1: done before"; return; fi
  echo "=== $1 $(date '+%F %T')"
  UNDONE=0
  "${@:2}"
  if [ "$UNDONE" = 1 ]; then echo "=== $1: not done"; else touch "$RUN_DIR/$1.done"; fi
}

reproduce() {
  # shellcheck disable=SC2086
  $PY "$HERE/decoder.py" --drafter L10 --ids aime-2024-I-13,aime-2024-I-10 --cap "$CAP_SHORT" --copy_m 8 --cfg 8:2:15 \
    --runs $X --out "$RUN_DIR/reproduce"
  $PY "$HERE/summarize.py" "$RUN_DIR/reproduce" > "$RUN_DIR/reproduce/summary.md"
  $PY - "$RUN_DIR/reproduce/three" "$HERE/out/L10/three" "$RUN_DIR/reproduce.json" <<'EOF'
import json, os, sys
new, rec, out = sys.argv[1:]
H_POS = {"copy_m8": 1.725, "three_8:2:15": 1.848, "ratio": 1.071}  # means of an earlier run of these two problems at these settings
per = {}
for f in sorted(x for x in os.listdir(new) if x.endswith(".json")):
    a, b = (json.load(open(os.path.join(d, f)))["runs"] for d in (new, rec))
    per[f[:-8]] = {w: {k: r[k]["speedup"] for k in ("copy_m8", "three_8:2:15")} for w, r in (("new", a), ("recorded", b))}
    for v in per[f[:-8]].values():
        v["ratio"] = v["three_8:2:15"] / v["copy_m8"]
mean = {w: {k: sum(p[w][k] for p in per.values()) / len(per) for k in H_POS} for w in ("new", "recorded")}
off = mean["new"]["ratio"] / mean["recorded"]["ratio"] - 1
res = {"per_problem": per, "mean": dict(mean, H_pos=H_POS), "ratio_off": off, "mismatch": abs(off) > 0.05}
json.dump(res, open(out, "w"), indent=1)
print(f"reproduce: copy {mean['new']['copy_m8']:.3f}x three {mean['new']['three_8:2:15']:.3f}x ratio {mean['new']['ratio']:.3f} "
      f"(recorded {mean['recorded']['ratio']:.3f}, off {100 * off:+.1f}%){' MISMATCH' if res['mismatch'] else ' ok'}")
EOF
}

# shellcheck disable=SC2086
cost() { $PY "$HERE/cost.py" --ids "$(ids tuning)" $X ${COST_X:-} --out "$RUN_DIR"; }
# shellcheck disable=SC2086
tuning() { $PY "$HERE/capture.py" --ids "$(ids tuning)" --cap "$CAP" $X --out "$RUN_DIR/traces"; }

validate() {
  local longest
  longest=$($PY -c "
import json, os, sys
s, d = json.load(open(sys.argv[1]))['tuning'], sys.argv[2]
n = lambda i: json.load(open(os.path.join(d, i + '.json')))['n_tokens']
print(','.join(i for k in ('math', 'code') for i in sorted(s[k], key=n, reverse=True)[:3]))" "$ROOT/shared/split.json" "$RUN_DIR/traces")
  # shellcheck disable=SC2086
  $PY "$HERE/decoder.py" --problems "$PROBS" --ids "$longest" --cap "$CAP_SHORT" --drafter L10,base --copy_m 8,16 \
    --cfg 8:2:15,16:2:23,base:8:2:15 --runs --timers $X --out "$RUN_DIR/validate"
  $PY "$HERE/summarize.py" "$RUN_DIR/validate" > "$RUN_DIR/validate/summary.md"
}

eval_args() {  # eval_args eval|lc: decoder.py arguments from policy/
  local lc=()
  [ -f "$LC_READY" ] && lc=(--lc "$LC_DIR")
  if [ "$1" = lc ]; then lc+=(--lc_policies); else lc+=(--copy); fi
  $PY "$HERE/eval_args.py" "$POL" "$ROOT/shared/split.json" --max_policies 3 "${lc[@]}"
}

evaluate() {
  local t=0 args
  until [ -f "$POL/ready" ]; do
    if [ "$t" -ge "${POLICY_WAIT:-1800}" ]; then echo "eval: no $POL/ready after ${t}s, skipped"; UNDONE=1; return; fi
    sleep 30; t=$((t + 30))
  done
  args=$(eval_args eval)
  echo "eval: $args"
  # shellcheck disable=SC2086
  $PY "$HERE/decoder.py" --problems "$PROBS" $args --cap "$CAP" --runs --timers $X --out "$RUN_DIR/eval"
  $PY "$HERE/summarize.py" "$RUN_DIR/eval" > "$RUN_DIR/eval/summary.md"
}

# shellcheck disable=SC2086
heldout() { $PY "$HERE/capture.py" --ids "$(ids heldout)" --cap "$CAP" --plain_from "$RUN_DIR/eval/runs/plain" $X --out "$RUN_DIR/traces"; }

lc_eval() {  # held-out: plain, best fixed with L10 and L10lc, every policy with its drafter and with L10lc, plain
  local args
  [ -f "$POL/ready" ] || { echo "lc: no policies"; UNDONE=1; return; }
  args=$(eval_args lc)
  echo "lc: $args"
  # shellcheck disable=SC2086
  $PY "$HERE/decoder.py" --problems "$PROBS" $args --cap "$CAP" --runs --timers --deadline "$DEADLINE" $X --out "$RUN_DIR/lc"
  $PY "$HERE/summarize.py" "$RUN_DIR/lc" > "$RUN_DIR/lc/summary.md"
  [ "$(date +%s)" -lt "$DEADLINE" ] || UNDONE=1
}

# shellcheck disable=SC2086
lc_traces() { $PY "$HERE/capture.py" --ids "$(ids tuning heldout)" --cap "$CAP" --drafter "$LC_DIR" --windows 1024 $X --out "$RUN_DIR/traces"; }

grid_run() {  # the full measured grid on every tuning problem, problems not validated first
  local order
  order=$($PY -c "
import os, sys
ids, v = sys.argv[1].split(','), os.listdir(sys.argv[2]) if os.path.isdir(sys.argv[2]) else []
print(','.join(sorted(ids, key=lambda i: any(f.startswith(i + '_') for f in v))))" "$(ids tuning)" "$RUN_DIR/validate/three")
  # shellcheck disable=SC2086
  $PY "$HERE/decoder.py" --problems "$PROBS" --ids "$order" --cap "$CAP" --drafter L10,base --copy_m 2,4,8,16 \
    --cfg 8:1:15,8:2:15,4:2:8,16:2:23,base:8:2:15 --runs --timers --deadline "$DEADLINE" "$@" $X --out "$RUN_DIR/grid"
}

grid() {
  grid_run
  $PY "$HERE/summarize.py" "$RUN_DIR/grid" > "$RUN_DIR/grid/summary.md"
  [ "$(date +%s)" -lt "$DEADLINE" ] || UNDONE=1  # stopped at the deadline
}

stage reproduce reproduce
stage cost cost
stage tuning tuning
stage validate validate
stage eval evaluate
stage heldout heldout
# The grid yields to the L10lc comparison as soon as the distilled drafter is final.
[ -f "$RUN_DIR/grid.done" ] || [ -f "$RUN_DIR/lc_traces.done" ] || [ -f "$LC_READY" ] || grid_run --stop_if "$LC_READY"
if [ -f "$LC_READY" ]; then
  stage lc lc_eval
  stage lc_traces lc_traces
fi
stage grid grid
echo "=== job cap done $(date '+%F %T')"
