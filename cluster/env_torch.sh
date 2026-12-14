#!/bin/bash
# PyTorch environment for the H100 jobs (h100/*_job.sh, h100/job.sh, h100/distill): source it
# (". cluster/env_torch.sh"). Python 3.11 env under $SS_ROOT on scratch storage, pinned packages, Qwen/Qwen3-4B
# cached under the shared HF_HOME.
# With SS_BUILD=1 (on a CPU node with network) it builds or resumes the env and downloads the model, under a
# lock; each step leaves a marker, so a killed build resumes at the step it was in. Without SS_BUILD (GPU jobs)
# it only checks that both are in place, and fails at once if not.
# torch comes from the cu126 index: it runs on any driver >= 560 (>= 525 with CUDA minor-version
# compatibility), so it does not depend on the cuda/12.9.1 module, which is deliberately not loaded
# (its libraries on LD_LIBRARY_PATH would shadow the ones torch was built with).
SS_ROOT=${SS_ROOT:-$HOME/orcd/scratch/ss}
SS_TORCH_VENV=$SS_ROOT/venv-torch
SS_TORCH_MODEL=${SS_TORCH_MODEL:-Qwen/Qwen3-4B}
SS_TORCH_MODEL_OK=$SS_ROOT/hf/.ss_torch_model_ok_${SS_TORCH_MODEL//\//_}
export HF_HOME=$SS_ROOT/hf
export PIP_CACHE_DIR=$SS_ROOT/pip-cache
export CONDA_PKGS_DIRS=$SS_ROOT/conda-pkgs
mkdir -p "$SS_ROOT" "$HF_HOME"

ss_torch_build() {  # every command checked explicitly: set -e does not apply inside a "( ... ) || ..." subshell
  local py=$SS_TORCH_VENV/bin/python
  if [ ! -f "$SS_TORCH_VENV/.ss_ok" ]; then
    if ! command -v module >/dev/null 2>&1; then
      for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
        # shellcheck disable=SC1090
        [ -f "$f" ] && . "$f" && break
      done
    fi
    module load miniforge/24.3.0-0 || return 1
    if [ ! -f "$SS_TORCH_VENV/.ss_step_conda" ]; then
      rm -rf "$SS_TORCH_VENV"  # a conda create that was killed
      conda create -y -q -p "$SS_TORCH_VENV" python=3.11 pip && touch "$SS_TORCH_VENV/.ss_step_conda" || return 1
    fi
    "$py" -m pip install -q "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126 || return 1
    "$py" -m pip install -q transformers==5.24.1 accelerate==1.16.0 numpy==2.4.6 || return 1
    "$py" -c "import torch, transformers, accelerate, numpy; print('env ok', torch.__version__, torch.version.cuda, transformers.__version__)" || return 1
    touch "$SS_TORCH_VENV/.ss_ok"
  fi
  if [ ! -f "$SS_TORCH_MODEL_OK" ]; then
    "$py" -c "from huggingface_hub import snapshot_download as s; print(s('$SS_TORCH_MODEL', allow_patterns=['*.json', '*.safetensors', '*.txt']))" || return 1
    touch "$SS_TORCH_MODEL_OK"
  fi
}

if [ "${SS_BUILD:-0}" = 1 ]; then
  (
    flock 9 || exit 1
    set +u  # Lmod's module function is not nounset-clean
    ss_torch_build
  ) 9>"$SS_ROOT/env_torch.lock" || { echo "env_torch: build failed" >&2; return 1 2>/dev/null || exit 1; }
elif [ ! -f "$SS_TORCH_VENV/.ss_ok" ] || [ ! -f "$SS_TORCH_MODEL_OK" ]; then
  echo "env_torch: env or model not ready; build it first on a CPU node with network (SS_BUILD=1 source cluster/env_torch.sh)" >&2
  return 1 2>/dev/null || exit 1
fi
export PATH=$SS_TORCH_VENV/bin:$PATH
export HF_HUB_OFFLINE=1  # everything is cached now; no network calls during timing
