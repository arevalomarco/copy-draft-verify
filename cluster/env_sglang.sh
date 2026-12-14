#!/bin/bash
# SGLang environment for the trace generation of h100/distill: source it (". cluster/env_sglang.sh").
# With SS_BUILD=1 (on a CPU node with network) it builds or resumes everything under $SS_ROOT, under a lock:
#   - conda env (Python 3.12, plus rust/protoc to build the fork's Rust gRPC extension and gcc 13 for the
#     C++20 JIT kernels), the TTS (test-time speculation) fork of SGLang v0.5.12 at a pinned commit, installed
#     editable from prebuilt CUDA 13.0 wheels (torch cu130, sglang-kernel, flashinfer + its AOT jit-cache);
#   - an optional patch ($SS_PATCH) applied to the fork;
#   - the three models of SS_MODELS in HF_HOME.
# Each build step leaves a marker, so a killed build resumes at the step it was in.
# Without SS_BUILD (GPU jobs) it only checks that all of that is in place, and fails at once if not.
# The cuda/13.0 module provides nvcc for SGLang's and FlashInfer's JIT kernels. Its lib dirs are kept off
# LD_LIBRARY_PATH so they cannot shadow the CUDA libraries torch ships with.
# Fork: github.com/avinkumarUT/test-time-speculation (Apache-2.0).
SS_ROOT=${SS_ROOT:-$HOME/orcd/scratch/ss}
SS_ENV=$SS_ROOT/sglang-env
TTS_REPO=https://github.com/avinkumarUT/test-time-speculation.git
TTS_COMMIT=bee77c8b469b75762ee829aa07bb846ec9afc682
SS_PATCH=${SS_PATCH:-}
SS_MODELS="Qwen/Qwen3-4B z-lab/Qwen3-4B-DFlash-b16 Qwen/Qwen3-4B-AWQ"
export SS_ROOT TTS_DIR=$SS_ROOT/tts
export HF_HOME=$SS_ROOT/hf
export PIP_CACHE_DIR=$SS_ROOT/pip-cache CONDA_PKGS_DIRS=$SS_ROOT/conda-pkgs CARGO_HOME=$SS_ROOT/cargo
export XDG_CACHE_HOME=$SS_ROOT/cache TRITON_CACHE_DIR=$SS_ROOT/cache/triton
export FLASHINFER_WORKSPACE_BASE=$SS_ROOT/cache TVM_FFI_CACHE_DIR=$SS_ROOT/cache/tvm-ffi
mkdir -p "$SS_ROOT" "$HF_HOME" "$XDG_CACHE_HOME"

ss_modules() {  # miniforge, and the newest cuda/13.0.x (else newest cuda/13.x) module for nvcc
  if ! command -v module >/dev/null 2>&1; then
    for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
      # shellcheck disable=SC1090
      [ -f "$f" ] && . "$f" && break
    done
  fi
  module load miniforge/24.3.0-0 || return 1
  local avail cuda keep_ld=${LD_LIBRARY_PATH:-}
  avail=$(module -t avail cuda 2>&1 | grep -E '^cuda/13\.' | sort -V)
  cuda=$(echo "$avail" | grep -E '^cuda/13\.0' | tail -1)
  [ -n "$cuda" ] || cuda=$(echo "$avail" | tail -1)
  [ -n "$cuda" ] || { echo "env_sglang: no cuda/13.x module" >&2; return 1; }
  module load "$cuda" || return 1
  export LD_LIBRARY_PATH=$keep_ld
  CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}
  export CUDA_HOME SS_CUDA_MODULE=$cuda
}

ss_model_marker() { echo "$HF_HOME/.ss_model_ok_${1//\//_}"; }

ss_build() {  # every command checked explicitly: set -e does not apply inside a "( ... ) || ..." subshell
  local py=$SS_ENV/bin/python m
  if [ "$(cat "$SS_ENV/.ss_ok" 2>/dev/null)" != "$TTS_COMMIT" ]; then
    if [ "$(cat "$SS_ENV/.ss_commit" 2>/dev/null)" != "$TTS_COMMIT" ]; then
      rm -rf "$SS_ENV" "$TTS_DIR"  # another fork commit, or a conda create that was killed
      conda create -y -q -p "$SS_ENV" -c conda-forge python=3.12 pip rust libprotobuf gcc=13 gxx=13 || return 1
      echo "$TTS_COMMIT" > "$SS_ENV/.ss_commit"
    fi
    if [ "$(git -C "$TTS_DIR" rev-parse HEAD 2>/dev/null)" != "$TTS_COMMIT" ]; then
      rm -rf "$TTS_DIR" "$SS_ENV/.ss_step_pip"  # the editable install builds into the checkout
      git init -q "$TTS_DIR" && git -C "$TTS_DIR" remote add origin "$TTS_REPO" || return 1
      git -C "$TTS_DIR" fetch -q --depth 1 origin "$TTS_COMMIT" && git -C "$TTS_DIR" checkout -q --detach FETCH_HEAD || return 1
    fi
    if [ ! -f "$SS_ENV/.ss_step_pip" ]; then
      # Shallow clone has no tags for setuptools-scm.
      SETUPTOOLS_SCM_PRETEND_VERSION=0.5.12+tts.${TTS_COMMIT:0:7} PROTOC=$SS_ENV/bin/protoc PATH=$SS_ENV/bin:$PATH \
        CC=$SS_ENV/bin/gcc CXX=$SS_ENV/bin/g++ \
        "$py" -m pip install -q -e "$TTS_DIR/python[all]" --extra-index-url https://download.pytorch.org/whl/cu130 || return 1
      touch "$SS_ENV/.ss_step_pip"
    fi
    if [ ! -f "$SS_ENV/.ss_step_jit_cache" ]; then
      "$py" -m pip install -q "flashinfer-jit-cache==$("$py" -c 'from importlib.metadata import version; print(version("flashinfer-python"))')" \
        --index-url https://flashinfer.ai/whl/cu130 || return 1
      touch "$SS_ENV/.ss_step_jit_cache"
    fi
    # No GPU here: sgl_kernel and flashinfer are imported on the GPU node, at the end of this script.
    "$py" -c "import torch; assert torch.version.cuda.startswith('13'), torch.version.cuda; print('env ok', torch.__version__)" || return 1
    echo "$TTS_COMMIT" > "$SS_ENV/.ss_ok"
  fi
  # The fork requires kernels unpinned, and kernels >= 0.13 breaks `import sglang` through transformers 5.6.0
  # (its LayerRepository calls pass no revision). SGLang's fa3 uses sgl-kernel's build by default, not kernels.
  "$py" -m pip install -q "kernels>=0.12,<0.13" || return 1
  if [ -f "$SS_PATCH" ] && ! cmp -s "$SS_PATCH" "$TTS_DIR/.ss_applied.patch"; then
    if [ -f "$TTS_DIR/.ss_applied.patch" ]; then
      git -C "$TTS_DIR" apply -R "$TTS_DIR/.ss_applied.patch" || return 1
      rm -f "$TTS_DIR/.ss_applied.patch"
    fi
    git -C "$TTS_DIR" apply "$SS_PATCH" && cp "$SS_PATCH" "$TTS_DIR/.ss_applied.patch" || return 1
  fi
  for m in $SS_MODELS; do
    [ -f "$(ss_model_marker "$m")" ] && continue
    "$py" -c "from huggingface_hub import snapshot_download as s; print(s('$m', allow_patterns=['*.json', '*.safetensors', '*.txt', '*.py']))" || return 1
    touch "$(ss_model_marker "$m")"
  done
}

ss_check() {  # what a GPU job needs, without building or downloading anything
  local m
  [ "$(cat "$SS_ENV/.ss_ok" 2>/dev/null)" = "$TTS_COMMIT" ] || { echo "env_sglang: env not built for $TTS_COMMIT" >&2; return 1; }
  [ ! -f "$SS_PATCH" ] || cmp -s "$SS_PATCH" "$TTS_DIR/.ss_applied.patch" || { echo "env_sglang: fork has another patch applied" >&2; return 1; }
  for m in $SS_MODELS; do
    [ -f "$(ss_model_marker "$m")" ] || { echo "env_sglang: model $m not downloaded" >&2; return 1; }
  done
}

ss_fail() { echo "env_sglang: $1; build it first on a CPU node with network (SS_BUILD=1 source cluster/env_sglang.sh)" >&2; }

ss_flags=$-
set +u  # Lmod's module function is not nounset-clean
if [ "${SS_BUILD:-0}" = 1 ]; then
  (
    flock 9 || exit 1
    ss_modules && ss_build
  ) 9>"$SS_ROOT/setup.lock" || { echo "env_sglang: build failed" >&2; return 1 2>/dev/null || exit 1; }
else
  ss_check || { ss_fail "not ready"; return 1 2>/dev/null || exit 1; }
fi
ss_modules || { echo "env_sglang: module load failed" >&2; return 1 2>/dev/null || exit 1; }
[[ $ss_flags == *u* ]] && set -u
export PATH=$SS_ENV/bin:$PATH
export CC=$SS_ENV/bin/gcc CXX=$SS_ENV/bin/g++  # the system compiler may predate C++20
export HF_HUB_OFFLINE=1  # everything is cached now; no network calls during timing
export PYTHONUNBUFFERED=1
echo "env_sglang: $(python -c 'import sys, torch; from importlib.metadata import version as v; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, *(f"{p} {v(p)}" for p in ["sglang", "sglang-kernel", "flashinfer-python", "transformers"]))')"
echo "env_sglang: fork $(git -C "$TTS_DIR" rev-parse HEAD), patch $( [ -f "$TTS_DIR/.ss_applied.patch" ] && sha256sum "$TTS_DIR/.ss_applied.patch" | cut -c1-12 || echo none), $SS_CUDA_MODULE nvcc $(nvcc --version | grep -o 'release [0-9.]*')"
if [ "${SS_BUILD:-0}" != 1 ]; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || echo "env_sglang: no nvidia-smi"
  python -c "import torch, sglang, sgl_kernel, flashinfer; assert torch.cuda.is_available(), 'no GPU'" \
    || { ss_fail "import check failed"; return 1 2>/dev/null || exit 1; }
fi
