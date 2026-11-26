#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
venv_dir="${FOUNDATIONPOSE_VENV:-$HOME/.local/share/foundationpose/.venv-wsl}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
export PATH="$CUDA_HOME/bin:$venv_dir/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export MAX_JOBS="${MAX_JOBS:-2}"
export FOUNDATIONPOSE_DEVICE=cuda
export FOUNDATIONPOSE_BATCH_SIZE=8
export FOUNDATIONPOSE_RENDER_BATCH_SIZE=32
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export PYTHONPYCACHEPREFIX="$venv_dir/../no-bytecode-v2"
export NUMBA_CACHE_DIR="$venv_dir/../numba-cache"
test -x "$venv_dir/bin/python" || { echo 'Environment missing. Run bash setup_wsl.sh first.'; exit 1; }
cd "$project_dir"
mode="${1:-check}"
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
  check) exec "$venv_dir/bin/python" check_gpu.py --device cuda --smoke-test "$@" ;;
  demo) exec "$venv_dir/bin/python" run_portable.py --device cuda --batch-size 8 --render-batch-size 32 "$@" ;;
  camera) exec "$venv_dir/bin/python" run_portable.py --device cuda --batch-size 8 --render-batch-size 32 \
    --source realsense --mesh "$project_dir/../SR300_step_target_M4.stl" \
    --mesh-scale 0.001 --mesh-color 255 255 255 --max-frames 0 --display "$@" ;;
  camera-check) exec "$venv_dir/bin/python" check_realsense.py "$@" ;;
  test) exec "$venv_dir/bin/python" -m unittest discover -s tests -v "$@" ;;
  *) echo 'Usage: bash run_wsl.sh {check|demo|camera|camera-check|test} [arguments]'; exit 2 ;;
esac
