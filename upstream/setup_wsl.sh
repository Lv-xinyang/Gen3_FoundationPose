#!/usr/bin/env bash
# Isolated model-based CUDA environment. Does not install or replace GPU drivers.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
venv_dir="${FOUNDATIONPOSE_VENV:-$HOME/.local/share/foundationpose/.venv-wsl}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export MAX_JOBS="${MAX_JOBS:-2}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-12}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX="$venv_dir/../no-bytecode-v2"
export NUMBA_CACHE_DIR="$venv_dir/../numba-cache"
if command -v ld.gold >/dev/null; then
  export LDFLAGS="${LDFLAGS:-} -fuse-ld=gold"
fi
command -v uv >/dev/null || { echo 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/'; exit 1; }
test -x "$CUDA_HOME/bin/nvcc" || { echo "CUDA Toolkit not found: $CUDA_HOME"; exit 1; }
command -v g++ >/dev/null || { echo 'Install the Ubuntu build-essential package first.'; exit 1; }
if [[ ! -x "$venv_dir/bin/python" ]]; then
  if [[ -n "${FOUNDATIONPOSE_PYTHON:-}" ]]; then
    uv venv --python "$FOUNDATIONPOSE_PYTHON" "$venv_dir"
  else
    uv venv --managed-python --python 3.11 "$venv_dir"
  fi
fi
uv pip install --python "$venv_dir/bin/python" torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python "$venv_dir/bin/python" setuptools==75.8.0 wheel
mkdir -p "$venv_dir/../wheels"
uv pip install --python "$venv_dir/bin/python" --no-build-isolation --find-links "$venv_dir/../wheels" -r "$project_dir/requirements-wsl.txt"
uv pip install --python "$venv_dir/bin/python" --no-build-isolation \
  'https://github.com/NVlabs/nvdiffrast/archive/729261dc64c4241ea36efda84fbf532cc8b425b8.tar.gz' \
  'https://github.com/facebookresearch/pytorch3d/archive/75ebeeaea0908c5527e7b1e305fbc7681382db47.tar.gz'
FOUNDATIONPOSE_DEVICE=cuda "$venv_dir/bin/python" -u "$project_dir/check_gpu.py" --device cuda --smoke-test
