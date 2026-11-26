#!/usr/bin/env bash
# Model-based inference on DGX Spark. Uses the host CUDA toolkit and an isolated venv.
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
venv_dir="$HOME/.local/share/foundationpose/.venv-spark"

fail() {
  printf 'ERROR: %s\n' "$1" >&2
  exit 1
}

[[ "$(uname -s)" == Linux && "$(uname -m)" == aarch64 ]] || fail 'Run this on the DGX Spark (Linux aarch64).'
command -v python3.12 >/dev/null || fail 'Install the Ubuntu python3.12 and python3.12-venv packages.'
command -v g++ >/dev/null || fail 'Install the Ubuntu build-essential package.'
command -v nvidia-smi >/dev/null || fail 'The NVIDIA driver is unavailable. Check the Spark system setup.'
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

if [[ -z "${CUDA_HOME:-}" ]]; then
  if command -v nvcc >/dev/null; then
    nvcc_path="$(readlink -f "$(command -v nvcc)")"
    CUDA_HOME="$(dirname -- "$(dirname -- "$nvcc_path")")"
  else
    CUDA_HOME=/usr/local/cuda
  fi
fi
[[ -x "$CUDA_HOME/bin/nvcc" ]] || fail "nvcc not found under $CUDA_HOME. Check CUDA_HOME and the Spark CUDA Toolkit."
nvcc_version="$("$CUDA_HOME/bin/nvcc" --version)"
if [[ ! "$nvcc_version" =~ release\ 13\. ]]; then
  fail 'This environment uses CUDA 13. Set CUDA_HOME to the Spark CUDA 13 toolkit directory.'
fi

export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=12.1
export MAX_JOBS="${MAX_JOBS:-2}"
export MPLBACKEND=Agg

if [[ ! -x "$venv_dir/bin/python" ]]; then
  python3.12 -m venv "$venv_dir"
fi
python="$venv_dir/bin/python"

echo 'Installing PyTorch and torchvision for ARM64 and CUDA 13.0...'
"$python" -m pip install --index-url https://download.pytorch.org/whl/cu130 \
  'torch==2.10.0+cu130' 'torchvision==0.25.0+cu130'
"$python" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit('PyTorch cannot initialize CUDA. Check nvidia-smi and the driver.')
capability = torch.cuda.get_device_capability()
if capability != (12, 1):
    raise SystemExit(f'Expected GB10 CUDA capability 12.1, found {capability}.')
result = torch.ones(4, device='cuda').sum().item()
if result != 4:
    raise SystemExit(f'Unexpected CUDA result: {result}')
print(f'PyTorch CUDA OK: {torch.cuda.get_device_name()} ({capability[0]}.{capability[1]})')
PY

echo 'Installing inference dependencies...'
"$python" -m pip install 'setuptools==75.8.0' wheel ninja -r "$project_dir/requirements-spark.txt"

echo 'Building nvdiffrast for GB10. This can take several minutes...'
"$python" -m pip install --no-build-isolation \
  'https://github.com/NVlabs/nvdiffrast/archive/refs/tags/v0.4.0.tar.gz'
"$python" -m pip check
"$python" -u "$project_dir/check_gpu.py" --device cuda --smoke-test

printf '\nActivate this environment with:\n  source "%s/bin/activate"\n' "$venv_dir"
