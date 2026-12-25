#!/usr/bin/env bash
# Select the project-local Python and CUDA stack for this process only.
set -euo pipefail

boxuav_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
boxuav_cuda="$boxuav_root/.runtime/cuda122/usr/local/cuda-12.2"

export PATH="$boxuav_cuda/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$boxuav_root/.runtime/cudnn-jetson/lib:$boxuav_cuda/compat:$boxuav_cuda/targets/aarch64-linux/lib"
export PYTHONPATH="$boxuav_root/src:$boxuav_root/packages/openpi-client/src"
export PYTHONNOUSERSITE=1
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# Match the Jetson residency test while allowing an explicit allocator override.
export XLA_PYTHON_CLIENT_ALLOCATOR="${XLA_PYTHON_CLIENT_ALLOCATOR:-platform}"
# The prebuilt plugin's autotuning helper fails on this Orin/L4T combination.
# Use the default algorithms; retain CUDA checks and actual GPU execution.
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$boxuav_cuda --xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0"
export JAX_COMPILATION_CACHE_DIR="$boxuav_root/.runtime/jax-cache"

exec "$boxuav_root/.venv-infer/bin/python" "$@"
