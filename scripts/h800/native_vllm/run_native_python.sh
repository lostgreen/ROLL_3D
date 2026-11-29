#!/bin/sh
set -eu
# Conda's ICU needs a newer C++ ABI than Ubuntu20.04's system libstdc++.
# Preload only the matching C++ runtime; do not change CUDA library discovery.
export LD_PRELOAD="/home/xuboshen/Anaconda/envs/visual-agent-harness/lib/libstdc++.so.6"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
unset PYTHONPATH
export VLLM_CACHE_ROOT=/tmp/agentic3d_vllm_gate_20261123/native_cache/vllm
export FLASHINFER_WORKSPACE_BASE=/tmp/agentic3d_vllm_gate_20261123/native_cache_cuda129/flashinfer
export TRITON_CACHE_DIR=/tmp/agentic3d_vllm_gate_20261123/native_cache/triton
export TORCH_EXTENSIONS_DIR=/tmp/agentic3d_vllm_gate_20261123/native_cache/torch_extensions
export CUDA_CACHE_PATH=/tmp/agentic3d_vllm_gate_20261123/native_cache/cuda
export CUDA_HOME=/home/xuboshen/Anaconda/envs/visual-agent-harness
export CC=/home/xuboshen/Anaconda/envs/visual-agent-harness/bin/x86_64-conda-linux-gnu-cc
export CXX=/home/xuboshen/Anaconda/envs/visual-agent-harness/bin/x86_64-conda-linux-gnu-c++
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
exec /tmp/agentic3d_vllm_gate_20261123/env0171/bin/python "$@"
