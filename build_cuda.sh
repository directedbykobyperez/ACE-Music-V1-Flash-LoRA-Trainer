#!/bin/bash
set -eu
cuda=$(python -c 'import torch; print(torch.version.cuda)')
if ! command -v nvcc >/dev/null; then
  python -m pip install "nvidia-cuda-nvcc==$cuda.*" "nvidia-cuda-crt==$cuda.*" "nvidia-nvvm==$cuda.*"
  export CUDA_HOME=$(python -c 'import site,pathlib; print(next(p.parent.parent for root in site.getsitepackages() for p in pathlib.Path(root,"nvidia").rglob("bin/nvcc")))')
  export PATH="$CUDA_HOME/bin:$PATH"
fi
nvcc --version
python -m pip install ninja wheel setuptools packaging
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
if [ -n "${CUDA_HOME:-}" ] && [ -f "$CUDA_HOME/lib/libcudart.so.${cuda%%.*}" ]; then
  ln -s "$CUDA_HOME/lib/libcudart.so.${cuda%%.*}" "$work/libcudart.so"
  export LIBRARY_PATH="$work${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi
git clone --depth 1 --branch v1.7.0 https://github.com/Dao-AILab/causal-conv1d.git src
cd src
# Build only for the Modal A100 and L4 targets.
sed -i '/^    # HACK: The compiler flag/i\    cc_flag = ["-gencode", "arch=compute_80,code=sm_80", "-gencode", "arch=compute_89,code=sm_89"]' setup.py
export MAX_JOBS=2 CAUSAL_CONV1D_FORCE_BUILD=TRUE
python -m pip install -v --no-build-isolation --no-deps .
cd ..
python -c 'import torch; from causal_conv1d import causal_conv1d_fn, causal_conv1d_update; import causal_conv1d_cuda; print("CUDA extension imported")'
