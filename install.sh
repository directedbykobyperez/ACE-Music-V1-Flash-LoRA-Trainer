#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
for tool in ffmpeg ffprobe python3.12; do
  command -v "$tool" >/dev/null || { echo "Missing $tool. See README.md"; exit 1; }
done
if [ "${1:-gpu.txt}" = gpu.txt ]; then
  command -v git >/dev/null || { echo 'Install Git first.'; exit 1; }
fi
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r "${1:-gpu.txt}"
if [ "${1:-gpu.txt}" = gpu.txt ]; then
  if [ "${ACE_FAST_CONV:-0}" = 1 ]; then
    .venv/bin/python -m pip install ninja packaging setuptools wheel
    .venv/bin/python -m pip install --no-build-isolation --no-deps causal-conv1d==1.7.0
    .venv/bin/python -c 'import torch; from causal_conv1d import causal_conv1d_fn, causal_conv1d_update'
  fi
  .venv/bin/python -c 'import torch,acemusic; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA unavailable. Check your NVIDIA driver before training.")'
fi
echo 'Start the local studio with bash start.sh'
