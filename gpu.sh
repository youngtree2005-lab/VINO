#!/usr/bin/env bash
# Run from the workspace root. Bind by physical index even if CUDA sorts differently.
set -eu
cd "$(dirname "$0")/.."
case "${1:-}" in 4|5) export PHYSICAL_GPU="$1" ;; *) echo "Select physical GPU 4 or 5" >&2; exit 2 ;; esac
shift
export CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$PHYSICAL_GPU" --query-gpu=uuid --format=csv,noheader)"
[[ "$CUDA_VISIBLE_DEVICES" =~ ^GPU-[a-f0-9-]{36}$ ]] || exit 3
export CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec flock -n "gpu-$PHYSICAL_GPU.lock" .venv/bin/python -u "$@"

