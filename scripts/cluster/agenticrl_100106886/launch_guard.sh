#!/bin/bash
set -eu
root=/tmp/agenticrl_gpu_guard_20261128
mkdir -p "$root"
exec 9>"$root/launcher.lock"
flock -n 9 || exit 0
echo $$ > "$root/launcher.pid"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
while [ ! -f "$root/STOP" ]; do
    /root/miniconda3/bin/python "$root/code/gpu_util_guard.py" guard >> "$root/guard.log" 2>&1 || true
    sleep 1
done
