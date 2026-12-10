#!/usr/bin/env bash
set -euo pipefail

gpu=${1:?Specify the physical GPU index}
mode=${2:?Specify smoke, train or eval}
[[ $gpu =~ ^[0-9]+$ ]]
case $mode in smoke|train|eval) ;; *) exit 2 ;; esac

cd -- "$(dirname -- "$0")/../../.."
run=runs/E70
claim="$run/.claims/runner"
mkdir -p "$run/.claims" "$run/ckpt/main"
mkdir "$claim" || { echo "E70 already has an active runner" >&2; exit 3; }
trap 'rmdir "$claim"' EXIT

processes=$(timeout 10 nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z $processes ]] || { echo "GPU $gpu currently has compute processes: $processes" >&2; exit 4; }
export CUDA_VISIBLE_DEVICES="$gpu" CUDA_DEVICE_ORDER=PCI_BUS_ID
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MOON_GIT_TIMEOUT=300
timeout --kill-after=30 14200 /opt/envs/loftr/bin/python -u "$run/code/run.py" "$mode" "${@:3}"
