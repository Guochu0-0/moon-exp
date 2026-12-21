#!/usr/bin/env bash
set -euo pipefail

index=$1
shift
cd -- "$(dirname -- "$0")/../../.."
run=runs/E72
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TORCH_HOME=${TORCH_HOME:-/remote-home/xufang/YGC/weights/torch_home}
export MOON_DATA_V2=${MOON_DATA_V2:-/remote-home/xufang/YGC/dataset/Moon-v2}
export MOON_GIT_TIMEOUT=${MOON_GIT_TIMEOUT:-240}
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(timeout 10 nvidia-smi -i "$index" --query-gpu=uuid --format=csv,noheader)
for step in "$@"; do
    active=$(timeout 10 nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader,nounits)
    [[ -z $active ]] || { echo "GPU $index ($CUDA_VISIBLE_DEVICES) is busy" >&2; exit 4; }
    directory="$run/ckpt/cmrw-335/$step"
    claim="$run/.claims/cmrw-335-$step"
    mkdir -p "$directory" "$run/.claims"
    mkdir "$claim" || { echo "Step $step already claimed" >&2; exit 3; }
    trap 'rmdir "$claim"' EXIT
    logfile="$directory/$(date +%Y%m%d-%H%M%S)-$(hostname -s)-g$index.log"
    /opt/envs/loftr/bin/python -u "$run/code/cmrw_followup.py" "$step" 2>&1 | tee -a "$logfile"
    rmdir "$claim"
    trap - EXIT
done
