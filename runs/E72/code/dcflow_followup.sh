#!/usr/bin/env bash
set -euo pipefail

index=$1
shift
cd -- "$(dirname -- "$0")/../../.."
run=runs/E72
scratch="$run/ckpt/dcflow-followup"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TORCH_HOME=${TORCH_HOME:-/remote-home/xufang/YGC/weights/torch_home}
export MOON_DATA_V2=${MOON_DATA_V2:-/remote-home/xufang/YGC/dataset/Moon-v2}
export MOON_GIT_TIMEOUT=${MOON_GIT_TIMEOUT:-240}
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(timeout 10 nvidia-smi -i "$index" --query-gpu=uuid --format=csv,noheader)
mkdir -p "$run/.claims" "$scratch"
for state in "$@"; do
    claim="$run/.claims/dcflow-341-$state"
    mkdir "$claim" || { echo "Work already claimed: $state" >&2; exit 3; }
    trap 'rmdir "$claim"' EXIT
    active=$(timeout 10 nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader,nounits)
    [[ -z $active ]] || { echo "GPU $index ($CUDA_VISIBLE_DEVICES) is busy" >&2; exit 4; }
    if [[ $state == replay ]]; then
        entry=dcflow_followup_views.py
        args=(--replay-only)
    elif [[ $state == views ]]; then
        entry=dcflow_followup_views.py
        args=()
    else
        entry=dcflow_followup.py
        args=("$state")
    fi
    logfile="$scratch/$state-$(date +%Y%m%d-%H%M%S)-$(hostname -s)-g$index.log"
    /opt/envs/loftr/bin/python -u "$run/code/$entry" "${args[@]}" 2>&1 | tee -a "$logfile"
    rmdir "$claim"
    trap - EXIT
done
