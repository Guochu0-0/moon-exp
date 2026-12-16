#!/usr/bin/env bash
set -euo pipefail

gpu=${1:?GPU index required}
method=${2:?Method required}
mode=${3:-train}
[[ $gpu =~ ^[0-9]+$ && $method =~ ^(cmrw|dcflow)$ && $mode =~ ^(train|smoke)$ ]]

cd -- "$(dirname -- "$0")/../../.."
run=runs/E72
record=$method
args=()
if [[ $mode == smoke ]]; then
    record=${method}_smoke
    args=(--smoke)
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$gpu
export MOON_DATA_V2=${MOON_DATA_V2:-/remote-home/xufang/YGC/dataset/Moon-v2}
export TORCH_HOME=${TORCH_HOME:-/remote-home/xufang/YGC/weights/torch_home}
export MOON_GIT_TIMEOUT=${MOON_GIT_TIMEOUT:-240}

gpu_uuid=$(timeout 10 nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
active=$(timeout 10 nvidia-smi -i "$gpu_uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z $active ]] || { echo "GPU $gpu ($gpu_uuid) is busy" >&2; exit 4; }
export CUDA_VISIBLE_DEVICES=$gpu_uuid

mkdir -p "$run/.claims" "$run/ckpt/$record"
claim="$run/.claims/$record"
mkdir "$claim" || { echo "$record is already claimed" >&2; exit 3; }
trap 'rmdir "$claim"' EXIT

log="$run/ckpt/$record/$(date +%Y%m%d-%H%M%S)-$(hostname -s)-g$gpu.log"
exec > >(tee -a "$log") 2>&1
/opt/envs/loftr/bin/python -u "$run/code/train.py" "$method" "${args[@]}"
