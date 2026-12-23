#!/usr/bin/env bash
set -euo pipefail

gpu=${1:?GPU index required}
method=${2:?Method required}
mode=${3:-train}
[[ $gpu =~ ^[0-9]+(,[0-9]+)*$ && $method =~ ^(cmrw|cmrw_joint|dcflow)$ && $mode =~ ^(train|smoke|test)$ ]]
IFS=, read -r -a indices <<< "$gpu"
ranks=${#indices[@]}
if [[ $mode == test ]]; then
    [[ $ranks == 1 ]]
elif [[ $method == cmrw_joint ]]; then
    [[ $ranks == 4 ]]
else
    [[ $ranks == 1 || ( $method == cmrw && ( $ranks == 2 || $ranks == 4 ) ) ]]
fi

cd -- "$(dirname -- "$0")/../../.."
run=runs/E72
record=$method
args=(--ranks "$ranks")
if [[ $mode == smoke ]]; then
    record=${method}_smoke_r$ranks
    args+=(--smoke)
elif [[ $mode == test ]]; then
    record=${method}_test
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export MOON_DATA_V2=${MOON_DATA_V2:-/remote-home/xufang/YGC/dataset/Moon-v2}
export TORCH_HOME=${TORCH_HOME:-/remote-home/xufang/YGC/weights/torch_home}
export MOON_GIT_TIMEOUT=${MOON_GIT_TIMEOUT:-240}

gpus=()
for index in "${indices[@]}"; do
    uuid=$(timeout 10 nvidia-smi -i "$index" --query-gpu=uuid --format=csv,noheader)
    active=$(timeout 10 nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
    [[ -z $active ]] || { echo "GPU $index ($uuid) is busy" >&2; exit 4; }
    gpus+=("$uuid")
done
CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${gpus[*]}")
export CUDA_VISIBLE_DEVICES

mkdir -p "$run/.claims" "$run/ckpt/$record"
claim="$run/.claims/$record"
mkdir "$claim" || { echo "$record is already claimed" >&2; exit 3; }
trap 'rmdir "$claim"' EXIT

log="$run/ckpt/$record/$(date +%Y%m%d-%H%M%S)-$(hostname -s)-g$gpu.log"
exec > >(tee -a "$log") 2>&1
if [[ $mode == test ]]; then
    /opt/envs/loftr/bin/python -u "$run/code/eval_terminal.py" "$method"
    exit
fi
available_shm=$(timeout 10 df -Pk /dev/shm | awk 'NR == 2 {print $4}')
if (( available_shm < 32768 )); then
    args+=(--workers 0)
fi
if (( ranks > 1 )); then
    export NCCL_SHM_DISABLE=1
    # 160 can have an exhausted /dev/shm even with several free GPUs. Its NCCL
    # process group bus-errors there even with shared-memory transport disabled.
    if [[ -z ${E72_DIST_BACKEND:-} ]] && (( available_shm < 16384 )); then
        export E72_DIST_BACKEND=gloo
    fi
    export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo}
    /opt/envs/loftr/bin/python -m torch.distributed.run --standalone --nproc-per-node="$ranks" \
        "$run/code/train.py" "$method" "${args[@]}"
else
    /opt/envs/loftr/bin/python -u "$run/code/train.py" "$method" "${args[@]}"
fi
