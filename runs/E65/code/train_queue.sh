#!/usr/bin/env bash
# Each worker waits for all four GPUs on its host before starting one DDP run.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

run=runs/E65
host=$(hostname)
lock="$run/.claims/training_queue_$host"
mkdir -p "$run/.claims"
mkdir "$lock"
trap 'rmdir -- "$lock"' EXIT

gpus=0,1,2,3
printf '%s %s waiting for four idle GPUs on the same host\n' "$(date -Is)" "$host"
while true; do
    pending=()
    for config in "$run"/configs/k*.toml; do
        method=${config##*/}
        method=${method%.toml}
        if [[ ! -f "$run/ckpt/$method/train.done" ]]; then
            pending+=("$method")
        fi
    done
    if (( ${#pending[@]} == 0 )); then
        echo 'All E65 training runs are complete.'
        exit 0
    fi

    if apps=$(timeout 15s nvidia-smi -i "$gpus" --query-compute-apps=pid --format=csv,noheader) &&
        cards=$(timeout 15s nvidia-smi -i "$gpus" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) &&
        [[ -z "$apps" ]] &&
        awk -F, '$1 >= 100 || $2 != 0 { busy = 1 } END { exit (NR != 4 || busy) }' <<< "$cards"; then
        for method in "${pending[@]}"; do
            if [[ -d "$run/.claims/$method" ]]; then
                continue
            fi
            printf '%s %s has four idle GPUs, starting %s\n' "$(date -Is)" "$host" "$method"
            GPU="$gpus" /opt/envs/loftr/bin/python scripts/finetune/run.py "$run" --method "$method" --train-only
            break
        done
    fi
    sleep 60
done
