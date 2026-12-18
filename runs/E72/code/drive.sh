#!/usr/bin/env bash
set -euo pipefail

gpu=${1:?GPU index required}
shift
(( $# > 0 )) || { echo 'Specify cmrw, dcflow, or both methods' >&2; exit 2; }
for method in "$@"; do
    [[ $method =~ ^(cmrw|dcflow)$ ]]
done
[[ $gpu =~ ^[0-9]+(,[0-9]+)*$ || ( $gpu == auto && $# == 1 && $1 == cmrw ) ]]

cd -- "$(dirname -- "$0")/../../.."
run=runs/E72
if [[ $gpu == auto ]]; then
    gpu_uuid="auto-$(hostname -s)"
else
    gpu_uuid=$(timeout 10 nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader | paste -sd, -)
fi
mkdir -p "$run/.claims"
claim="$run/.claims/driver-$gpu_uuid"
mkdir "$claim" || { echo "E72 already has a driver for $gpu_uuid" >&2; exit 3; }
trap 'rmdir "$claim"' EXIT

complete() {
    local record="$run/launch/$1.json"
    [[ -s $record ]] && /opt/envs/wb/bin/python -c 'import json, sys; last = json.load(open(sys.argv[1]))[-1]; sys.exit(0 if last.get("complete") and last.get("status") == "ok" else 1)' "$record"
}

select_gpus() {
    local cards active
    local -a idle=()
    cards=$(timeout 10 nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits) || return 1
    active=$(timeout 10 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || return 1
    mapfile -t idle < <(awk -F', *' -v active="$active" '$3 == 0 && index(active, $2) == 0 {print $1}' <<< "$cards")
    if (( ${#idle[@]} >= 4 )); then
        printf '%s,%s,%s,%s\n' "${idle[@]:0:4}"
    elif (( ${#idle[@]} >= 2 )); then
        printf '%s,%s\n' "${idle[@]:0:2}"
    else
        return 1
    fi
}

while true; do
    pending=0
    for method in "$@"; do
        if complete "$method"; then
            continue
        fi
        pending=1
        selected=$gpu
        if [[ $gpu == auto ]]; then
            selected=$(select_gpus) || continue
        fi
        status=0
        bash "$run/code/start.sh" "$selected" "$method" train || status=$?
        case $status in
            3|4) ;; # Claimed by an E72 worker, or the shared GPU is busy.
            0) if ! complete "$method"; then sleep 300; fi ;;
            *) exit "$status" ;;
        esac
    done
    if (( pending == 0 )); then
        exit 0
    fi
    sleep 60
done
