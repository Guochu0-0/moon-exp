#!/usr/bin/env bash
set -euo pipefail

gpu=${1:?GPU index required}
shift
(( $# > 0 )) || { echo 'Specify cmrw, dcflow, or both methods' >&2; exit 2; }
for method in "$@"; do
    [[ $method =~ ^(cmrw|dcflow)$ ]]
done
[[ $gpu =~ ^[0-9]+(,[0-9]+)*$ ]]

cd -- "$(dirname -- "$0")/../../.."
run=runs/E72
gpu_uuid=$(timeout 10 nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader | paste -sd, -)
mkdir -p "$run/.claims"
claim="$run/.claims/driver-$gpu_uuid"
mkdir "$claim" || { echo "E72 already has a driver for $gpu_uuid" >&2; exit 3; }
trap 'rmdir "$claim"' EXIT

complete() {
    local record="$run/launch/$1.json"
    [[ -s $record ]] && /opt/envs/wb/bin/python -c 'import json, sys; last = json.load(open(sys.argv[1]))[-1]; sys.exit(0 if last.get("complete") and last.get("status") == "ok" else 1)' "$record"
}

while true; do
    pending=0
    for method in "$@"; do
        if complete "$method"; then
            continue
        fi
        pending=1
        status=0
        bash "$run/code/start.sh" "$gpu" "$method" train || status=$?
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
