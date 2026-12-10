#!/usr/bin/env bash
set -euo pipefail

gpu=${1:?Specify the physical GPU index}
[[ $gpu =~ ^[0-9]+$ ]]
cd -- "$(dirname -- "$0")/../../.."
run=runs/E70
mkdir -p "$run/.claims"
claim="$run/.claims/full-run"
mkdir "$claim" || { echo "E70 already has a full-run driver" >&2; exit 3; }
trap 'rmdir "$claim"' EXIT

run_when_idle() {
    local mode=$1 active status
    while true; do
        active=$(timeout 10 nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
        if [[ -z $active ]]; then
            status=0
            bash "$run/code/start.sh" "$gpu" "$mode" || status=$?
            # Code 4 is emitted before Python starts if another process reached this GPU first.
            if (( status != 4 )); then
                return "$status"
            fi
        fi
        sleep 30
    done
}

while [[ ! -s "$run/ckpt/main/terminal.pt" ]]; do
    echo "$(date -Is) training segment"
    run_when_idle train
    if [[ ! -s "$run/ckpt/main/terminal.pt" ]]; then
        echo "$(date -Is) checkpoint saved; releasing GPU for five minutes before checking again"
        sleep 300
    fi
done

echo "$(date -Is) evaluating terminal weights"
run_when_idle eval
