#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")/../../.."
run=runs/E72
method=cmrw_joint
mkdir -p "$run/.claims"
claim="$run/.claims/driver-$method"
mkdir "$claim" || { echo "$method already has a driver" >&2; exit 3; }
trap 'rmdir "$claim"' EXIT

complete() {
    local record="$run/launch/$1.json"
    [[ -s $record ]] && /opt/envs/wb/bin/python -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    last = json.load(f)[-1]
sys.exit(0 if last.get("end") and last.get("complete") and last.get("status") == "ok" else 1)
' "$record"
}

idle_cards() {
    local cards active
    cards=$(timeout 10 nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits) || return 1
    active=$(timeout 10 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || return 1
    # Idle V100s can report a few MiB of driver allocations.
    awk -F', *' -v active="$active" '$3 ~ /^[0-9]+$/ && $3 <= 16 && index(active, $2) == 0 {print $1}' <<< "$cards"
}

while ! complete "$method"; do
    if [[ -e $run/.claims/pause-$method ]]; then
        exit 0
    fi
    cards=$(idle_cards)
    readarray -t idle <<< "$cards"
    if [[ -z $cards ]] || (( ${#idle[@]} < 4 )); then
        sleep 60
        continue
    fi
    chosen=$(IFS=,; echo "${idle[*]:0:4}")
    status=0
    bash "$run/code/start.sh" "$chosen" "$method" train || status=$?
    case $status in
        0) if ! complete "$method"; then sleep 300; fi ;;
        3|4) sleep 60 ;;
        *) exit "$status" ;;
    esac
done

while ! complete "${method}_test"; do
    cards=$(idle_cards)
    if [[ -z $cards ]]; then
        sleep 60
        continue
    fi
    status=0
    bash "$run/code/start.sh" "${cards%%$'\n'*}" "$method" test || status=$?
    case $status in
        0) ;;
        3|4) sleep 60 ;;
        *) exit "$status" ;;
    esac
done
