#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")/../../.."
run=runs/E72
wb=/opt/envs/wb/bin/python
split=${1:-val}
case $split in
    val) records=(cmrw dcflow); claim_name=collect ;;
    test) records=(cmrw_test dcflow_test); claim_name=collect-test ;;
    *) exit 2 ;;
esac
mkdir -p "$run/.claims"
claim="$run/.claims/$claim_name"
mkdir "$claim" || { echo 'E72 already has a results collector' >&2; exit 3; }
trap 'rmdir "$claim"' EXIT

complete() {
    local record="$run/launch/$1.json"
    [[ -s $record && ! -d $run/.claims/$1 ]] && "$wb" -c '
import json
import sys
from pathlib import Path
last = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))[-1]
sys.exit(0 if last.get("complete") and last.get("status") == "ok" and last.get("end") else 1)
' "$record"
}

until complete "${records[0]}" && complete "${records[1]}"; do
    sleep 60
done

if [[ $split == test ]]; then
    export MOON_DATA_V2=${MOON_DATA_V2:-/remote-home/xufang/YGC/dataset/Moon-v2}
    timeout 600 "$wb" -m workbench eval E72
    timeout 300 "$wb" -m workbench check
    files=("$run/metrics.json")
    for method in cmrw dcflow; do
        files+=("$run/launch/${method}_test.json" "$run/preds/$method/test.jsonl" "$run/preds/$method/test.meta.json")
    done
else
    timeout 300 /opt/envs/loftr/bin/python "$run/code/plot.py"
    files=("$run/launch" "$run/preds" "$run/extra")
fi

git add -- "${files[@]}"
if ! git diff --cached --quiet -- "${files[@]}"; then
    git commit -m "Record terminal E72 $split predictions" -- "${files[@]}"
fi
timeout 300 git push origin HEAD:moon-332
