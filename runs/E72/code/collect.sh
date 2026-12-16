#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")/../../.."
run=runs/E72
wb=/opt/envs/wb/bin/python
mkdir -p "$run/.claims"
claim="$run/.claims/collect"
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

until complete cmrw && complete dcflow; do
    sleep 300
done

timeout 300 /opt/envs/loftr/bin/python "$run/code/plot.py"

git add -- "$run/launch" "$run/preds" "$run/extra"
if ! git diff --cached --quiet -- "$run"; then
    git commit -m 'Record terminal E72 validation curves and predictions' -- "$run/launch" "$run/preds" "$run/extra"
fi
timeout 300 git push origin HEAD:moon-332
