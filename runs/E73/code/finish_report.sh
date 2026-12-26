#!/usr/bin/env bash
set -euo pipefail

run=runs/E73
queue_pid=${1:?Pass the E73 queue PID}
wb=/opt/envs/wb/bin/python
loftr=/opt/envs/loftr/bin/python
export MOON_DATA=/remote-home/xufang/YGC/dataset/Moon
export MOON_DATA_V2=/remote-home/xufang/YGC/dataset/Moon-v2

while (timeout 10 ps -o args= -p "$queue_pid" || true) | grep -Fq 'bash runs/E73/code/queue.sh'; do
    sleep 60
done

"$wb" - "$run" <<'PY'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
for method in ("cmrw", "cmrw_eval", "dcflow", "dcflow_eval", "anymatch"):
    records = json.loads((run / "launch" / f"{method}.json").read_text(encoding="utf-8"))
    if not records or not records[-1].get("end") or records[-1].get("status") != "ok":
        raise SystemExit(f"{method} did not finish successfully")
PY

timeout 180 git pull --ff-only
timeout 900 "$wb" -m workbench eval E73
timeout 300 "$loftr" -m runs.E73.code.report
timeout 900 "$wb" -m workbench check
