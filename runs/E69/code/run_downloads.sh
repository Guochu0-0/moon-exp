#!/usr/bin/env bash
set -euo pipefail

run=runs/E69
python=/opt/envs/wb/bin/python
mkdir -p "$run/.claims" "$run/raw"
lock="$run/.claims/download-inputs"
mkdir "$lock"
trap 'rmdir "$lock"' EXIT

script="$run/code/download_inputs.sh"
"$python" -m workbench.launch begin "$run" main -- bash "$run/code/run_downloads.sh"
bash "$script" images > "$run/raw/images.log" 2>&1 &
images=$!
status=ok
bash "$script" small > "$run/raw/small.log" 2>&1 || status=fail
wait "$images" || status=fail
"$python" -m workbench.launch end "$run" main "$status"
[[ "$status" == ok ]]
