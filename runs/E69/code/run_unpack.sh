#!/usr/bin/env bash
set -euo pipefail

run=runs/E69
python=/opt/envs/wb/bin/python
mkdir -p "$run/.claims"
lock="$run/.claims/unpack-inputs"
mkdir "$lock"
trap 'rmdir "$lock"' EXIT

"$python" -m workbench.launch begin "$run" main -- bash "$run/code/run_unpack.sh"
status=ok
if ! bash "$run/code/unpack_inputs.sh" annotations || ! bash "$run/code/unpack_inputs.sh" images; then
    status=fail
fi
"$python" -m workbench.launch end "$run" main "$status"
[[ "$status" == ok ]]
