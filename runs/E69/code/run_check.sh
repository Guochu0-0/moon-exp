#!/usr/bin/env bash
set -euo pipefail

run=runs/E69
python=/opt/envs/loftr/bin/python
data=/remote-home/xufang/YGC/dataset/PSC6K
weights=/remote-home/xufang/YGC/weights/torch_home/hub/checkpoints/dinov2_vits14_pretrain.pth
mkdir -p "$run/.claims"
lock="$run/.claims/check-inputs"
mkdir "$lock"
trap 'rmdir "$lock"' EXIT

export CUDA_VISIBLE_DEVICES=""
verify=("$python" "$run/code/verify_inputs.py" "$data" "$data/sketchy" "$weights" "$run/extra/input-manifest.json")
"$python" -m workbench.launch begin "$run" main -- "${verify[@]}"
status=ok
"${verify[@]}" || status=fail
"$python" -m workbench.launch end "$run" main "$status"
[[ "$status" == ok ]]
