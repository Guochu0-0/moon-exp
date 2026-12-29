#!/usr/bin/env bash
set -euo pipefail

run=runs/E73
method=anymatch
loftr=/opt/envs/loftr/bin/python
wb=/opt/envs/wb/bin/python
config=configs/baselines/anymatch_roma__minmax.json
export CUDA_VISIBLE_DEVICES="${GPU:?}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TORCH_HOME=/remote-home/xufang/YGC/weights/torch_home
export MOON_WEIGHTS=/remote-home/xufang/YGC/weights
export MOON_DATA_V2=/remote-home/xufang/YGC/dataset/Moon-v2

"$wb" -m workbench.launch begin "$run" "$method" -- bash "$run/code/baseline.sh"
trap '"$wb" -m workbench.launch end "$run" "$method" fail' EXIT
for split in val test; do
    "$loftr" -m baselines.match "$config" --split "$split" --run "$run" --name "$method" --out "$run/ckpt/baseline"
    "$wb" -m baselines.fit "$run/ckpt/baseline/$method" --split "$split" --run "$run"
    "$wb" -m runs.E73.code.check_baseline "$split"
done
"$wb" -m workbench.launch end "$run" "$method" ok
trap - EXIT
