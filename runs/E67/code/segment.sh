#!/usr/bin/env bash
set -euo pipefail

gpu=${1:?Usage: bash runs/E67/code/segment.sh GPU_INDEX [--segment-hours HOURS]}
shift
worktree=$(git rev-parse --show-toplevel)
ygc=$(dirname "$(dirname "$worktree")")
lock="$ygc/moon-324-train.lock"
mkdir "$lock"
trap 'rmdir "$lock"' EXIT
cd "$worktree"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
export TORCH_HOME="$ygc/weights/torch_home"
export PYTHONPATH="$ygc/weights/sshnet-python310${PYTHONPATH:+:$PYTHONPATH}"
/opt/envs/loftr/bin/python -u runs/E67/code/run.py "$@"
