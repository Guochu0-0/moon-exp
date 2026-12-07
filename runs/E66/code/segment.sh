#!/usr/bin/env bash
set -euo pipefail

gpu=${1:?Usage: segment.sh GPU_INDEX}
worktree=$(git rev-parse --show-toplevel)
ygc=$(dirname "$(dirname "$worktree")")
lock="$ygc/moon-322-train.lock"
mkdir "$lock"
trap 'rmdir "$lock"' EXIT
cd "$worktree"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
/opt/envs/loftr/bin/python -u runs/E66/code/run.py
