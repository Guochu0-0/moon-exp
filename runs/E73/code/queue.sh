#!/usr/bin/env bash
set -euo pipefail

run=runs/E73
python=/opt/envs/loftr/bin/python

# Give both training jobs their checkpoint budget before running the validation sweeps.
for method in cmrw dcflow; do
    "$python" scripts/finetune/run.py "$run" --method "$method" --train-only
    test -f "$run/ckpt/$method/train.done"
done

for method in cmrw dcflow; do
    "$python" scripts/finetune/run.py "$run" --method "$method" --eval-only
    test -f "$run/sweep/$method/peak.json"
done

while [ "$(timeout 15 nvidia-smi -i "${GPU:?}" --query-gpu=memory.used --format=csv,noheader,nounits)" -ne 0 ]; do
    sleep 30
done
bash "$run/code/baseline.sh"
