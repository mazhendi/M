#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -ne 4 ]]; then
  echo 'Usage: bash run_pipeline.sh TRAIN_ROOT TEST_ROOT PVT_WEIGHTS RUN_DIR' >&2
  exit 2
fi
train_root="$1"
test_root="$2"
pvt_weights="$3"
run_dir="$4"
python train.py --config configs/default.json --train-path "$train_root" --pretrained "$pvt_weights" --output "$run_dir"
python deploy.py --checkpoint "$run_dir/final.pth" --output "$run_dir/deploy.pth"
python predict.py --checkpoint "$run_dir/deploy.pth" --test-root "$test_root" --output "$run_dir/predictions"
python evaluate.py --pred-root "$run_dir/predictions" --test-root "$test_root" --output "$run_dir/metrics"
