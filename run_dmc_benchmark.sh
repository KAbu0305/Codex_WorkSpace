#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/RemoteSensing"

DMC=/sys/class/devfreq/dmc
OLD_GOV=$(cat "$DMC/governor")
OLD_MIN=$(cat "$DMC/min_freq")
OLD_MAX=$(cat "$DMC/max_freq")
OLD_CUR=$(cat "$DMC/cur_freq")
MAX_FREQ=$(tr ' ' '\n' < "$DMC/available_frequencies" | awk 'NF { last=$1 } END { print last }')

restore_dmc() {
  echo "[DMC] restoring governor=$OLD_GOV min=$OLD_MIN max=$OLD_MAX"
  sudo sh -c "echo $OLD_MAX > $DMC/max_freq"
  sudo sh -c "echo $OLD_MIN > $DMC/min_freq"
  sudo sh -c "echo $OLD_GOV > $DMC/governor"
  echo "[DMC] restored governor=$(cat "$DMC/governor") min=$(cat "$DMC/min_freq") max=$(cat "$DMC/max_freq") cur=$(cat "$DMC/cur_freq")"
}
trap restore_dmc EXIT

echo "[DMC] before governor=$OLD_GOV min=$OLD_MIN max=$OLD_MAX cur=$OLD_CUR"
echo "[DMC] setting max frequency to $MAX_FREQ"
sudo sh -c "echo $MAX_FREQ > $DMC/max_freq"
sudo sh -c "echo $MAX_FREQ > $DMC/min_freq"
sudo sh -c "echo performance > $DMC/governor"
sleep 1
echo "[DMC] after governor=$(cat "$DMC/governor") min=$(cat "$DMC/min_freq") max=$(cat "$DMC/max_freq") cur=$(cat "$DMC/cur_freq")"

run_one() {
  local model="$1"
  local tag="$2"
  echo
  echo "========== BENCHMARK $tag ($model) =========="
  python3 sat_fastestdet_pipeline_benchmark_full_post.py \
    --model "$model" \
    --image-dir ./dataset/val \
    --input-size 352 \
    --loops 10 \
    --source-mode ram-original \
    --sensor-fps 0 \
    --num-cores 3 \
    --pool-size 8 \
    --warmup 20 \
    --postprocess full \
    --conf-thresh 0.65 \
    --nms-thresh 0.45 \
    --max-det 300 \
    --print-interval 500
}

run_one ./FastestDet.rknn INT8
run_one ./FastestDet_FP16.rknn FP16
