#!/bin/bash
set -e
cd "$(dirname "$0")/.."
mkdir -p sweep_logs

configs=(
  "1e-3 1e-4"
  "1e-3 1e-3"
  "2e-3 1e-4"
  "5e-4 1e-4"
)

for cfg in "${configs[@]}"; do
  set -- $cfg
  lr=$1
  wd=$2
  echo "=== Starting Modified MyoText: lr=$lr, wd=$wd ==="
  python -m emg2qwerty.train \
    model=myotext_ctc \
    module.use_vanilla=false \
    optimizer.lr=$lr \
    ++optimizer.weight_decay=$wd \
    trainer.max_epochs=60 \
    2>&1 | tee "sweep_logs/myotext_lr${lr}_wd${wd}.log"
done

sudo shutdown -h now