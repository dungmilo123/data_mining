#!/bin/sh
# Round-3 direction 3b (amended): bge-large fine-tune with six trainable layers
# (freeze 18 of 24); freeze 12 ran out of memory under the 0.6 GPU cap.
set -u
OUT=artifacts/goal4
LARGE_REV=d4aa6901d3a41ba39fb536a557fa166f842b0e09
mkdir -p "$OUT/logs"
for p in selection shift; do
  [ -f "$OUT/ft-large-$p.json" ] && continue
  echo "== 3b-large18-$p $(date +%T)"
  systemd-run --user --wait --collect --quiet --unit="rp-r3-3b-large18-$p" \
    -p MemoryMax=6G -p MemorySwapMax=0 -p CPUQuota=200% -p TasksMax=32 \
    -p RuntimeMaxSec=7200 -p TimeoutStopSec=5 -p WorkingDirectory="$PWD" \
    -p StandardOutput=append:"$PWD/$OUT/logs/3b-large18-$p.log" \
    -p StandardError=append:"$PWD/$OUT/logs/3b-large18-$p.log" \
    /usr/bin/env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
    /usr/bin/time -v uv run --frozen python scripts/goal.py finetune --name ft-large18 \
    --model BAAI/bge-large-en-v1.5 --revision "$LARGE_REV" --freeze 18 --epochs 6 \
    --protocol "$p" --out "$OUT/ft-large-$p.json"
  echo "   exit $? $(date +%T)"
done
echo chain-3b-done
