#!/bin/sh
# Round-3 baselines on the shift20 instrument (one heavy job, run inside the
# systemd guard). Each step skips when its output already exists (resumable).
set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
OUT=artifacts/goal4
mkdir -p "$OUT"
GPU=runtimes/gpu/.venv/bin/python
run() { echo "== $*"; /usr/bin/time -f '%e s, %M KiB' "$@"; }

[ -f "$OUT/multi-specter-shift.json" ] || run uv run --frozen python scripts/goal.py evaluate \
  --candidate multi-specter --protocol shift --policy blend=0.75,fraction=0.66 \
  --out "$OUT/multi-specter-shift-run.json" --save-predictions "$OUT/multi-specter-shift.json"
[ -f "$OUT/incumbent-shift.json" ] || run uv run --frozen python scripts/goal.py evaluate \
  --candidate incumbent --protocol shift --policy blend=0.75,fraction=0.66 \
  --out "$OUT/incumbent-shift-run.json" --save-predictions "$OUT/incumbent-shift.json"
[ -f "$OUT/ft-title-shift.json" ] || run uv run --frozen python scripts/goal.py finetune \
  --name ft-title --epochs 6 --protocol shift --out "$OUT/ft-title-shift.json"
[ -f "$OUT/tabicl-binary-shift.json" ] || run "$GPU" scripts/goal_tabular.py --binary \
  --protocol shift --out "$OUT/tabicl-binary-shift.json"
[ -f "$OUT/tabicl-five-shift.json" ] || run "$GPU" scripts/goal_tabular.py \
  --protocol shift --out "$OUT/tabicl-five-shift.json"
echo done
