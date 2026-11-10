#!/bin/sh
# Round-3 direction 4b: transductive SimCSE adaptation of BGE-base on all
# visible titles, then the unchanged ft-title recipe from the adapted encoder.
set -u
OUT=artifacts/goal4
GPU=runtimes/gpu/.venv/bin/python
DAPT=$OUT/dapt-bge-simcse
mkdir -p "$OUT/logs"

guard() {  # name command...
  name=$1; shift
  echo "== $name $(date +%T)"
  systemd-run --user --wait --collect --quiet --unit="rp-r3-$name" \
    -p MemoryMax=6G -p MemorySwapMax=0 -p CPUQuota=200% -p TasksMax=32 \
    -p RuntimeMaxSec=3600 -p TimeoutStopSec=5 -p WorkingDirectory="$PWD" \
    -p StandardOutput=append:"$PWD/$OUT/logs/$name.log" \
    -p StandardError=append:"$PWD/$OUT/logs/$name.log" \
    /usr/bin/env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
    /usr/bin/time -v "$@"
  echo "   exit $? $(date +%T)"
}

[ -f "$DAPT/dapt-manifest.json" ] || guard 4b-dapt "$GPU" runtimes/gpu/dapt_simcse.py --out "$DAPT"
for p in selection shift; do
  [ -f "$OUT/ft-dapt-$p.json" ] || guard "4b-ft-$p" uv run --frozen python scripts/goal.py finetune \
    --name ft-dapt --model "$DAPT" --revision local-simcse --epochs 6 --protocol "$p" \
    --out "$OUT/ft-dapt-$p.json"
done
echo chain-4b-done
