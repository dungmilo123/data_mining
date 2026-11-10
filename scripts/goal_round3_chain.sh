#!/bin/sh
# Round-3 registered runs, one guarded systemd service at a time; a step is
# skipped when its output exists (resumable). Usage: sh scripts/goal_round3_chain.sh [step-prefix]
set -u
OUT=artifacts/goal4
GPU=runtimes/gpu/.venv/bin/python
ONLY=${1:-}
LARGE_REV=d4aa6901d3a41ba39fb536a557fa166f842b0e09

step() {  # name output command...
  name=$1; out=$2; shift 2
  case "$name" in "$ONLY"*) ;; *) return 0 ;; esac
  [ -f "$out" ] && { echo "skip $name"; return 0; }
  # a previous driver may have left this step's service running
  while systemctl --user is-active --quiet "rp-r3-$name.service"; do sleep 30; done
  [ -f "$out" ] && { echo "done-by-previous $name"; return 0; }
  echo "== $name $(date +%T)"
  systemd-run --user --wait --collect --quiet --unit="rp-r3-$name" \
    -p MemoryMax=6G -p MemorySwapMax=0 -p CPUQuota=200% -p TasksMax=32 \
    -p RuntimeMaxSec="${LIMIT:-3600}" -p TimeoutStopSec=5 -p WorkingDirectory="$PWD" \
    -p StandardOutput=append:"$PWD/$OUT/logs/$name.log" \
    -p StandardError=append:"$PWD/$OUT/logs/$name.log" \
    /usr/bin/env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
    /usr/bin/time -v "$@"
  echo "   exit $? $(date +%T)"
}
mkdir -p "$OUT/logs"
for p in selection shift; do
  step "2a-$p" "$OUT/kernel-shiftweight-$p.json" uv run --frozen python scripts/goal_round3_kernel.py \
    shiftweight --protocol "$p" --out "$OUT/kernel-shiftweight-$p.json"
  step "4a-$p" "$OUT/kernel-selftrain-$p.json" uv run --frozen python scripts/goal_round3_kernel.py \
    selftrain --protocol "$p" --out "$OUT/kernel-selftrain-$p.json"
  step "2b-binary-$p" "$OUT/tabicl-binary-noyear-$p.json" "$GPU" scripts/goal_tabular.py \
    --binary --no-year --protocol "$p" --out "$OUT/tabicl-binary-noyear-$p.json"
  step "2b-five-$p" "$OUT/tabicl-five-noyear-$p.json" "$GPU" scripts/goal_tabular.py \
    --no-year --protocol "$p" --out "$OUT/tabicl-five-noyear-$p.json"
  for s in 29 30; do
    step "3a-s$s-$p" "$OUT/ft-title-s$s-$p.json" uv run --frozen python scripts/goal.py finetune \
      --name "ft-title-s$s" --seed "202610$s" --epochs 6 --protocol "$p" \
      --out "$OUT/ft-title-s$s-$p.json"
  done
done
# bge-large: ~3x the base fine-tune; single 20-fold worker, so a longer finite deadline.
LIMIT=7200
for p in selection shift; do
  step "3b-large-$p" "$OUT/ft-large-$p.json" uv run --frozen python scripts/goal.py \
    finetune --name ft-large --model BAAI/bge-large-en-v1.5 --revision "$LARGE_REV" \
    --freeze 12 --epochs 6 --protocol "$p" --out "$OUT/ft-large-$p.json"
done
echo chain-done
