#!/bin/sh
# Round-4 registered member (experiments/goal-round4.md): Qwen3-Embedding-4B
# QLoRA on selection20 then shift20. One guarded systemd service per fold: in a
# single worker process the second fold's 4-bit load hit CUDA OOM under the 0.6
# cap (GPU memory not returned between folds), so every fold gets a fresh
# process. A fold is skipped when its per-seed output exists; the per-seed
# bundles are then merged by scripts/goal_round4_merge.py.
set -u
OUT=artifacts/goal4/qwen4-lora
INSTRUCTION="Represent the research topics and technical methods of a scientific paper for classifying a researcher's reading interests."
mkdir -p "$OUT" artifacts/goal4/logs
for p in selection shift; do
  case $p in selection) seeds=$(seq 42 61) ;; shift) seeds=$(seq 100 119) ;; esac
  for s in $seeds; do
    out="$OUT/$p-$s.json"
    [ -f "$out" ] && continue
    echo "== qwen4-$p-$s $(date +%T)"
    systemd-run --user --wait --collect --quiet --unit="rp-r4-qwen4-$p-$s" \
      -p MemoryMax=6G -p MemorySwapMax=0 -p CPUQuota=200% -p TasksMax=32 \
      -p RuntimeMaxSec=1800 -p TimeoutStopSec=5 -p WorkingDirectory="$PWD" \
      -p StandardOutput=append:"$PWD/artifacts/goal4/logs/5-qwen4-$p.log" \
      -p StandardError=append:"$PWD/artifacts/goal4/logs/5-qwen4-$p.log" \
      /usr/bin/env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
      /usr/bin/time -v uv run --frozen python scripts/goal_binary.py --name qwen4-lora-norm \
      --model Qwen/Qwen3-Embedding-4B --revision 5cf2132abc99cad020ac570b19d031efec650f2b \
      --epochs 3 --lr 1e-4 --head-lr 1e-3 --batch-size 4 --max-length 96 --freeze 0 \
      --pooling last --lora-rank 8 --lora-alpha 16 --lora-dropout 0.05 --normalize-pooling \
      --instruction "$INSTRUCTION" --seed 20261029 --memory-fraction 0.6 \
      --protocol "$p" --seeds "$s" --out "$out"
    echo "   exit $? $(date +%T)"
  done
  uv run --frozen python scripts/goal_round4_merge.py --protocol "$p" \
    --out "artifacts/goal4/qwen4-lora-$p.json"
done
echo chain-4-done
