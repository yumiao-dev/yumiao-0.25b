#!/usr/bin/env bash
# SFT 启动脚本（AMD）。预训练跑完后直接 bash run_sft.sh
# 若被中断，下一次用 bash run_sft.sh resume
set -u
cd "$(dirname "$0")"

CKPT=out/pretrain/final.pt
[ -f "$CKPT" ] || CKPT=out/pretrain/latest.pt

RESUME=""
if [ "${1:-}" = "resume" ] && [ -f out/sft/latest.pt ]; then
  RESUME="--resume out/sft/latest.pt"
  echo "[$(date +%H:%M:%S)] 从 out/sft/latest.pt 续训"
else
  echo "[$(date +%H:%M:%S)] 从 $CKPT 开始 SFT"
fi

python3 -u train_sft.py \
  --config configs/model_0.25b_amd.json \
  --ckpt "$CKPT" \
  --data data/sft/mix \
  --out out/sft \
  --epochs 3 \
  --micro-batch 40 \
  --grad-accum 5 \
  --lr 5e-5 \
  $RESUME
