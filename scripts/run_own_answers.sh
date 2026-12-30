#!/bin/bash
# SFT on the model's own correct answers, from data to scores. For a Colab A100.
# Everything is copied to Drive, so running it again goes on where it stopped.
set -eo pipefail
cd "$(dirname "$0")/.."
VLLM=/content/vllm/bin/python
DRIVE="/content/drive/MyDrive/Colab Notebooks"
OUT="$DRIVE/results/sft_qwen3_own_v3"
WORK=/content/own; CKPT=checkpoints/sft_qwen3_own_v3
export WANDB_MODE=offline VLLM_LOGGING_LEVEL=ERROR PYTHONUNBUFFERED=1
mkdir -p "$WORK" "$OUT"
cp -n "$OUT"/*.jsonl "$WORK"/ 2>/dev/null || true
step() { echo; echo "### $(date -u +%H:%M:%S) $*"; }

step "1/5 generate answers for the training questions"
$VLLM scripts/04_generate.py --own --data data/processed/sft_train_v3.jsonl --out $WORK/own.jsonl --backup "$OUT"

step "2/5 keep the right ones"
python scripts/05_own_answers.py $WORK/own.jsonl | tee "$OUT/own_answers_report.json"

step "3/5 train"
[ -d "$CKPT/final" ] || PYTORCH_ALLOC_CONF=expandable_segments:True \
    python scripts/02_sft_qwen3.py --config config/sft_qwen3_own_v3.yaml --resume

step "4/5 choose the epoch on the validation questions"
ADAPTERS=(); N=0
for c in $(ls -d $CKPT/checkpoint-* | sort -t- -k2 -n); do N=$((N+1)); ADAPTERS+=(--adapter "epoch$N=$c"); done
$VLLM scripts/04_generate.py --data data/processed/sft_val_v3.jsonl --out $WORK/val.jsonl --backup "$OUT" "${ADAPTERS[@]}"
python scripts/06_compare.py $WORK/val.jsonl --json "$OUT/val_scores.json"
BEST=$(python scripts/06_compare.py $WORK/val.jsonl --best)
BEST_DIR=$(ls -d $CKPT/checkpoint-* | sort -t- -k2 -n | sed -n "${BEST#epoch}p")
echo "CHOSEN $BEST $BEST_DIR" | tee "$OUT/chosen.txt"

step "5/5 score once on the test questions"
TEST=(--adapter "own_answers=$BEST_DIR")
OLD="$DRIVE/checkpoints/sft_qwen3_v2/final"
[ -d "$OLD" ] && cp -rn "$OLD" /content/sft_v2 && TEST+=(--adapter "sft_v2=/content/sft_v2")
$VLLM scripts/04_generate.py --data data/processed/sft_test_v3.jsonl --out $WORK/test.jsonl --backup "$OUT" "${TEST[@]}"
python scripts/06_compare.py $WORK/test.jsonl --json "$OUT/scores.json"
step "ALL DONE"
