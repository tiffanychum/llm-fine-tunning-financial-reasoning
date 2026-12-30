#!/bin/bash
# Runs after GRPO is scored. If GRPO clearly beats the base model (paired p < 0.05 on the clear
# test questions, strict), nothing more is trained. If not, SFT on the base model's own correct
# answers, which the GRPO probe has already made. Rule fixed before any GRPO test score was seen.
set -eo pipefail
cd "$(dirname "$0")/.."
DRIVE="/content/drive/MyDrive/Colab Notebooks"
OUT="$DRIVE/results/sft_qwen3_own_v3"
GRPO=/content/grpo; WORK=/content/own; CKPT=checkpoints/sft_qwen3_own_v3
export WANDB_MODE=offline VLLM_LOGGING_LEVEL=ERROR PYTHONUNBUFFERED=1 TQDM_DISABLE=1
mkdir -p "$WORK" "$OUT"
step() { echo; echo "### $(date -u +%H:%M:%S) $*"; }

if python scripts/06_compare.py $GRPO/test.jsonl --clear-win grpo; then
    step "GRPO clearly beats the base model: no follow-up needed"; exit 0
fi

step "1/4 training data: the base model's own right answers"
[ -f $WORK/probe.jsonl ] || cp $GRPO/probe.jsonl $WORK/
python scripts/05_own_answers.py $WORK/probe.jsonl | tee "$OUT/own_answers_report.json"

step "2/4 train (stops after ${SFT_MINUTES:=110} min and uses the finished epochs)"
[ -d "$CKPT/final" ] || PYTORCH_ALLOC_CONF=expandable_segments:True timeout "${SFT_MINUTES}m" \
    python scripts/02_sft_qwen3.py --config config/sft_qwen3_own_v3.yaml --resume || echo "SFT stopped early"

step "3/4 choose the epoch on the validation questions"
# The base answers are the ones GRPO was compared with
[ -f $WORK/val.jsonl ] || grep '"model": "base"' $GRPO/val.jsonl > $WORK/val.jsonl
[ -f $WORK/test.jsonl ] || cp $GRPO/test.jsonl $WORK/test.jsonl
ADAPTERS=(); DIRS=($(ls -d $CKPT/checkpoint-* | sort -t- -k2 -n))
for i in "${!DIRS[@]}"; do ADAPTERS+=(--adapter "epoch$((i+1))=${DIRS[$i]}"); done
python scripts/04_generate.py --data data/processed/sft_val_v3.jsonl --out $WORK/val.jsonl --backup "$OUT" "${ADAPTERS[@]}"
python scripts/06_compare.py $WORK/val.jsonl --json "$OUT/val_scores.json"
BEST=$(python scripts/06_compare.py $WORK/val.jsonl --best)
BEST_DIR=${DIRS[$((${BEST#epoch}-1))]}
echo "CHOSEN $BEST $BEST_DIR" | tee "$OUT/chosen.txt"

step "4/4 score once on the test questions"
python scripts/04_generate.py --data data/processed/sft_test_v3.jsonl --out $WORK/test.jsonl --backup "$OUT" \
    --adapter "sft_own=$BEST_DIR"
python scripts/06_compare.py $WORK/test.jsonl --json "$OUT/scores.json"
step "FOLLOW-UP DONE"
