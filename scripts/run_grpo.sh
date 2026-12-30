#!/bin/bash
# GRPO from the base model, from data to scores. For a Colab A100 (40 GB).
# Usage: bash scripts/run_grpo.sh setup|probe|speed|train|score
# Everything is copied to Drive, so a stage that is run again goes on where it stopped.
set -eo pipefail
cd "$(dirname "$0")/.."
DRIVE="/content/drive/MyDrive/Colab Notebooks"
OUT="$DRIVE/results/grpo_qwen3_v3"
WORK=/content/grpo; CKPT=checkpoints/grpo_qwen3_v3
export UNSLOTH_VLLM_STANDBY=1 VLLM_LOGGING_LEVEL=ERROR PYTHONUNBUFFERED=1 TQDM_DISABLE=1
mkdir -p "$WORK" "$OUT"
restore() { [ -f "$WORK/$1" ] || cp "$OUT/$1" "$WORK/" 2>/dev/null || true; }
checkpoints() { ls -d $CKPT/checkpoint-* | sort -t- -k2 -n; }

case "$1" in
setup)
    # Versions from Unsloth's own Qwen3-8B GRPO notebook, which pins them for Colab
    pip install -q --upgrade uv
    echo "numba>=0.61.2" > /tmp/overrides.txt
    KEEP=$(python -c "import numpy, PIL; print(f'numpy=={numpy.__version__} pillow=={PIL.__version__}')")
    uv pip install --system -q --upgrade --override /tmp/overrides.txt vllm==0.15.1 $KEEP torchvision bitsandbytes xformers unsloth
    uv pip install --system -q triton
    AO=$(python -c "import importlib.metadata as m; v=tuple(map(int, m.version('torch').split('+')[0].split('.')[:2])); print('torchao>=0.16.0' if v >= (2, 10) else 'torchao>=0.16.0,<0.18.0')")
    uv pip install --system -q --no-deps --upgrade "$AO"
    uv pip install --system -q transformers==4.57.6 pyyaml python-dotenv
    uv pip install --system -q --no-deps trl==0.22.2
    python -c "import importlib.metadata as m; print({p: m.version(p) for p in ('torch', 'vllm', 'unsloth', 'trl', 'transformers', 'peft')})"
    # The v3 data, rebuilt from the v1 files in Drive and checked
    for f in sft_train_v1 sft_val_v1 rl_raw; do cp "$DRIVE/data/processed/$f.jsonl" data/processed/; done
    python scripts/01_data_pipeline.py --from-v1 | tail -3
    python scripts/01b_labels_v3.py
    (cd data/processed && md5sum -c ../v3.md5)
    python scripts/03_grpo_train.py --test-rewards | tail -3
    ;;
probe)
    restore probe.jsonl
    python scripts/04_generate.py --probe --minutes "${MINUTES:-35}" --chunk 800 --out $WORK/probe.jsonl --backup "$OUT" \
        --data data/processed/rl_raw_v3.jsonl --data data/processed/sft_train_v3.jsonl
    ;;
speed)
    restore probe.jsonl
    python scripts/03_grpo_train.py --probe $WORK/probe.jsonl --max_steps 3
    ;;
train)
    restore probe.jsonl
    LIMIT=$(cat /content/max_minutes 2>/dev/null || echo 170)
    python scripts/03_grpo_train.py --probe $WORK/probe.jsonl --max_minutes "$LIMIT" --resume
    ;;
score)
    restore val.jsonl; restore test.jsonl
    LORA=()
    for c in $(checkpoints); do LORA+=(--adapter "step${c##*-}=$c"); done
    python scripts/04_generate.py --data data/processed/sft_val_v3.jsonl --out $WORK/val.jsonl --backup "$OUT" "${LORA[@]}"
    python scripts/06_compare.py $WORK/val.jsonl --json "$OUT/val_scores.json"
    BEST=$(python scripts/06_compare.py $WORK/val.jsonl --best)
    echo "CHOSEN $BEST" | tee "$OUT/chosen.txt"
    python scripts/04_generate.py --data data/processed/sft_test_v3.jsonl --out $WORK/test.jsonl --backup "$OUT" \
        --adapter "grpo=$CKPT/checkpoint-${BEST#step}"
    python scripts/06_compare.py $WORK/test.jsonl --json "$OUT/scores.json"
    # A failure here must not keep the GPU on: the notebook gives it back after this stage
    bash scripts/run_followup.sh || echo "FOLLOW-UP FAILED"
    ;;
*) echo "unknown stage: $1"; exit 1 ;;
esac
echo "### STAGE DONE: $1"
