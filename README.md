# Financial Reasoning — LLM Fine-tuning (Fino1 / Qwen3-8B)

Fine-tunes **Qwen3-8B** on financial numerical reasoning using a two-stage pipeline inspired by
[Fino1](https://arxiv.org/abs/2502.08127) and [Fin-R1](https://arxiv.org/abs/2502.18909):
SFT teaches the reasoning **format**, GRPO teaches getting the **answer correct**.

**Data:** [`TheFinAI/FinCoT`](https://huggingface.co/datasets/TheFinAI/FinCoT) — 5,841 quality-filtered examples with chain-of-thought traces  
**Reference model:** [`TheFinAI/Fin-o1-8B`](https://huggingface.co/TheFinAI/Fin-o1-8B)

---

## Results

| Model | Accuracy | `<think>` rate | `<answer>` rate | Notes |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct (baseline) | 31.4% | 94% | 94% | Project 1 |
| Qwen2.5-7B after SFT | 32.3% | 90.8% | 90% | Project 1 — LR too low, truncation issues |
| Qwen3-8B (baseline, API) | **38.5%** | 0.8% | 99.7% | Project 2 — no thinking mode via API |
| Qwen3-8B (baseline, local) | ~**72%** | ~4% | ~94% | Project 2 — with `enable_thinking=True` |
| Qwen3-8B after SFT | _pending_ | | | Target: ≥77% (+5 pp) |
| Qwen3-8B after SFT + GRPO | _pending_ | | | Target: ≥80% (+3 pp over SFT) |
| Fin-R1 (same algorithm, 60k examples) | 75.2% | — | — | Reference from paper |

All scores on the same 650-example `sft_val_v1.jsonl` held-out set.

---

## Project Structure

```
├── config/
│   ├── sft_qwen3_v1.yaml        # Fino1 SFT hyperparameters (active)
│   ├── sft_v1.yaml              # Project 1 SFT config (Qwen2.5-7B)
│   └── grpo_v1.yaml             # GRPO hyperparameters
├── data/
│   ├── raw/                     # downloaded datasets (gitignored)
│   └── processed/               # filtered/formatted splits (gitignored)
│       ├── sft_train_v1.jsonl   # 5,841 training examples
│       ├── sft_val_v1.jsonl     # 650 validation examples (eval set)
│       └── rl_raw.jsonl         # 1,319 examples for GRPO
├── scripts/
│   ├── 00_eval_qwen3.py         # Colab eval — Qwen3 (GPU, enable_thinking)
│   ├── 00_eval_qwen3_local.py   # Local eval — Qwen3 via OpenRouter API
│   ├── 00_setup_eval.py         # Project 1 eval (Qwen2.5)
│   ├── 00_setup_eval_local.py   # Project 1 local eval (OpenRouter/Poe)
│   ├── 01_data_pipeline.py      # FinCoT download → filter → split
│   ├── 02_sft_qwen3.py          # Fino1-style SFT (active)
│   ├── 02_sft_train.py          # Project 1 SFT (Qwen2.5)
│   ├── 03_grpo_train.py         # GRPO reinforcement learning
│   └── utils.py                 # Shared scoring (extract_number, score_completion)
├── results/
│   ├── baseline/                # Qwen2.5-7B baseline scores
│   ├── baseline_qwen3/          # Qwen3-8B baseline scores  ← current
│   └── baseline_local/          # Local API-based baselines
├── colab_qwen3_fino1.ipynb      # Main Colab notebook (Fino1 / Qwen3-8B)
├── .env.example                 # Copy to .env and fill in API keys
└── requirements.txt
```

---

## Stack

### Core Training
| Library | Version | Role |
|---|---|---|
| [Unsloth](https://github.com/unslothai/unsloth) | latest | 2× faster fine-tuning, 4-bit NF4 model loading, patches TRL/PEFT at import time |
| [TRL](https://github.com/huggingface/trl) | ≥0.12 | `SFTTrainer` for supervised fine-tuning; `GRPOTrainer` for reinforcement learning |
| [Transformers](https://github.com/huggingface/transformers) | ≥4.45 | `AutoModelForCausalLM`, tokenizer, `apply_chat_template` with `enable_thinking=True` |
| [PEFT](https://github.com/huggingface/peft) | ≥0.12 | LoRA adapter — 16M trainable params out of 8B (rank=16, 7 projection layers) |
| [bitsandbytes](https://github.com/TimDettmers/bitsandbytes) | via unsloth | NF4 4-bit quantization — loads Qwen3-8B into ~5 GB VRAM |
| [Datasets](https://github.com/huggingface/datasets) | ≥2.20 | Loads `TheFinAI/FinCoT` from HuggingFace Hub; wraps JSONL splits as `Dataset` objects |

### Training Techniques
| Technique | Config | Why |
|---|---|---|
| **LoRA** (Low-Rank Adaptation) | rank=16, alpha=16, 7 modules | Trains <0.2% of parameters; full fine-tuning would OOM on A100 |
| **4-bit NF4 quantization** | `load_in_4bit: true` | Halves VRAM vs bf16; enables 4096 context on A100 40 GB |
| **Gradient accumulation** | steps=16, batch=1 | Effective batch size of 16 matching Fino1, without the VRAM cost |
| **Completion-only loss** | `completion_only_loss=True` | Loss computed on assistant responses only — model doesn't waste capacity memorising the financial context |
| **No packing** | `packing: false` | Each example is its own sequence; eliminates cross-example contamination that degraded format rates in Project 1 |
| **Cosine LR schedule** | warmup 5%, LR=2e-5 | Fino1 model card value; 4× higher than the 5e-6 that failed to converge in Project 1 |
| **GRPO** (Group Relative Policy Optimisation) | G=8, KL=0.02 | Verifiable reward (numeric answer within 1%) replaces preference pairs; more stable than PPO for this task |

### Experiment Tracking & Evaluation
| Tool | Role |
|---|---|
| [Weights & Biases](https://wandb.ai) | Loss curves, reward/entropy monitoring, run comparison across experiments |
| [OpenRouter](https://openrouter.ai) | API-based baseline eval locally (no GPU) — calls `qwen/qwen3-8b` directly |
| `scripts/utils.py` | Shared `score_completion()` + `extract_number()` — same scoring used by training rewards and eval scripts |

### Reasoning Format
The model is trained to produce structured chain-of-thought output:
```
<think>
[step-by-step arithmetic and reasoning]
</think>
<answer>42.5</answer>
```
`enable_thinking=True` in `apply_chat_template` activates Qwen3's native thinking mode during inference. The same format is used as the GRPO reward signal — `has_think`, `has_answer`, and numeric correctness within 1% tolerance.

---

## Quickstart

### Colab (training — requires A100)

```python
# 1. Clone repo and install
!git clone https://github.com/<your-username>/llm-fine-tunning-financial-reasoning.git
%cd llm-fine-tunning-financial-reasoning
!pip install 'unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git' -q
!pip install trl>=0.12.0 transformers>=4.45.0 datasets peft wandb python-dotenv -q

# 2. Authenticate
import os
os.environ["WANDB_API_KEY"] = "your_key"
os.environ["HF_TOKEN"]      = "your_token"

# 3. Upload data to Google Drive, then run in order:
!python scripts/01_data_pipeline.py          # regenerate processed splits
!python scripts/02_sft_qwen3.py \
    --config config/sft_qwen3_v1.yaml        # ~4-6h SFT
!python scripts/00_eval_qwen3.py \
    --model checkpoints/sft_qwen3/best \
    --output results/sft_qwen3/scores.json \
    --tag sft                                # eval SFT vs baseline
!python scripts/03_grpo_train.py \
    --config config/grpo_v1.yaml             # ~6-10h GRPO
!python scripts/00_eval_qwen3.py \
    --model checkpoints/grpo_qwen3/best \
    --output results/grpo_qwen3/scores.json \
    --tag grpo                               # final eval
```

Open `colab_qwen3_fino1.ipynb` for the full step-by-step notebook.

### Local (baseline eval — no GPU needed)

```bash
# Install
pip install datasets openai wandb tqdm python-dotenv

# Set OpenRouter key
export OPENROUTER_API_KEY=sk-or-...

# Regenerate val set (one-time)
WANDB_MODE=disabled python scripts/01_data_pipeline.py

# Run Qwen3-8B baseline via OpenRouter (~30 min, resumes if interrupted)
python scripts/00_eval_qwen3_local.py

# Quick sanity check (10 examples)
python scripts/00_eval_qwen3_local.py --limit 10
```

---

## Fino1 Approach — What Changed from Project 1

| | Project 1 (Qwen2.5-7B) | Project 2 (Qwen3-8B / Fino1) |
|---|---|---|
| Base model | Qwen2.5-7B-Instruct | **Qwen3-8B** |
| Baseline accuracy | 31.4% | **~72%** (local) |
| Data format | Raw text (manual `<\|im_start\|>` tokens) | **Conversational messages dict** |
| Chat template | Hand-built strings | **TRL auto-applies Qwen3 template** |
| Learning rate | 5e-6 (too low — loss never converged) | **2e-5** (Fino1 value) |
| max_seq_length | 2048 (OOM fix — truncated `<answer>` tags) | **4096** (4-bit loading) |
| Packing | True (caused format degradation) | **False** (per-example sequences) |
| Loss | Computed over full sequence | **Assistant turn only** (`completion_only_loss=True`) |

---

## Phase Gate Criteria

| Phase | Gate | Action if missed |
|---|---|---|
| Data | ≥5,000 quality-filtered examples | Lower quality filter threshold |
| SFT | Accuracy ≥77% (+5 pp over 72% baseline) | Check W&B loss curves; LR or format issue |
| GRPO | ≥+3 pp over SFT | Verify reward > 0 and entropy > 0.15 in W&B |

---

## Key Design Decisions

| Decision | Choice | Why |
|---|---|---|
| Base model | Qwen3-8B | Native thinking mode; 72% pre-SFT baseline vs 31% for Qwen2.5-7B |
| RL algorithm | GRPO | Financial answers are verifiable — no preference pairs needed (Fino1 / Fin-R1) |
| SFT before GRPO | Yes | GRPO-only without SFT warmup is significantly worse (Fin-R1 ablation) |
| RL data | Solvable questions only | `filter_solvable()` keeps examples where SFT model gets ≥1/8 correct — matches Fin-R1 |
| CoT data | `TheFinAI/FinCoT` (existing traces) | No API calls needed; 7,686 examples with pre-generated reasoning |
| Difficulty filter | Heuristic rules | Removes trivially easy examples; aligned with Fino1's philosophy |

---

