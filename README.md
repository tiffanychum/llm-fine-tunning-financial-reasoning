# Financial Reasoning — LLM Fine-tuning (Fino1 / Qwen3-8B)

Fine-tunes **Qwen3-8B** on financial numerical reasoning in two stages, following
[Fin-o1](https://arxiv.org/abs/2502.08127) (first called Fino1):
SFT teaches the reasoning **format**, GRPO teaches getting the **answer correct**.

**Data:** [`TheFinAI/FinCoT`](https://huggingface.co/datasets/TheFinAI/FinCoT) (gated: accept its terms first)
**Reference model:** [`TheFinAI/Fin-o1-8B`](https://huggingface.co/TheFinAI/Fin-o1-8B)

---

## Results

### v3 (corrected labels, 378 test questions with one clear answer)

All three models ran in the same setup (vLLM, greedy, A100). p is an exact paired test against the base model.

| Model | Right | Accuracy | 95% interval | p |
|---|---|---|---|---|
| Qwen3-8B | 321 | 84.9% | 81.0% to 88.2% | |
| GRPO from the base model (step 20) | 331 | 87.6% | 83.9% to 90.5% | 0.11 |
| SFT on the base model's own right answers (epoch 1) | 328 | 86.8% | 83.0% to 89.8% | 0.30 |

- **No clear winner.** Both models score higher than the base, but the gaps could be chance. The
  comparison on these 378 questions was fixed beforehand. On all 412 questions, 34 of which have no
  single clear answer, GRPO has 342 and the base 328 (p = 0.04).
- **The setup matters.** The same base model got 329 of the 378 with Hugging Face generation, so
  scores from different setups should not be compared.
- **GRPO broke down.** After about step 130 of 187 the reward fell to zero. The checkpoint was chosen on
  the 183 validation questions, where steps 20 to 120 are all close to the base model.

In the earlier Hugging Face setup, SFT on FinCoT reasoning scored below the base model on the same 378
questions: base 329 (87.0%), v1 checkpoint 306 (81.0%), SFT v2 309 (81.7%).

All numbers: `results/v3/scores_2026-12-30.json`.

### v1 (kept for the record, not reliable)

| Model | Accuracy | Notes |
|---|---|---|
| Qwen2.5-7B-Instruct (baseline) | 31.4% | |
| Qwen2.5-7B after SFT | 32.3% | |
| Qwen3-8B (baseline, API) | 38.5% | almost no reasoning, and an extra prompt instruction |

An audit of v1 found these problems, so its scores should not be quoted as model quality:

- **Wrong labels.** The extraction regex could not read "2014" and returned "201". 11.7% of
  validation labels were pieces of years, and 16.3% did not appear in their own reasoning.
- **Missing evidence.** Evaluation cut the context to 3,000 characters. 78% of validation
  contexts were longer.
- **Leakage.** 29 of 650 validation questions were exact copies of training questions, and
  435 shared a document with training.
- **Unsupported claim.** An earlier README gave a 72% Qwen3-8B baseline. No saved run supports it.

---

## Compared with the Fin-o1 paper

| | Fin-o1 paper (v3) | This project |
|---|---|---|
| Base model | Qwen3-8B (also 14B) | Qwen3-8B |
| Data | FinCoT: 7,686 SFT + 1,500 RL examples | FinCoT subset: 3,490 train, 805 RL, after label checks |
| Stages | SFT, then GRPO | SFT, then GRPO |
| SFT epochs | 3 | 3 |
| SFT learning rate | 5e-6 | 2e-5 |
| Answer format | Written final answer | One number in `<answer>` |
| GRPO reward | GPT-4o judges accuracy and logic, plus format and length | Rules: 80% numeric accuracy, 20% format |
| Hardware for RL | 3 GPUs | 1 GPU, 4-bit QLoRA |
| Evaluation | FinQA, DM-Simplong, XBRL-Math, DM-Complong, with an LLM judge | Held-out FinCoT documents, 1% numeric match |

Scores here cannot be compared with the paper's (Qwen3-8B 62.11 and Fin-o1-8B 73.03 on FinQA),
because the test set and the scoring are different.

---

## Project Structure

```
├── config/
│   ├── sft_qwen3_v2.yaml        # SFT hyperparameters (active)
│   ├── sft_qwen3_v1.yaml        # old run, kept for the record
│   ├── sft_v1.yaml              # Project 1 SFT config (Qwen2.5-7B)
│   ├── grpo_v3.yaml             # GRPO hyperparameters (active): from the base model
│   ├── grpo_v2.yaml             # old plan (from the SFT model), never run
│   └── grpo_v1.yaml             # old config
├── data/
│   ├── raw/                     # downloaded datasets (gitignored)
│   └── processed/               # filtered/formatted splits (gitignored)
│       ├── sft_train_v2.jsonl   # 3,490 training examples
│       ├── sft_val_v2.jsonl     # 206 examples, for decisions during development
│       ├── sft_test_v2.jsonl    # 412 examples, frozen test set
│       ├── rl_raw_v2.jsonl      # 805 examples for GRPO
│       └── *_v3.jsonl           # same questions, better labels: 3,014 / 183 / 412 / 731
│   └── test_labels_v3.json      # the 61 test labels changed or flagged by hand
├── scripts/
│   ├── 00_eval_qwen3.py         # Colab eval — Qwen3 (GPU, enable_thinking)
│   ├── 00_eval_qwen3_local.py   # Local eval — Qwen3 via OpenRouter API
│   ├── 00_setup_eval.py         # Project 1 eval (Qwen2.5)
│   ├── 00_setup_eval_local.py   # Project 1 local eval (OpenRouter/Poe)
│   ├── 01_data_pipeline.py      # FinCoT → check labels → filter → split by document
│   ├── 01b_labels_v3.py         # v2 data → v3 data: fixes signs, drops unclear labels
│   ├── 02_sft_qwen3.py          # SFT (active)
│   ├── 02_sft_train.py          # Project 1 SFT (Qwen2.5)
│   ├── 03_grpo_train.py         # GRPO reinforcement learning
│   ├── labels.py                # Finds and checks the numeric answer
│   ├── label_rules.py           # The v3 label rules
│   └── utils.py                 # Shared prompt, scoring and checkpoint helpers
├── tests/                       # python -m unittest discover tests
├── results/
│   ├── baseline/                # Qwen2.5-7B baseline scores
│   ├── baseline_qwen3/          # Qwen3-8B v1 API baseline (not reliable)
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
| **Gradient accumulation** | steps=16, batch=1 | Effective batch size of 16, without the VRAM cost |
| **Response-only loss** | `train_on_responses_only()` | Loss computed on assistant responses only — model doesn't waste capacity memorising the financial context |
| **No packing** | `packing: false` | Each example is its own sequence; eliminates cross-example contamination that degraded format rates in Project 1 |
| **Cosine LR schedule** | warmup 5%, LR=2e-5 | Our choice for QLoRA; the Fin-o1 paper reports 5e-6 |
| **GRPO** (Group Relative Policy Optimisation) | G=8, KL=0.02 | Verifiable reward (numeric answer within 1%) replaces preference pairs; more stable than PPO for this task |

### Experiment Tracking & Evaluation
| Tool | Role |
|---|---|
| [Weights & Biases](https://wandb.ai) | Loss curves, reward/entropy monitoring, run comparison across experiments |
| [OpenRouter](https://openrouter.ai) | API-based baseline eval locally (no GPU) — calls `qwen/qwen3-8b` directly |
| `scripts/utils.py` | Shared `score_completion()` + `extract_number()` — same number reading in rewards and eval |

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

```bash
python scripts/00_eval_qwen3.py --model unsloth/Qwen3-8B --tag baseline
python scripts/02_sft_qwen3.py --config config/sft_qwen3_v2.yaml
python scripts/00_eval_qwen3.py --model checkpoints/sft_qwen3_v2/final \
    --output results/sft_qwen3_v2/scores.json --tag sft
for stage in setup probe speed train score; do bash scripts/run_grpo.sh $stage; done   # GRPO
```

Open `colab_qwen3_fino1.ipynb` for the full step-by-step notebook.

### Labels v3

```bash
python scripts/01b_labels_v3.py                                   # after 01_data_pipeline.py
python scripts/rescore.py results/<run>/<file>.jsonl --labels data/test_labels_v3.json
```

v2 still had three kinds of bad label: questions that ask for several numbers, the wrong
sign (a 5% fall labelled both "5" and "-5"), and an input or a name read as the answer (500
from "S&P 500"). For train, val and RL, `label_rules.py` fixes the sign and drops the rest.
All 412 test questions stay: 27 labels were corrected by hand and 34 questions are marked as
having no single clear answer, so report scores on all 412 and on the 378 clear ones.

The labels are checked against the reasoning in FinCoT, not against the filings, so a
mistake inside that reasoning is not found.

### Local (baseline eval — no GPU needed)

```bash
# Install
pip install datasets openai wandb tqdm python-dotenv

# Set OpenRouter key
export OPENROUTER_API_KEY=sk-or-...

# Make the v2 data from the v1 files (or leave out --from-v1 to download FinCoT)
python scripts/01_data_pipeline.py --from-v1
python -m unittest discover tests

# Qwen3-8B via OpenRouter. A quick look only: not comparable with GPU scores.
python scripts/00_eval_qwen3_local.py

# Quick sanity check (10 examples)
python scripts/00_eval_qwen3_local.py --limit 10
```

---

## What Changed from Project 1

| | Project 1 (Qwen2.5-7B) | Project 2 (Qwen3-8B) |
|---|---|---|
| Learning rate | 5e-6 | 2e-5 |
| max_seq_length | 2048 | 4096 (4-bit loading) |
| Packing | True | False |
| Loss | Full sequence | Reasoning and answer only (v2) |

---

## Phase Gate Criteria

| Phase | Gate | Action if missed |
|---|---|---|
| Data | Tests pass; hand-check about 100 labels | Fix `labels.py` |
| SFT | 95% interval is fully above the baseline's | Read the wrong answers in `samples.jsonl` |
| GRPO | Higher than SFT on the same test set | Check reward and KL in W&B |

---

## Key Design Decisions

| Decision | Choice | Why |
|---|---|---|
| Base model | Qwen3-8B | Native thinking mode, and the paper's base model |
| RL algorithm | GRPO | Financial answers are verifiable — no preference pairs needed (Fin-o1 / Fin-R1) |
| SFT before GRPO | Yes | GRPO-only without SFT warmup is significantly worse (Fin-R1 ablation) |
| RL data | Solvable questions only | `filter_solvable()` keeps examples where SFT model gets ≥1/8 correct — matches Fin-R1 |
| CoT data | `TheFinAI/FinCoT` (existing traces) | No API calls needed; reasoning is already written |
| Difficulty filter | Heuristic rules | Removes trivially easy examples |

---

