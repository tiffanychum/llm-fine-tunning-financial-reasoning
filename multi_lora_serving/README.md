# Serving many LoRA adapters on one model

A bank could give each team its own fine-tuned model. Full copies of an 8 GB model fill a GPU after
two teams. LoRA adapters are small, so one base model can serve many teams at once, which is the idea
behind [S-LoRA](https://arxiv.org/abs/2311.03285). This project uses vLLM's built-in multi-LoRA support
for the same idea. It does not run the S-LoRA code itself.

1. `train_adapters.py` trains three rank-16 adapters on Qwen3-4B: customer intent (Banking77),
   news sentiment and news topic.
2. `bench.py accuracy` compares the base model, each adapter alone, and all adapters mixed in one batch.
3. `bench.py scale` measures throughput with 1 to 256 adapters and different numbers of GPU adapter slots.
4. `bench.py latency` sends Poisson arrivals where a few adapters are popular (power law).
5. `peft_baseline.py` serves the same requests one adapter at a time with Hugging Face PEFT.

Adapters beyond the three trained ones are copies under new names. vLLM loads each one separately, so
speed and memory are real, but they are not 256 different fine-tunes. Prefix caching is off, because
the cache is kept per adapter and would mix two effects.

Run `run.ipynb` on a Colab L4.

## Results (one Colab L4, 29 December 2026)

Qwen3-4B in bf16, vLLM 0.36.0, rank-16 adapters. Raw numbers: `results/l4_2026-12-29.jsonl`.
Each speed setting was run once, so treat small differences as noise.

**Accuracy, 500 test questions per task**

| Task | Base model | Adapter alone | All three in one batch |
|---|---|---|---|
| Customer intent (77 labels) | 57.0% | 88.4% | 88.6% |
| News sentiment | 79.6% | 87.4% | 87.8% |
| News topic | 44.6% | 85.2% | 85.4% |

Mixing the adapters in one batch gave exactly the same text for at least 99.2% of answers. With 256 adapters in
use, accuracy over 1,500 questions was 87.5% (32 slots) and 87.7% (64 slots).

**Throughput, output tokens per second, 512 requests sent at once**

![Throughput against number of adapters](results/throughput.png)

| GPU slots | 1 adapter | 8 | 32 | 128 | 256 | KV cache (tokens) |
|---|---|---|---|---|---|---|
| no LoRA | 1,320 | | | | | 81,920 |
| 1 | 1,214 | 908 | 365 | | | 78,336 |
| 8 | 1,188 | 1,119 | 1,107 | 530 | 322 | 75,264 |
| 32 | 1,148 | 1,088 | 918 | 902 | 635 | 63,488 |
| 64 | 1,095 | 1,042 | 887 | 680 | 723 | 49,152 |

More slots help once many adapters are in use, but 64 slots cost 40% of the KV cache.

**Response time, Poisson arrivals, a few popular adapters, 32 slots, 128 output tokens**

| Requests per second | Adapters | Median time | 95th percentile time | 95th percentile wait for first token |
|---|---|---|---|---|
| 2 | 1 | 5.3 s | 5.7 s | 0.24 s |
| 2 | 256 | 6.3 s | 6.9 s | 0.24 s |
| 4 | 1 | 6.6 s | 7.7 s | 0.30 s |
| 4 | 256 | 10.5 s | 12.4 s | 1.06 s |
| 6 | 1 | 8.4 s | 9.1 s | 0.36 s |
| 6 | 256 | 13.7 s | 27.7 s | 15.8 s |

**One adapter at a time with Hugging Face PEFT, 128 requests**

200 tokens per second with 1 adapter, 120 with 8 and 35 with 32. PEFT is already slower with one
adapter because `generate` has no continuous batching, so compare the drop (83% from 1 to 32 adapters,
against 20% for vLLM with 32 slots), not the raw speeds.
