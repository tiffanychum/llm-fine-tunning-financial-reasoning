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
