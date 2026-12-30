"""
Generates answers with vLLM and scores them. Used to make training data from the model's
own answers, and to score several models in one engine.

    # own answers: 2 attempts per question, then 4 more where not both were right
    python scripts/04_generate.py --data data/processed/sft_train_v3.jsonl --out own.jsonl --own

    # GRPO: which questions does the model get right only sometimes?
    python scripts/04_generate.py --probe --minutes 35 --data data/processed/rl_raw_v3.jsonl \\
        --data data/processed/sft_train_v3.jsonl --out probe.jsonl

    # scoring: greedy, one answer per question, for the base model and each adapter
    python scripts/04_generate.py --data data/processed/sft_val_v3.jsonl --out val.jsonl \\
        --adapter epoch1=checkpoints/x/checkpoint-190 --adapter epoch2=checkpoints/x/checkpoint-380

Answers are appended to --out after each chunk and copied to --backup, so a stopped run
goes on where it left off. The prompt, token limit and scorer are those of 00_eval_qwen3.py.
"""

import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from utils import build_messages, score_completion

FIRST, MORE = 2, 4      # attempts for every question; extra attempts for the harder ones


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")] if Path(path).exists() else []


def needs_more(rows: list[dict]) -> set[str]:
    """Questions where the first attempts were not all right."""
    right = defaultdict(list)
    for r in rows:
        if r["attempt"] < FIRST:
            right[r["id"]].append(r["correct"])
    return {i for i, c in right.items() if not all(c)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, action="append", help="can be given more than once")
    p.add_argument("--out", required=True)
    p.add_argument("--backup", help="folder to copy --out to after each chunk")
    p.add_argument("--model", default="unsloth/Qwen3-8B")
    p.add_argument("--adapter", action="append", default=[], help="name=path")
    p.add_argument("--own", action="store_true", help="Qwen's recommended sampling")
    p.add_argument("--probe", action="store_true", help="the sampling that GRPO uses")
    p.add_argument("--minutes", type=float, help="stop the first attempts after this long")
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--chunk", type=int, default=400)
    p.add_argument("--limit", type=int)
    args = p.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    adapters = dict(a.split("=", 1) for a in args.adapter)
    questions = [q for path in args.data for q in read_jsonl(path)][:args.limit]
    several = args.own or args.probe
    sampling = {"temperature": 1.0, "min_p": 0.1} if args.probe else {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    lora = {"enable_lora": True, "max_lora_rank": 16, "max_loras": max(1, len(adapters))} if adapters else {}
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.93,
              enable_prefix_caching=True, seed=0, **lora)
    tok = llm.get_tokenizer()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def run(name: str, todo: list[dict], attempts: range, minutes: float | None = None) -> None:
        """One answer per question and attempt. Skips what is already in the file."""
        have = {(r["model"], r["id"], r["attempt"]) for r in read_jsonl(out)}
        jobs = [(q, a) for q in todo for a in attempts if (name, q["id"], a) not in have]
        request = LoRARequest(name, 1 + list(adapters).index(name), adapters[name]) if name in adapters else None
        start, written, right = time.time(), 0, 0
        for i in range(0, len(jobs), args.chunk):
            part = jobs[i:i + args.chunk]
            prompts = [tok.apply_chat_template(build_messages(q), tokenize=False, add_generation_prompt=True,
                                               enable_thinking=True) for q, _ in part]
            # greedy for scoring
            params = [SamplingParams(**sampling, seed=1000 + a, max_tokens=args.max_new_tokens) if several else
                      SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens) for _, a in part]
            results = llm.generate(prompts, params, lora_request=request, use_tqdm=False)
            with open(out, "a", encoding="utf-8") as f:
                for (q, a), res in zip(part, results):
                    text = res.outputs[0].text
                    row = {"model": name, "id": q["id"], "attempt": a, "answer": q["answer"],
                           "clear": q.get("clear", True), "completion": text,
                           "finished": res.outputs[0].finish_reason == "stop",
                           "prompt_tokens": len(res.prompt_token_ids),
                           "new_tokens": len(res.outputs[0].token_ids), **score_completion(text, q["answer"])}
                    f.write(json.dumps(row) + "\n")
                    written += row["new_tokens"]
                    right += row["correct"]
            if args.backup:
                Path(args.backup).mkdir(parents=True, exist_ok=True)
                shutil.copy(out, args.backup)
            done, took = i + len(part), time.time() - start
            print(f"[{name}] {done}/{len(jobs)} answers, {right / done:.1%} right, {written / took:.0f} tokens/s, "
                  f"{took / 60:.1f} min, about {took / done * (len(jobs) - done) / 60:.0f} min left", flush=True)
            if minutes and took / 60 > minutes and done < len(jobs):
                print(f"Stopped after {minutes} min", flush=True)
                return

    if several:
        run("base", questions, range(FIRST), args.minutes)
        hard = needs_more(read_jsonl(out))
        print(f"{len(hard)} of {len(questions)} questions get {MORE} more attempts", flush=True)
        run("base", [q for q in questions if q["id"] in hard], range(FIRST, FIRST + MORE))
    else:
        for name in ["base", *adapters]:
            run(name, questions, range(1))
    print("GENERATED", out, flush=True)


if __name__ == "__main__":
    main()
