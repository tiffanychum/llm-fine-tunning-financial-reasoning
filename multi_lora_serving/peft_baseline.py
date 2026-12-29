"""The simple way: Hugging Face PEFT, one adapter at a time, same requests as `bench.py scale`."""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench import NAMES, adapter_name, save, speed_workload
from tasks import MODEL, build_prompt

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", default="/content/adapters")
    ap.add_argument("--results", default="/content/results_multi_lora")
    ap.add_argument("--counts", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--requests", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    tests = {t: json.loads((Path(args.adapters) / f"{t}_test.json").read_text()) for t in NAMES}
    prompts = {t: [build_prompt(tok, r["user"]) for r in rows] for t, rows in tests.items()}
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, f"{args.adapters}/{NAMES[0]}", adapter_name=adapter_name(0))
    for i in range(1, max(args.counts)):
        model.load_adapter(f"{args.adapters}/{NAMES[i % len(NAMES)]}", adapter_name=adapter_name(i))
    model.eval()
    for n in args.counts:
        reqs = speed_workload(prompts, args.requests, n)
        groups = defaultdict(list)
        for name, p in reqs:
            groups[name].append(p)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for name, ps in groups.items():
            model.set_adapter(name)
            for i in range(0, len(ps), args.batch):
                x = tok(ps[i:i + args.batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                with torch.no_grad():
                    model.generate(**x, max_new_tokens=128, min_new_tokens=128, do_sample=False,
                                   pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
        save(args, "peft", {"adapters": n, "requests": len(reqs), "wall_s": round(wall, 2),
                            "output_tok_s": round(128 * len(reqs) / wall, 1)})
    print("FINISHED peft")
