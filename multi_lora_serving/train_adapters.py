"""Train one rank-16 LoRA adapter per task. Usage: python train_adapters.py --out /content/adapters"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from tasks import MODEL, TASKS, build_prompt, load_task

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(tok, row, end):
    """The loss covers only the label and the end-of-turn token."""
    prompt = tok(build_prompt(tok, row["user"]), add_special_tokens=False)["input_ids"]
    answer = tok(row["label"] + end, add_special_tokens=False)["input_ids"]
    return prompt + answer, [-100] * len(prompt) + answer


def batches(rows, size, seed):
    """Group similar lengths to waste less padding, then shuffle the batches."""
    rows = sorted(rows, key=lambda r: len(r[0]))
    groups = [rows[i:i + size] for i in range(0, len(rows), size)]
    random.Random(seed).shuffle(groups)
    return groups


def collate(group, pad, device):
    """Pad on the left, so every answer sits at the end and only those logits are needed."""
    width = max(len(ids) for ids, _ in group)
    ids = torch.tensor([[pad] * (width - len(i)) + i for i, _ in group], device=device)
    labels = torch.tensor([[-100] * (width - len(l)) + l for _, l in group], device=device)
    mask = torch.tensor([[0] * (width - len(i)) + [1] * len(i) for i, _ in group], device=device)
    return ids, mask, labels


def answer_loss(model, ids, mask, labels):
    """Same loss as the full version, without vocabulary-sized logits for every prompt token."""
    keep = int((labels != -100).sum(1).max()) + 1
    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=keep).logits[:, :-1].float()
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels[:, 1 - keep:].flatten())


def train(model, tok, rows, out, epochs=1, size=16, lr=2e-4, end="<|im_end|>"):
    data = [encode(tok, r, end) for r in rows]
    device = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    plan = [g for e in range(epochs) for g in batches(data, size, e)]
    warm = max(1, len(plan) // 20)
    model.train()
    start, losses = time.time(), []
    for step, group in enumerate(plan):
        scale = min((step + 1) / warm, 0.5 * (1 + math.cos(math.pi * step / len(plan))))
        for g in opt.param_groups:
            g["lr"] = lr * scale
        ids, mask, labels = collate(group, tok.pad_token_id, device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            loss = answer_loss(model, ids, mask, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())
        if step % 25 == 0 or step == len(plan) - 1:
            print(f"  step {step + 1}/{len(plan)} loss {sum(losses[-25:]) / len(losses[-25:]):.3f} "
                  f"{(time.time() - start) / (step + 1):.2f}s/step", flush=True)
    model.save_pretrained(out)
    return losses


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/adapters")
    ap.add_argument("--rank", type=int, default=16)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL)
    for i, name in enumerate(TASKS):
        out = Path(args.out) / name
        train_rows, test_rows = load_task(name)
        out.parent.mkdir(parents=True, exist_ok=True)
        (out.parent / f"{name}_test.json").write_text(json.dumps(test_rows))
        if (out / "adapter_config.json").exists():
            print(f"[{name}] already trained")
            continue
        print(f"[{name}] {len(train_rows)} train, {len(test_rows)} test", flush=True)
        torch.manual_seed(i)
        base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.config.use_cache = False
        model = get_peft_model(base, LoraConfig(r=args.rank, lora_alpha=args.rank, target_modules=TARGETS,
                                                task_type="CAUSAL_LM"))
        train(model, tok, train_rows, out)
        del model, base
        torch.cuda.empty_cache()
    print("FINISHED adapters")
