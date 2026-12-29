"""
Serve many LoRA adapters on one base model with vLLM and measure it.

  python bench.py accuracy   each adapter alone against all of them mixed in one batch
  python bench.py scale      throughput against adapters in use and GPU adapter slots
  python bench.py latency    Poisson arrivals, a few popular adapters and many rare ones

The "adapters" past the first three are copies of the trained ones under other names. vLLM loads
and schedules each copy separately, so speed and memory are real, and we still know the right answer.
"""
import argparse
import asyncio
import json
import os
import random
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

import aiohttp

from tasks import MODEL, TASKS, build_prompt, is_correct

URL = "http://127.0.0.1:8000"
NAMES = list(TASKS)


def adapter_name(i):
    return f"{NAMES[i % len(NAMES)]}-{i}"


def popularity(n, alpha):
    """Share of requests per adapter. alpha 0 is even; 1 is the skew S-LoRA uses (power law)."""
    w = [(i + 1) ** -alpha for i in range(n)]
    return [x / sum(w) for x in w]


def pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


class Server:
    """One vLLM server. slots = adapters that fit on the GPU at once; the rest wait in CPU memory."""

    def __init__(self, vllm, adapters, slots, n, log):
        cmd = [vllm, "serve", MODEL, "--dtype", "bfloat16", "--max-model-len", "2048", "--port", "8000",
               "--gpu-memory-utilization", "0.9", "--max-num-seqs", "128", "--no-enable-prefix-caching"]
        if slots:
            cmd += ["--enable-lora", "--max-loras", str(slots), "--max-lora-rank", "16",
                    "--max-cpu-loras", str(max(n, slots)), "--lora-modules"]
            cmd += [f"{adapter_name(i)}={adapters}/{NAMES[i % len(NAMES)]}" for i in range(n)]
        self.cmd, self.log = cmd, Path(log)

    def __enter__(self):
        start = time.time()
        self.proc = subprocess.Popen(self.cmd, stdout=self.log.open("w"), stderr=subprocess.STDOUT,
                                     start_new_session=True)
        while True:
            if self.proc.poll() is not None or time.time() - start > 1200:
                self.__exit__()
                raise RuntimeError("server did not start:\n" + self.log.read_text()[-3000:])
            try:
                urllib.request.urlopen(URL + "/health", timeout=2)
                break
            except OSError:
                time.sleep(2)
        text = self.log.read_text()
        found = re.search(r"GPU KV cache size: ([\d,]+) tokens", text)
        self.info = {"start_s": round(time.time() - start),
                     "kv_cache_tokens": int(found.group(1).replace(",", "")) if found else None}
        return self

    def __exit__(self, *_):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        time.sleep(5)


async def send(session, model, prompt, max_tokens, ignore_eos):
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "ignore_eos": ignore_eos, "stream_options": {"include_usage": True}}
    start, first, text, tokens = time.perf_counter(), None, "", 0
    async with session.post(URL + "/v1/completions", json=body) as r:
        if r.status != 200:
            raise RuntimeError(f"{r.status}: {(await r.text())[:500]}")
        async for line in r.content:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("choices"):
                first = first or time.perf_counter()
                text += chunk["choices"][0]["text"]
            tokens = (chunk.get("usage") or {}).get("completion_tokens", tokens)
    end = time.perf_counter()
    return {"text": text, "tokens": tokens, "ttft": (first or end) - start, "latency": end - start}


async def run(requests, rate=None, max_tokens=128, ignore_eos=True, seed=0):
    """requests: [(model, prompt)]. rate None sends everything at once, else Poisson arrivals per second."""
    rng, at, delays = random.Random(seed), 0.0, []
    for _ in requests:
        delays.append(at)
        at += rng.expovariate(rate) if rate else 0
    timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=timeout) as s:
        async def one(delay, model, prompt):
            await asyncio.sleep(delay)
            return await send(s, model, prompt, max_tokens, ignore_eos)
        start = time.perf_counter()
        out = await asyncio.gather(*(one(d, m, p) for d, (m, p) in zip(delays, requests)))
        wall = time.perf_counter() - start
    return out, {"requests": len(out), "wall_s": round(wall, 2),
                 "output_tok_s": round(sum(r["tokens"] for r in out) / wall, 1),
                 "req_s": round(len(out) / wall, 2),
                 "ttft_p50": round(pct([r["ttft"] for r in out], .5), 3),
                 "ttft_p95": round(pct([r["ttft"] for r in out], .95), 3),
                 "latency_p50": round(pct([r["latency"] for r in out], .5), 3),
                 "latency_p95": round(pct([r["latency"] for r in out], .95), 3)}


def workload(tests, prompts, n_requests, n_adapters, alpha=0.0, seed=0):
    """Pick an adapter per request, then a question from that adapter's own task."""
    rng = random.Random(seed)
    if alpha:
        ids = rng.choices(range(n_adapters), popularity(n_adapters, alpha), k=n_requests)
    else:
        ids = [i % n_adapters for i in range(n_requests)]
        rng.shuffle(ids)
    picks = [(i, NAMES[i % len(NAMES)], rng.randrange(len(tests[NAMES[0]]))) for i in ids]
    return [(adapter_name(i), prompts[t][q]) for i, t, q in picks], [tests[t][q]["label"] for _, t, q in picks]


def speed_workload(prompts, n_requests, n_adapters, alpha=0.0, seed=0):
    """The same questions in the same order whatever n_adapters is; only the adapter names change.

    The three tasks have prompts of very different lengths, so tying question to adapter (as
    workload() does, for accuracy) would change the prompt mix along with the adapter count.
    """
    rng = random.Random(seed)
    asked = [rng.choice(prompts[NAMES[k % len(NAMES)]]) for k in range(n_requests)]
    rng.shuffle(asked)
    rng = random.Random(seed + 1)
    if alpha:
        ids = rng.choices(range(n_adapters), popularity(n_adapters, alpha), k=n_requests)
    else:
        ids = [i % n_adapters for i in range(n_requests)]
        rng.shuffle(ids)
    return [(adapter_name(i), p) for i, p in zip(ids, asked)]


def accuracy_of(out, labels):
    return round(sum(is_correct(r["text"], l) for r, l in zip(out, labels)) / len(labels), 4)


def save(args, name, record):
    path = Path(args.results) / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")
    print("RESULT", name, json.dumps(record), flush=True)


def accuracy(args, tests, prompts):
    short = dict(max_tokens=24, ignore_eos=False)
    with Server(args.vllm, args.adapters, 8, 3, "/tmp/vllm_accuracy.log") as s:
        alone = {}
        for i, t in enumerate(NAMES):
            labels = [r["label"] for r in tests[t]]
            base, _ = asyncio.run(run([(MODEL, p) for p in prompts[t]], **short))
            alone[t], _ = asyncio.run(run([(adapter_name(i), p) for p in prompts[t]], **short))
            save(args, "accuracy", {"task": t, "n": len(labels), "base": accuracy_of(base, labels),
                                    "adapter": accuracy_of(alone[t], labels)})
        mixed = [(i, t, q) for i, t in enumerate(NAMES) for q in range(len(prompts[t]))]
        random.Random(0).shuffle(mixed)
        out, _ = asyncio.run(run([(adapter_name(i), prompts[t][q]) for i, t, q in mixed], **short))
        for t in NAMES:
            got = [(o, q) for o, (_, tt, q) in zip(out, mixed) if tt == t]
            save(args, "accuracy", {"task": t, "mixed_batch":
                                    accuracy_of([o for o, _ in got], [tests[t][q]["label"] for _, q in got]),
                                    "same_text_as_alone":
                                    round(sum(o["text"] == alone[t][q]["text"] for o, q in got) / len(got), 4)})


def scale(args, tests, prompts):
    for slots in args.slots:
        most = max(args.counts) if slots else 0
        with Server(args.vllm, args.adapters, slots, most, f"/tmp/vllm_slots{slots}.log") as s:
            for n in (args.counts if slots else [0]):
                if slots == 1 and n > 32:
                    continue   # one slot is already the worst case at 32 adapters
                reqs = speed_workload(prompts, args.requests, n or 1)
                if not n:
                    reqs = [(MODEL, p) for _, p in reqs]
                asyncio.run(run(reqs[:64], max_tokens=16))   # warm up
                _, m = asyncio.run(run(reqs))
                save(args, "scale", {"slots": slots, "adapters": n, **m, **s.info})
            if slots and slots >= 32:   # right adapter for every request, with many in use?
                reqs, labels = workload(tests, prompts, 1500, most, seed=1)
                out, _ = asyncio.run(run(reqs, max_tokens=24, ignore_eos=False))
                save(args, "scale_accuracy", {"slots": slots, "adapters": most, "n": len(labels),
                                              "accuracy": accuracy_of(out, labels)})


def latency(args, tests, prompts):
    n = max(args.counts)
    with Server(args.vllm, args.adapters, args.latency_slots, n, "/tmp/vllm_latency.log") as s:
        for rate in args.rates:
            for count in (1, n):
                reqs = speed_workload(prompts, max(100, int(rate * 60)), count, alpha=1.0)
                asyncio.run(run(reqs[:32], max_tokens=16))
                _, m = asyncio.run(run(reqs, rate=rate))
                save(args, "latency", {"slots": args.latency_slots, "adapters": count, "rate": rate, **m, **s.info})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["accuracy", "scale", "latency"])
    ap.add_argument("--vllm", default="/content/vllm/bin/vllm")
    ap.add_argument("--adapters", default="/content/adapters")
    ap.add_argument("--results", default="/content/results_multi_lora")
    ap.add_argument("--slots", type=int, nargs="+", default=[0, 1, 8, 32, 64])
    ap.add_argument("--counts", type=int, nargs="+", default=[1, 8, 32, 128, 256])
    ap.add_argument("--requests", type=int, default=512)
    ap.add_argument("--latency_slots", type=int, default=32)
    ap.add_argument("--rates", type=float, nargs="+", default=[2, 4, 6])
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    tests = {t: json.loads((Path(args.adapters) / f"{t}_test.json").read_text()) for t in NAMES}
    prompts = {t: [build_prompt(tok, r["user"]) for r in rows] for t, rows in tests.items()}
    {"accuracy": accuracy, "scale": scale, "latency": latency}[args.what](args, tests, prompts)
    print("FINISHED", args.what)
