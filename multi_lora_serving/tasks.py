"""Three small bank tasks, one LoRA adapter each. Training and serving share these prompts."""
import random

MODEL = "Qwen/Qwen3-4B"
SENTIMENT = ["Bearish", "Bullish", "Neutral"]
TOPIC = ["Analyst Update", "Fed | Central Banks", "Company | Product News", "Treasuries | Corporate Debt",
         "Dividend", "Earnings", "Energy | Oil", "Financials", "Currencies", "General News | Opinion",
         "Gold | Metals | Materials", "IPO", "Legal | Regulation", "M&A | Investments", "Macro", "Markets",
         "Politics", "Personnel Change", "Stock Commentary", "Stock Movement"]
# name: (dataset, test split, label names or None to read them from the data, training examples, instruction)
TASKS = {
    "intent":    ("mteb/banking77", "test", None, 4000, "Classify the bank customer's message by intent."),
    "sentiment": ("zeroshot/twitter-financial-news-sentiment", "validation", SENTIMENT, 3000,
                  "Classify the sentiment of this financial news post."),
    "topic":     ("zeroshot/twitter-financial-news-topic", "validation", TOPIC, 3000,
                  "Classify the topic of this financial news post."),
}


def load_task(name, n_test=500, seed=0, load=None):
    """Returns (train, test) lists of {"user", "label"}. Test texts never appear in training."""
    if load is None:
        from datasets import load_dataset as load
    path, test_split, labels, n_train, instruction = TASKS[name]
    data = load(path)
    label = (lambda r: labels[int(r["label"])]) if labels else (lambda r: r["label_text"])
    names = labels or sorted({label(r) for r in data["train"]})

    def rows(split, n, skip=frozenset()):
        out, seen = [], set(skip)
        for r in data[split]:
            key = " ".join(r["text"].lower().split())
            if key not in seen:
                seen.add(key)
                out.append({"key": key, "label": label(r), "user":
                            f"{instruction}\nReply with exactly one label from this list:\n"
                            + "\n".join(names) + f"\n\nText: {r['text']}"})
        random.Random(seed).shuffle(out)
        return out[:n]

    test = rows(test_split, n_test)
    return rows("train", n_train, {r["key"] for r in test}), test


def build_prompt(tokenizer, user):
    return tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)


def is_correct(text, label):
    """The first line must be the label. Capitals and surrounding spaces don't matter."""
    lines = text.strip().splitlines()
    return bool(lines) and lines[0].strip().lower() == label.lower()
