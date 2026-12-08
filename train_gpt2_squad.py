"""
train_gpt2_squad.py
-------------------
Assignment 5, step 1: rebuild the Module 9 class-activity model.

Module 9 (Practical 2, Part A) fully fine-tunes GPT-2 (124M) on SQuAD question
answering, using the template

    Context: <paragraph>
    Question: <question>
    Answer: <answer><end-of-text>

This script reproduces that run (same data, template, hyper-parameters and
metrics) and saves the model to checkpoints/gpt2-squad, which
train_rl_format.py then post-trains with reinforcement learning.

Usage:
    uv run python train_gpt2_squad.py            # full run: 4000 train / 200 eval questions
    uv run python train_gpt2_squad.py --quick    # tiny smoke test (200 / 40)
"""

import argparse
import json
import math
import os
import re
import string
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

MODEL_ID = "openai-community/gpt2"
DEVICE = (
    torch.device("cuda") if torch.cuda.is_available()
    else torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cpu")
)


def free_cache():
    """Release cached GPU memory on Apple silicon (keeps memory flat during training)."""
    if DEVICE.type == "mps":
        torch.mps.empty_cache()


# ---------------------------------------------------------------------------
# Data (Module 9: build_prompt / encode_example / make_collate)
# ---------------------------------------------------------------------------
def build_prompt(context, question):
    return f"Context: {context}\nQuestion: {question}\nAnswer:"


def encode_example(tokenizer, context, question, answer, max_len):
    """Prompt + answer token ids; labels are -100 on the prompt so only the answer is learned."""
    prompt_ids = tokenizer(build_prompt(context, question), add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(" " + answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    if len(prompt_ids) + len(answer_ids) > max_len:
        return None  # too long: skip
    return {"input_ids": prompt_ids + answer_ids, "labels": [-100] * len(prompt_ids) + answer_ids}


def make_collate(pad_id, multiple=64):
    """Pad a batch on the right; padding gets label -100 and attention mask 0.

    Lengths are rounded up to a multiple of 64: on Apple-silicon GPUs (MPS) every new
    tensor shape keeps extra cached memory, and with free lengths it grows past the limit.
    """
    def collate(batch):
        length = max(len(ex["input_ids"]) for ex in batch)
        length = -(-length // multiple) * multiple
        input_ids = torch.full((len(batch), length), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), length), -100, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), length), dtype=torch.long)
        for i, ex in enumerate(batch):
            n = len(ex["input_ids"])
            input_ids[i, :n] = torch.tensor(ex["input_ids"])
            labels[i, :n] = torch.tensor(ex["labels"])
            attention_mask[i, :n] = 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}
    return collate


# ---------------------------------------------------------------------------
# Training (Module 9: train_causal_lm, full fine-tuning in float32)
# ---------------------------------------------------------------------------
def train_causal_lm(model, train_data, collate, lr, epochs, batch_size, grad_accum=1):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=collate)
    total_steps = epochs * math.ceil(len(loader) / grad_accum)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.05 * total_steps), total_steps)

    model.train()
    losses = []
    for epoch in range(epochs):
        progress = tqdm(loader, desc=f"GPT-2 full FT (epoch {epoch + 1}/{epochs})")
        for i, batch in enumerate(progress):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            loss = model(**batch).loss / grad_accum
            loss.backward()
            if (i + 1) % grad_accum == 0 or (i + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                free_cache()
            losses.append(loss.item() * grad_accum)
            if i % 20 == 0:
                progress.set_postfix(loss=f"{np.mean(losses[-20:]):.3f}")
    model.eval()
    return losses


# ---------------------------------------------------------------------------
# Evaluation (Module 9: answer perplexity, greedy answers, SQuAD EM / F1)
# ---------------------------------------------------------------------------
@torch.no_grad()
def answer_perplexity(model, eval_data, collate, batch_size=8):
    """exp(mean negative log-likelihood) over the reference answer tokens only."""
    model.eval()
    total_nll, total_tokens = 0.0, 0
    for batch in DataLoader(eval_data, batch_size=batch_size, collate_fn=collate):
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        logits, targets = logits[:, :-1].float(), batch["labels"][:, 1:]
        total_nll += F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                                     ignore_index=-100, reduction="sum").item()
        total_tokens += (targets != -100).sum().item()
        free_cache()
    return math.exp(total_nll / total_tokens)


@torch.no_grad()
def generate_answers(model, tokenizer, examples, max_new_tokens, batch_size=8):
    """Greedy answers for a list of {context, question} dicts (first line only)."""
    model.eval()
    answers = []
    for start in range(0, len(examples), batch_size):
        prompts = [build_prompt(e["context"], e["question"]) for e in examples[start:start + batch_size]]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                             pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        for row in out[:, enc["input_ids"].shape[1]:]:
            answers.append(tokenizer.decode(row, skip_special_tokens=True).strip().split("\n")[0].strip())
        free_cache()
    return answers


def _normalize(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _f1(prediction, reference):
    pred, ref = _normalize(prediction).split(), _normalize(reference).split()
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def squad_scores(predictions, examples):
    """Official SQuAD exact match and F1 (best over the reference answers), in %."""
    em = [max(float(_normalize(p) == _normalize(r)) for r in e["answers"]) for p, e in zip(predictions, examples)]
    f1 = [max(_f1(p, r) for r in e["answers"]) for p, e in zip(predictions, examples)]
    return float(100 * np.mean(em)), float(100 * np.mean(f1))


def evaluate(model, tokenizer, eval_examples, eval_data, collate, max_new_tokens):
    ppl = answer_perplexity(model, eval_data, collate)
    preds = generate_answers(model, tokenizer, eval_examples, max_new_tokens)
    em, f1 = squad_scores(preds, eval_examples)
    return {"answer_perplexity": round(ppl, 2), "exact_match": round(em, 1), "f1": round(f1, 1)}, preds


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Module 9 Part A: full fine-tuning of GPT-2 on SQuAD")
    parser.add_argument("--quick", action="store_true", help="tiny subsets for a fast end-to-end check")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1, help="effective batch = batch-size x grad-accum")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-len", type=int, default=384)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--out-dir", default="checkpoints/gpt2-squad")
    parser.add_argument("--metrics", default="results/gpt2_squad_metrics.json")
    args = parser.parse_args()

    n_train, n_eval = (200, 40) if args.quick else (4000, 200)
    torch.manual_seed(42)
    np.random.seed(42)
    print(f"Device: {DEVICE} | train {n_train} | eval {n_eval} | epochs {args.epochs}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token   # GPT-2 has no pad token
    tokenizer.padding_side = "left"             # generate right after the prompt

    squad = load_dataset("rajpurkar/squad")
    train_raw = squad["train"].shuffle(seed=42).select(range(n_train))
    eval_raw = squad["validation"].shuffle(seed=42).select(range(2 * n_eval))

    train_data = [ex for row in train_raw
                  if (ex := encode_example(tokenizer, row["context"], row["question"],
                                           row["answers"]["text"][0], args.max_len)) is not None]
    eval_examples = []
    for row in eval_raw:
        if encode_example(tokenizer, row["context"], row["question"], row["answers"]["text"][0],
                          args.max_len) is not None:
            eval_examples.append({"context": row["context"], "question": row["question"],
                                  "answers": list(row["answers"]["text"])})
        if len(eval_examples) == n_eval:
            break
    eval_data = [encode_example(tokenizer, e["context"], e["question"], e["answers"][0], args.max_len)
                 for e in eval_examples]
    collate = make_collate(tokenizer.pad_token_id)
    print(f"Training examples: {len(train_data)} (of {n_train}) | evaluation questions: {len(eval_examples)}")

    # Base GPT-2 before fine-tuning
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(DEVICE)
    base_metrics, base_preds = evaluate(base, tokenizer, eval_examples, eval_data, collate, args.max_new_tokens)
    del base
    free_cache()
    print(f"Base GPT-2:       {base_metrics}")

    # Full fine-tuning
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(DEVICE)
    losses = train_causal_lm(model, train_data, collate, args.lr, args.epochs, args.batch_size, args.grad_accum)
    ft_metrics, ft_preds = evaluate(model, tokenizer, eval_examples, eval_data, collate, args.max_new_tokens)
    print(f"Fine-tuned GPT-2: {ft_metrics}")

    for e, b, f in list(zip(eval_examples, base_preds, ft_preds))[:3]:
        print(f"\nQ: {e['question']}\n   gold:       {e['answers'][0]!r}\n   base:       {b!r}\n   fine-tuned: {f!r}")

    # Save the model + tokenizer (about 500 MB; not committed to git)
    os.makedirs(args.out_dir, exist_ok=True)
    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print(f"\nSaved the fine-tuned model to {args.out_dir}/")

    os.makedirs(os.path.dirname(args.metrics), exist_ok=True)
    with open(args.metrics, "w") as f:
        json.dump({"model": MODEL_ID, "n_train": len(train_data), "n_eval": len(eval_examples),
                   "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size * args.grad_accum,
                   "base": base_metrics, "fine_tuned": ft_metrics,
                   "final_train_loss": round(float(np.mean(losses[-20:])), 4)}, f, indent=2)
    print(f"Saved metrics to {args.metrics}")


if __name__ == "__main__":
    main()
