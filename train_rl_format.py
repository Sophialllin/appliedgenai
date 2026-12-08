"""
train_rl_format.py
------------------
Assignment 5, step 2: post-train the Module 9 model with reinforcement learning
so that every answer has this format:

    That is a great question! <answer>. Let me know if you have any other questions.

Algorithm: REINFORCE, the policy-gradient method from the Module 11 code
(Policy.train_one_epoch / compute_loss):

    loss = -(log pi(response | prompt) * weight).mean()

The policy is the GPT-2 model fine-tuned on SQuAD in Module 9 (checkpoints/gpt2-squad,
made by train_gpt2_squad.py). One episode = one SQuAD question; the action sequence is
the generated answer; the reward is computed when the answer is finished, like
shaped_reward() in Module 11. Two additions keep the method practical:

1. Baseline. The weight of an episode is its reward minus the batch mean reward
   (an advantage), which lowers the variance of the gradient.

2. Guided exploration. The Module 9 model almost never says the target phrases by
   itself (we measured P(" That" as first token) ~ 5e-6, P(whole opening) ~ 1e-18),
   so pure on-policy sampling would never see a positive example. Early in training
   a share of the episodes get the opening phrase put in front of the model's own
   answer and/or the first j tokens of the closing phrase after it (the model writes
   the rest). The share of guided episodes drops linearly to 0, so the last part of
   training is ordinary on-policy REINFORCE. Evaluation never uses guidance.

Usage:
    uv run python train_rl_format.py              # about 10-15 min on an Apple-silicon Mac
    uv run python train_rl_format.py --steps 20   # quick check
"""

import argparse
import json
import os
import random
import re
import string
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

PREFIX = "That is a great question!"
SUFFIX = "Let me know if you have any other questions."

DEVICE = (
    torch.device("cuda") if torch.cuda.is_available()
    else torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cpu")
)


def free_cache():
    """Release cached GPU memory on Apple silicon (keeps memory flat during training)."""
    if DEVICE.type == "mps":
        torch.mps.empty_cache()


def build_prompt(context, question):
    """Same template as Module 9 / train_gpt2_squad.py."""
    return f"Context: {context}\nQuestion: {question}\nAnswer:"


# ---------------------------------------------------------------------------
# Reward (episode level, shaped like Module 11's shaped_reward)
# ---------------------------------------------------------------------------
def _words(s):
    return re.findall(r"[a-z0-9']+", s.lower())


PREFIX_WORDS, SUFFIX_WORDS = _words(PREFIX), _words(SUFFIX)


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


def split_response(text):
    """-> (has_prefix, answer_part, has_suffix) for a generated response."""
    text = text.strip()
    has_prefix = text.startswith(PREFIX)
    has_suffix = text.endswith(SUFFIX)
    body = text[len(PREFIX):] if has_prefix else text
    cut = body.lower().find(SUFFIX[:11].lower())           # "let me know"
    if cut >= 0:
        body = body[:cut]
    return has_prefix, body.strip(), has_suffix


def format_reward(text, gold_answers, finished):
    """
    Shaped reward for one finished response (max 59):
      +2 per word of the opening phrase matched at the start   (up to +10)
      +1 per word of the closing phrase matched in order        (up to +9)
      +20 x answer F1 against the SQuAD answer
      +5 exact opening, +5 exact closing at the very end, +10 if both,
         but only when there is an answer between them; an empty answer costs -10
      -5 if the response was cut off (no end-of-text within the token budget)

    The answer terms matter: with a smaller answer weight and no empty-answer rule, the
    first run learned to drop the answer and only say the two phrases (reward hacking).
    """
    w = _words(text)
    prefix_match = 0
    while prefix_match < len(PREFIX_WORDS) and prefix_match < len(w) and w[prefix_match] == PREFIX_WORDS[prefix_match]:
        prefix_match += 1
    suffix_match = 0
    for i in range(prefix_match, len(w)):
        k = 0
        while k < len(SUFFIX_WORDS) and i + k < len(w) and w[i + k] == SUFFIX_WORDS[k]:
            k += 1
        suffix_match = max(suffix_match, k)

    has_prefix, answer, has_suffix = split_response(text)
    f1 = max(_f1(answer, g) for g in gold_answers) if answer else 0.0

    reward = 2.0 * prefix_match + 1.0 * suffix_match + 20.0 * f1
    if _words(answer):
        reward += 5.0 * has_prefix + 5.0 * has_suffix + 10.0 * (has_prefix and has_suffix)
    else:
        reward -= 10.0
    if not finished:
        reward -= 5.0
    return reward


def answer_f1(text, gold_answers):
    _, answer, _ = split_response(text)
    first_line = answer.split("\n")[0].strip()
    return max(_f1(first_line, g) for g in gold_answers) if first_line else 0.0


# ---------------------------------------------------------------------------
# Rollouts
# ---------------------------------------------------------------------------
def _left_pad(seqs, pad_id):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, n - len(s):] = torch.tensor(s)
        mask[i, n - len(s):] = 1
    return ids.to(DEVICE), mask.to(DEVICE)


@torch.no_grad()
def sample(model, tok, seqs, max_new_tokens, greedy=False):
    """Continue each token list until end-of-text. Returns (new tokens incl. EOS, finished flag)."""
    ids, mask = _left_pad(seqs, tok.pad_token_id)
    out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                         do_sample=not greedy, top_k=0, temperature=1.0, use_cache=True,
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    results = []
    for row in out[:, ids.shape[1]:].tolist():
        if tok.eos_token_id in row:
            results.append((row[:row.index(tok.eos_token_id) + 1], True))
        else:
            results.append((row, False))
    return results


def rollout(model, tok, prompts, prefix_ids, suffix_ids, guide_prob, max_new_tokens):
    """
    Generate one response per prompt. With probability guide_prob an episode is guided:
      - opening: the full PREFIX is put in front of the model's own answer, and/or
      - closing: after the model ends its answer, the first j tokens of SUFFIX are written
        for it and the model continues from there.
    Returns a list of (response_ids, finished, guided).

    (A first version forced the first k tokens of PREFIX and let the model continue. The
    model then skipped the answer after the opening, those episodes scored low, and the
    policy learned to avoid the opening. Inserting the opening before the model's own
    answer shows the whole target pattern instead.)
    """
    plans = []
    for _ in prompts:
        guided = random.random() < guide_prob
        opening = guided and random.random() < 0.75
        j = random.randint(1, len(suffix_ids)) if guided and random.random() < 0.75 else 0
        if guided and not opening and j == 0:
            opening = True
        plans.append((guided, opening, j))

    # Phase 1: the model answers the question; guided episodes get PREFIX in front
    first = sample(model, tok, prompts, max_new_tokens)
    responses = [((prefix_ids if opening else []) + gen, done) for (_, opening, _), (gen, done) in zip(plans, first)]

    # Phase 2: for closing-guided episodes that finished, replace the end-of-text with the
    # start of SUFFIX and let the model continue
    todo = [i for i, (_, _, j) in enumerate(plans) if j > 0 and responses[i][1]]
    if todo:
        heads = [responses[i][0][:-1] + suffix_ids[:plans[i][2]] for i in todo]
        second = sample(model, tok, [prompts[i] + h for i, h in zip(todo, heads)], len(suffix_ids) + 8)
        for i, h, (gen, done) in zip(todo, heads, second):
            responses[i] = (h + gen, done)
    return [(r, done, plan[0]) for (r, done), plan in zip(responses, plans)]


def sequence_logprobs(model, prompts, responses, pad_id):
    """Sum of log pi(token) over the response tokens of each episode (with gradients)."""
    seqs = [p + r for p, r in zip(prompts, responses)]
    n = -(-max(len(s) for s in seqs) // 64) * 64     # round up: fewer tensor shapes on MPS
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), n), dtype=torch.long)
    resp_mask = torch.zeros((len(seqs), n), dtype=torch.float)
    for i, (p, r) in enumerate(zip(prompts, responses)):
        ids[i, :len(p) + len(r)] = torch.tensor(p + r)
        attn[i, :len(p) + len(r)] = 1
        resp_mask[i, len(p):len(p) + len(r)] = 1.0
    ids, attn, resp_mask = ids.to(DEVICE), attn.to(DEVICE), resp_mask.to(DEVICE)
    logits = model(input_ids=ids, attention_mask=attn).logits[:, :-1].float()
    logp = torch.log_softmax(logits, dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return (logp * resp_mask[:, 1:]).sum(dim=1)


# ---------------------------------------------------------------------------
# Evaluation (no guidance, greedy decoding)
# ---------------------------------------------------------------------------
def evaluate(model, tok, examples, max_new_tokens, batch_size=16):
    model.eval()
    rows = []
    for s in range(0, len(examples), batch_size):
        batch = examples[s:s + batch_size]
        outs = sample(model, tok, [e["prompt_ids"] for e in batch], max_new_tokens, greedy=True)
        for e, (gen, done) in zip(batch, outs):
            text = tok.decode(gen, skip_special_tokens=True).strip()
            has_p, answer, has_s = split_response(text)
            first_line = answer.split("\n")[0].strip()
            rows.append({"question": e["question"], "gold": e["answers"][0], "response": text,
                         "prefix": has_p, "suffix": has_s,
                         "answer_em": max(float(_normalize(first_line) == _normalize(g)) for g in e["answers"]),
                         "answer_f1": max(_f1(first_line, g) for g in e["answers"]),
                         "reward": format_reward(text, e["answers"], done)})
        free_cache()
    n = len(rows)
    summary = {
        "n": n,
        "opening_phrase_pct": round(100 * sum(r["prefix"] for r in rows) / n, 1),
        "closing_phrase_pct": round(100 * sum(r["suffix"] for r in rows) / n, 1),
        "both_pct": round(100 * sum(r["prefix"] and r["suffix"] for r in rows) / n, 1),
        "answer_exact_match": round(float(100 * np.mean([r["answer_em"] for r in rows])), 1),
        "answer_f1": round(float(100 * np.mean([r["answer_f1"] for r in rows])), 1),
        "mean_reward": round(float(np.mean([r["reward"] for r in rows])), 2),
    }
    return summary, rows


# ---------------------------------------------------------------------------
def load_examples(tok, split, start, count, max_prompt_tokens, seed):
    data = load_dataset("rajpurkar/squad")[split].shuffle(seed=seed)
    out = []
    for row in data.select(range(start, len(data))):
        ids = tok(build_prompt(row["context"], row["question"]), add_special_tokens=False)["input_ids"]
        if len(ids) <= max_prompt_tokens:
            out.append({"prompt_ids": ids, "question": row["question"], "answers": list(row["answers"]["text"])})
        if len(out) == count:
            break
    return out


def plot_curves(log, path):
    steps = np.arange(1, len(log["reward_all"]) + 1)
    smooth = lambda v, w=10: np.convolve(v, np.ones(w) / w, mode="valid") if len(v) >= w else np.array(v)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.2))
    ax1.plot(steps, log["reward_all"], alpha=0.25, color="tab:blue")
    ax1.plot(steps[len(steps) - len(smooth(log["reward_all"])):], smooth(log["reward_all"]),
             color="tab:blue", label="all episodes")
    unguided = np.array(log["reward_unguided"], dtype=float)
    ok = ~np.isnan(unguided)
    if ok.sum() >= 10:
        ax1.plot(steps[ok][9:], smooth(unguided[ok]), color="tab:red", label="unguided episodes only")
    ax1.set(xlabel="RL step", ylabel="mean reward (max 59)", title="Reward during REINFORCE")
    ax1.grid(alpha=0.3); ax1.legend()

    ax2.plot(steps, 100 * np.array(log["guide_prob"]), color="gray", ls="--", label="share of guided episodes")
    fmt = np.array(log["format_unguided"], dtype=float)
    ok = ~np.isnan(fmt)
    if ok.sum() >= 10:
        ax2.plot(steps[ok][9:], 100 * smooth(fmt[ok]), color="tab:green",
                 label="unguided episodes with the full format")
    f1 = np.array(log["answer_f1_unguided"], dtype=float)
    ok = ~np.isnan(f1)
    if ok.sum() >= 10:
        ax2.plot(steps[ok][9:], 100 * smooth(f1[ok]), color="tab:purple", label="answer F1, unguided episodes")
    ax2.set(xlabel="RL step", ylabel="%", title="Guidance, format success and answer quality", ylim=(-3, 103))
    ax2.grid(alpha=0.3); ax2.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="REINFORCE post-training of the Module 9 GPT-2 for answer format")
    parser.add_argument("--init", default="checkpoints/gpt2-squad", help="the Module 9 model (train_gpt2_squad.py)")
    parser.add_argument("--out-dir", default="checkpoints/gpt2-squad-rl")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16, help="episodes per policy-gradient step")
    parser.add_argument("--micro-batch", type=int, default=8, help="episodes per forward/backward (memory)")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--guide-start", type=float, default=0.5, help="share of guided episodes at step 0")
    parser.add_argument("--guide-until", type=float, default=0.6, help="guidance reaches 0 at this fraction of steps")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--max-prompt-tokens", type=int, default=256)
    parser.add_argument("--n-eval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.results_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.init)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.init).to(DEVICE)
    model.eval()  # no dropout: the log-probs we train on must be those of the sampling policy

    prefix_ids = tok(" " + PREFIX, add_special_tokens=False)["input_ids"]
    suffix_ids = tok(" " + SUFFIX, add_special_tokens=False)["input_ids"]

    # Training questions come after the 4000 used in Module 9 (same shuffle), so they are new to the model.
    train = load_examples(tok, "train", 4000, 5000, args.max_prompt_tokens, seed=42)
    evals = load_examples(tok, "validation", 0, args.n_eval, args.max_prompt_tokens, seed=7)
    print(f"Device {DEVICE} | {len(train)} training questions | {len(evals)} evaluation questions")

    before, before_rows = evaluate(model, tok, evals, args.max_new_tokens)
    print(f"Before RL (Module 9 model): {before}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    log = {"reward_all": [], "reward_unguided": [], "format_unguided": [], "answer_f1_unguided": [],
           "guide_prob": [], "loss": []}
    guide_end = max(1, int(args.guide_until * args.steps))

    progress = tqdm(range(args.steps), desc="REINFORCE")
    for step in progress:
        guide_prob = args.guide_start * max(0.0, 1.0 - step / guide_end)
        batch = random.sample(train, args.batch_size)
        prompts = [e["prompt_ids"] for e in batch]

        # 1. act in the environment: one response per question
        episodes = rollout(model, tok, prompts, prefix_ids, suffix_ids, guide_prob, args.max_new_tokens)
        texts = [tok.decode(r, skip_special_tokens=True) for r, _, _ in episodes]
        rewards = np.array([format_reward(t, e["answers"], done) for t, e, (_, done, _) in zip(texts, batch, episodes)])

        # 2. weight of every episode = R(tau) - baseline (Module 11 uses R(tau))
        weights = torch.tensor(rewards - rewards.mean(), dtype=torch.float32, device=DEVICE)

        # 3. one policy-gradient step: loss = -(logp * weights).mean()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for s in range(0, args.batch_size, args.micro_batch):
            sl = slice(s, s + args.micro_batch)
            logp = sequence_logprobs(model, prompts[sl], [r for r, _, _ in episodes[sl]], tok.pad_token_id)
            loss = -(logp * weights[sl]).sum() / args.batch_size
            loss.backward()
            total_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        free_cache()

        unguided = [i for i, (_, _, g) in enumerate(episodes) if not g]
        log["reward_all"].append(float(rewards.mean()))
        log["reward_unguided"].append(float(rewards[unguided].mean()) if unguided else float("nan"))
        log["format_unguided"].append(
            float(np.mean([texts[i].strip().startswith(PREFIX) and texts[i].strip().endswith(SUFFIX)
                           for i in unguided])) if unguided else float("nan"))
        log["answer_f1_unguided"].append(
            float(np.mean([answer_f1(texts[i], batch[i]["answers"]) for i in unguided])) if unguided else float("nan"))
        log["guide_prob"].append(guide_prob)
        log["loss"].append(total_loss)
        progress.set_postfix(reward=f"{rewards.mean():.1f}", guided=f"{guide_prob:.2f}")
        if step % 25 == 0:
            print(f"\nstep {step:3d} | guided share {guide_prob:.2f} | mean reward {rewards.mean():5.1f} | "
                  f"unguided reward {log['reward_unguided'][-1]:5.1f}\n  sample: {texts[0].strip()[:150]!r}")

    after, after_rows = evaluate(model, tok, evals, args.max_new_tokens)
    print(f"\nBefore RL: {before}\nAfter RL:  {after}")

    os.makedirs(args.out_dir, exist_ok=True)
    model.save_pretrained(args.out_dir)
    tok.save_pretrained(args.out_dir)
    plot_curves(log, os.path.join(args.results_dir, "rl_training_curves.png"))
    with open(os.path.join(args.results_dir, "rl_format_metrics.json"), "w") as f:
        json.dump({"args": vars(args), "before_rl": before, "after_rl": after, "training_log": log}, f, indent=1)
    with open(os.path.join(args.results_dir, "rl_format_samples.jsonl"), "w") as f:
        for b, a in zip(before_rows, after_rows):
            f.write(json.dumps({"question": b["question"], "gold": b["gold"],
                                "before_rl": b["response"], "after_rl": a["response"]}) + "\n")
    print(f"Saved the model to {args.out_dir}/ and results to {args.results_dir}/")
    for b, a in list(zip(before_rows, after_rows))[:5]:
        print(f"\nQ: {b['question']}  (gold: {b['gold']!r})\n  before: {b['response']!r}\n  after:  {a['response']!r}")


if __name__ == "__main__":
    main()
