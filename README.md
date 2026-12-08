# SPS GenAI API

FastAPI service with a spaCy word-embedding endpoint and a CIFAR-10 image classifier.

## Requirements

- Python 3.14 (see `.python-version`)
- [uv](https://docs.astral.sh/uv/) package manager

## Install

```bash
uv sync
```
##  GAN Image Generation

A GAN trained on MNIST to generate handwritten digit images.

### Train the model
```bash
python train_mnist_gan.py
```
Saves weights to `trained_models/gan_mnist.pth`. Runs for 20 epochs on CPU or GPU.

### Endpoint
- `GET /gan/generate?num_samples=9` — returns a PNG image grid of GAN-generated MNIST digits (1–64 samples)

## Train the CIFAR-10 classifier

The checkpoint in `checkpoints/best_model.pth` was trained on Google Colab (GPU) using the
same `train.py` script. Results: **best validation accuracy 66.12%** at epoch 6 of 10,
**test accuracy 66.83%**.

To retrain locally (downloads CIFAR-10 ~170 MB to `data/`):

```bash
uv run python train.py --epochs 10
```

Optional flags: `--batch-size 64`, `--lr 0.001`, `--data-dir data`, `--checkpoint-dir checkpoints`.

## Start the API

Development server (auto-reload):

```bash
uv run fastapi dev main.py
```

Production server:

```bash
uv run fastapi run main.py --port 8000
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Health check |
| GET | `/embedding?word=<word>` | 300-d spaCy word vector |
| POST | `/predict_cifar` | CIFAR-10 class prediction for an uploaded image |
| POST | `/rl/answer` | Assignment 5: answer a question about a paragraph with the RL post-trained GPT-2 |

## Example: predict a CIFAR-10 image

```bash
curl -X POST http://127.0.0.1:8000/predict_cifar \
  -F "file=@path/to/image.jpg"
```

Response:

```json
{
  "class": "dog",
  "confidence": 0.8731
}
```

The model accepts any image format supported by Pillow (JPEG, PNG, BMP, …).
It resizes the image to 64×64 and normalises with mean/std 0.5 before inference.
Returns HTTP 400 for non-image or corrupt files.

## Assignment 5: Post-training GPT-2 with reinforcement learning

Goal: post-train the Module 9 class-activity model with reinforcement learning so that
every answer has this format:

> **That is a great question!** *&lt;answer&gt;* **Let me know if you have any other questions.**

### Step 1: rebuild the Module 9 model

`train_gpt2_squad.py` reproduces Module 9 Practical 2, Part A: full fine-tuning of GPT-2
(124M) on 4,000 SQuAD questions with the template `Context: … / Question: … / Answer: …`,
1 epoch, AdamW, lr 5e-5, batch 8.

```bash
uv run python train_gpt2_squad.py    # ~8 min on an Apple-silicon Mac; saves checkpoints/gpt2-squad
```

Results on 200 SQuAD validation questions (`results/gpt2_squad_metrics.json`):

| Model | Answer perplexity | Exact match | F1 |
|---|---|---|---|
| GPT-2 (base) | 47.7 | 0.5% | 10.4 |
| GPT-2 fine-tuned on SQuAD (Module 9 model) | 1.96 | 50.5% | 61.4 |

### Step 2: RL post-training with REINFORCE

`train_rl_format.py` post-trains that model with REINFORCE, the policy-gradient method from
the Module 11 code (`Policy.train_one_epoch` / `compute_loss`):

```
loss = -(log π(response | prompt) · weight).mean()
```

- **Episode:** one SQuAD question (new to the model); the actions are the generated tokens.
- **Reward** (given when the answer is finished, like `shaped_reward` in Module 11):
  partial credit for each word of the opening and closing phrases, a bonus for each exact
  phrase and for both, and 20 × F1 of the answer against the SQuAD answer. Saying the phrases
  with no answer in between costs points. Maximum 59.
- **Baseline:** each episode's weight is its reward minus the batch mean.
- **Guided exploration:** the Module 9 model essentially never says the phrases on its own.
  The measured probability of the whole opening phrase is about 10⁻¹⁸, so plain sampling would never
  see a positive example. For the first 60% of training, a decreasing share of episodes
  (50% → 0%) get the opening phrase put in front of the model's own answer, and/or the first
  words of the closing phrase after it. The last 40% of training is ordinary on-policy
  REINFORCE, and the evaluation never uses guidance.

```bash
uv run python train_rl_format.py     # 400 steps × 16 episodes, ~10 min; saves checkpoints/gpt2-squad-rl
```

Results on 100 SQuAD validation questions, greedy decoding (`results/rl_format_metrics.json`):

| Model | Opening phrase | Closing phrase | Both | Answer EM | Answer F1 |
|---|---|---|---|---|---|
| Module 9 model (before RL) | 0% | 0% | 0% | 55.0% | 66.7 |
| After RL | **100%** | **100%** | **100%** | 46.0% | 53.6 |

![RL training curves](results/rl_training_curves.png)

Examples (all 100 are in `results/rl_format_samples.jsonl`):

| Question | Before RL | After RL |
|---|---|---|
| Who compiled the original surviving Apollo 11 landing data? | Nafzger | That is a great question! Nafzger Let me know if you have any other questions. |
| What was the Doritos customer Super Bowl ad campaign called? | "Crash the Super Bowl" | That is a great question! Crash the Super Bowl Let me know if you have any other questions. |
| What church is located at the corner of 4th and New Streets in Philadelphia? | St. George's United Methodist Church | That is a great question! St. George's United Methodist Church Let me know if you have any other questions. |

### What we learned

- **Reward hacking.** In the first run, the answer was only worth 10 of 49 points. The model
  learned to drop the answer and reply only "That is a great question! Let me know if you have
  any other questions." That gave 100% format, but answer F1 fell from 66.7 to 0. Raising the
  answer's weight and removing the format bonus when the answer is empty fixed this.
- **How you guide exploration matters.** In the second run, guided episodes started with the
  first words of the opening phrase and the model wrote the rest. The model often skipped the
  answer after the opening, so those episodes scored low and the policy learned to *avoid* the
  opening (0% opening, 100% closing). Putting the full opening in front of the model's own
  answer showed the whole target pattern, and the third run (above) learned both phrases.
- **Cost.** Formatting every answer cost some accuracy (F1 66.7 → 53.6). A KL penalty towards
  the Module 9 model, as used in RLHF/PPO, would be the next step to reduce that drift.

The two model folders (`checkpoints/gpt2-squad*`, ~500 MB each) are not committed. Run the two
scripts to rebuild them.

### Try it through the API

`routers/rl_qa.py` serves the RL-trained model (`checkpoints/gpt2-squad-rl`) at `POST /rl/answer`.
Like the Module 9 model, it answers a question about a given paragraph:

```bash
uv run fastapi dev main.py

curl -X POST http://127.0.0.1:8000/rl/answer \
  -H "Content-Type: application/json" \
  -d '{"context": "Apollo 11 was the spaceflight that first landed humans on the Moon. Commander Neil Armstrong and lunar module pilot Buzz Aldrin landed the Apollo Lunar Module Eagle on July 20, 1969.",
       "question": "Who was the commander of Apollo 11?"}'
```

Response:

```json
{
  "question": "Who was the commander of Apollo 11?",
  "response": "That is a great question! Neil Armstrong. Let me know if you have any other questions.",
  "answer": "Neil Armstrong",
  "has_opening": true,
  "has_closing": true
}
```

If the model folder is missing, the endpoint answers 503. Train the model first, as described above.

With Docker (train the model first: the image copies `checkpoints/` at build time):

```bash
docker build -t appliedgenai .
docker run -p 8000:80 appliedgenai      # then use http://127.0.0.1:8000/rl/answer or /docs
```
