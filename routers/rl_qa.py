"""
routers/rl_qa.py
----------------
FastAPI router for Assignment 5: question answering with the GPT-2 model that was
post-trained with reinforcement learning (train_rl_format.py) to answer in the format

    That is a great question! <answer> Let me know if you have any other questions.

Add to your existing FastAPI app with:

    from routers.rl_qa import router as rl_qa_router
    app.include_router(rl_qa_router)
"""

from pathlib import Path

import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

router = APIRouter(prefix="/rl", tags=["Assignment 5: RL post-trained GPT-2"])

# ---------------------------------------------------------------------------
# Load model once, on the first request
# ---------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = Path(__file__).resolve().parent.parent / "checkpoints" / "gpt2-squad-rl"

PREFIX = "That is a great question!"
SUFFIX = "Let me know if you have any other questions."
MAX_NEW_TOKENS = 48
MAX_POSITIONS = 1024           # GPT-2 context window

_model = None
_tokenizer = None


def _load_model():
    global _model, _tokenizer
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        _tokenizer.pad_token = _tokenizer.eos_token
        _model = AutoModelForCausalLM.from_pretrained(MODEL_PATH).to(DEVICE).eval()
    return _model, _tokenizer


def build_prompt(context: str, question: str) -> str:
    """Same template as Module 9 / train_gpt2_squad.py / train_rl_format.py."""
    return f"Context: {context}\nQuestion: {question}\nAnswer:"


# ---------------------------------------------------------------------------
# Request / response
# ---------------------------------------------------------------------------
class QARequest(BaseModel):
    context: str = Field(..., min_length=1, description="A paragraph that contains the answer.")
    question: str = Field(..., min_length=1, description="A question about the paragraph.")

    model_config = {"json_schema_extra": {"examples": [{
        "context": "Apollo 11 was the spaceflight that first landed humans on the Moon. Commander "
                   "Neil Armstrong and lunar module pilot Buzz Aldrin landed the Apollo Lunar Module "
                   "Eagle on July 20, 1969.",
        "question": "Who was the commander of Apollo 11?",
    }]}}


class QAResponse(BaseModel):
    question: str
    response: str = Field(description="The full generated reply, with a period added after the answer.")
    answer: str = Field(description="The reply without the opening and closing phrases.")
    has_opening: bool = Field(description=f'Reply starts with "{PREFIX}"')
    has_closing: bool = Field(description=f'Reply ends with "{SUFFIX}"')


def _split(text: str):
    text = text.strip()
    has_opening, has_closing = text.startswith(PREFIX), text.endswith(SUFFIX)
    answer = text[len(PREFIX):] if has_opening else text
    cut = answer.lower().find("let me know")
    if cut >= 0:
        answer = answer[:cut]
    return answer.strip(), has_opening, has_closing


def _add_period(text: str) -> str:
    """End the answer with a period before the closing phrase:
    "... Neil Armstrong Let me know ..." -> "... Neil Armstrong. Let me know ..."."""
    cut = text.find(SUFFIX)
    if cut <= 0:
        return text
    head = text[:cut].rstrip()
    if head and head[-1] not in ".!?":
        head += "."
    return f"{head} {text[cut:]}"


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------
@router.post("/answer", response_model=QAResponse,
             summary="Answer a question in the RL-trained format")
def answer_question(req: QARequest):
    """Answer a question about a paragraph with the RL post-trained GPT-2 (greedy decoding)."""
    try:
        model, tokenizer = _load_model()
    except OSError:
        raise HTTPException(
            status_code=503,
            detail=f"Model not found at '{MODEL_PATH}'. Run train_gpt2_squad.py, then train_rl_format.py.",
        )

    prompt_ids = tokenizer(build_prompt(req.context, req.question), add_special_tokens=False,
                           return_tensors="pt")["input_ids"]
    if prompt_ids.shape[1] + MAX_NEW_TOKENS > MAX_POSITIONS:
        raise HTTPException(status_code=422,
                            detail=f"Context is too long: {prompt_ids.shape[1]} tokens "
                                   f"(GPT-2 allows about {MAX_POSITIONS - MAX_NEW_TOKENS}).")

    with torch.no_grad():
        out = model.generate(
            input_ids=prompt_ids.to(DEVICE),
            attention_mask=torch.ones_like(prompt_ids).to(DEVICE),
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0, prompt_ids.shape[1]:], skip_special_tokens=True).strip()
    answer, has_opening, has_closing = _split(text)
    return QAResponse(question=req.question, response=_add_period(text), answer=answer,
                      has_opening=has_opening, has_closing=has_closing)
