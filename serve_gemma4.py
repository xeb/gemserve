# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "fastapi>=0.115",
#     "uvicorn>=0.34",
#     "transformers>=4.52",
#     "torch>=2.6",
#     "accelerate>=1.5",
#     "pydantic>=2.0",
# ]
# ///
"""
OpenAI-compatible API server for google/gemma-4-E4B-it.

Usage:
    uv run serve_gemma4.py [--host 0.0.0.0] [--port 8000] [--device auto]

Then point any OpenAI client at http://localhost:8000/v1
"""

import argparse
import json
import time
import uuid
from threading import Thread
from typing import Optional

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoProcessor, TextIteratorStreamer

DEFAULT_MODEL_ID = "google/gemma-4-E4B-it"

app = FastAPI(title="Gemma 4 OpenAI-compatible API")
processor = None
model = None
served_model_name = None


# ── Request / Response schemas ────────────────────────────────────────────────


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = ""
    messages: list[ChatMessage]
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = 0.95
    top_k: Optional[int] = 64
    max_tokens: Optional[int] = Field(default=2048, alias="max_tokens")
    stream: Optional[bool] = False


# ── Helpers ───────────────────────────────────────────────────────────────────


def build_prompt(messages: list[ChatMessage]) -> str:
    conv = [{"role": m.role, "content": m.content} for m in messages]
    return processor.apply_chat_template(
        conv, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def make_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:12]}"


def generate_non_streaming(request: ChatCompletionRequest) -> dict:
    prompt = build_prompt(request.messages)
    inputs = processor(text=prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[-1]

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            do_sample=request.temperature > 0,
        )

    new_tokens = output_ids[0][input_len:]
    text = processor.decode(new_tokens, skip_special_tokens=True)
    completion_tokens = len(new_tokens)

    return {
        "id": make_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": served_model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": input_len,
            "completion_tokens": completion_tokens,
            "total_tokens": input_len + completion_tokens,
        },
    }


def generate_streaming(request: ChatCompletionRequest):
    prompt = build_prompt(request.messages)
    inputs = processor(text=prompt, return_tensors="pt").to(model.device)

    streamer = TextIteratorStreamer(
        processor.tokenizer, skip_prompt=True, skip_special_tokens=True
    )

    gen_kwargs = dict(
        **inputs,
        max_new_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        do_sample=request.temperature > 0,
        streamer=streamer,
    )

    thread = Thread(target=model.generate, kwargs=gen_kwargs)
    thread.start()

    completion_id = make_id()
    created = int(time.time())

    for token_text in streamer:
        chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": served_model_name,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": token_text},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(chunk)}\n\n"

    # Final chunk with finish_reason
    final = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": served_model_name,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(final)}\n\n"
    yield "data: [DONE]\n\n"

    thread.join()


# ── Routes ────────────────────────────────────────────────────────────────────


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": served_model_name,
                "object": "model",
                "created": 0,
                "owned_by": "google",
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(request: ChatCompletionRequest):
    if request.stream:
        return StreamingResponse(
            generate_streaming(request), media_type="text/event-stream"
        )
    return generate_non_streaming(request)


# ── Entrypoint ────────────────────────────────────────────────────────────────


def main():
    global processor, model, served_model_name

    parser = argparse.ArgumentParser(description="Serve Gemma 4 as OpenAI API")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help=f"HuggingFace model ID (default: {DEFAULT_MODEL_ID})")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="auto", help="Device map (default: auto)")
    args = parser.parse_args()

    model_id = args.model
    # Derive a short served name from the model ID (e.g. "google/gemma-4-E4B-it" -> "gemma-4-E4B-it")
    served_model_name = model_id.split("/")[-1]

    print(f"Loading {model_id} …")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map=args.device
    )
    print(f"Model loaded on {model.device}. Starting server on {args.host}:{args.port}")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
