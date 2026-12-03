"""The chat model every agent uses: Gemini through langchain-google-genai.

Settings come from the environment, then .env (db/config.load_env):
    GEMINI_API_KEY      required
    MANDI_AGENT_MODEL   model for the agents; falls back to MANDI_LLM_MODEL, then DEFAULT_MODEL
    MANDI_LLM_EFFORT    reasoning effort (low | medium | high), default low
    MANDI_LLM_RPM       requests per minute allowed by your quota; 0 or empty = no limit

LangSmith tracing needs no code here: LangChain reads LANGSMITH_TRACING, LANGSMITH_API_KEY
and LANGSMITH_PROJECT from the environment, and load_env() puts .env values there.
"""

from __future__ import annotations

import functools
import os

from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI

from db.config import load_env

DEFAULT_MODEL = "gemini-3.5-flash-lite"


def model_name() -> str:
    load_env()
    return (os.environ.get("MANDI_AGENT_MODEL") or os.environ.get("MANDI_LLM_MODEL")
            or DEFAULT_MODEL).strip()


def rate_limiter() -> InMemoryRateLimiter | None:
    """Space requests out to MANDI_LLM_RPM, so loops (the quick check, evals) don't hit 429s."""
    try:
        rpm = float(os.environ.get("MANDI_LLM_RPM", "").strip() or 0)
    except ValueError:
        raise SystemExit("MANDI_LLM_RPM must be a number of requests per minute")
    if rpm <= 0:
        return None
    limiter = InMemoryRateLimiter(requests_per_second=rpm / 60, max_bucket_size=1)
    limiter.available_tokens = 1   # the first request goes out at once; later ones are spaced
    return limiter


@functools.cache
def get_llm() -> ChatGoogleGenerativeAI:
    """A cached Gemini chat model.

    Use llm.with_structured_output(SomePydanticModel) to get a validated object back
    instead of text, and llm.ainvoke(messages) for plain text (read reply.text).
    No temperature setting: Gemini 3.x models use fixed sampling and ignore it.
    """
    load_env()
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key or key.startswith("your-"):
        raise SystemExit("GEMINI_API_KEY is not set. Add it to .env (see .env.example).")
    return ChatGoogleGenerativeAI(
        model=model_name(),
        api_key=key,
        reasoning_effort=os.environ.get("MANDI_LLM_EFFORT", "").strip() or "low",
        rate_limiter=rate_limiter(),
        max_retries=3,
        timeout=60,
    )
