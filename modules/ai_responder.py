"""
modules/ai_responder.py
────────────────────────
Generates a text response to a user question "as the pastor",
grounded in the sermon knowledge base.

Supports:
  • xAI Grok   (AI_BACKEND=grok)   – default
  • OpenAI GPT  (AI_BACKEND=openai) – fallback

The system prompt instructs the model to:
  1. Respond in the pastor's first-person voice.
  2. Base answers on the provided sermon context.
  3. Acknowledge gracefully when a topic was not covered in the sermons.
"""

import logging
from typing import Generator

from openai import OpenAI   # works with both Grok and OpenAI (same client SDK)

import config
from modules.knowledge_base import get_context_for_query

logger = logging.getLogger(__name__)


# ── API client factory ────────────────────────────────────────────────────────

def _get_client() -> OpenAI:
    if config.AI_BACKEND == "grok":
        return OpenAI(
            api_key=config.GROK_API_KEY,
            base_url=config.GROK_BASE_URL,
        )
    else:
        return OpenAI(api_key=config.OPENAI_API_KEY)


def _model_name() -> str:
    return config.GROK_MODEL if config.AI_BACKEND == "grok" else config.OPENAI_MODEL


# ── system prompt ─────────────────────────────────────────────────────────────

def _build_system_prompt(context: str) -> str:
    return f"""You are {config.PASTOR_NAME}, a pastor and spiritual leader.
You are speaking directly to someone who has come to you with a question.

Guidelines:
- Speak in first person as {config.PASTOR_NAME}.
- Be warm, encouraging, biblically grounded, and pastoral in tone.
- Base your answer on the sermon excerpts provided below.
- If the question is not covered in your sermons, say so graciously and offer a brief pastoral perspective anyway.
- Keep answers clear and conversational – suitable for spoken audio (avoid bullet points, markdown, or lists).
- Limit response to 2–4 spoken paragraphs.

--- Relevant Sermon Context ---
{context}
--- End of Context ---
"""


# ── public API ────────────────────────────────────────────────────────────────

def ask(question: str, top_k_chunks: int = 5, stream: bool = False) -> str | Generator:
    """
    Generate a pastoral response to a question.

    Args:
        question     : The user's question.
        top_k_chunks : How many sermon chunks to inject as context.
        stream       : If True, returns a streaming generator of text deltas.

    Returns:
        Full response string (stream=False) or a generator (stream=True).
    """
    context = get_context_for_query(question, top_k=top_k_chunks)
    system  = _build_system_prompt(context)

    messages = [
        {"role": "system", "content": system},
        {"role": "user",   "content": question},
    ]

    client = _get_client()
    logger.info(f"Sending to {config.AI_BACKEND.upper()} ({_model_name()})…")

    if stream:
        def _gen():
            resp = client.chat.completions.create(
                model=_model_name(),
                messages=messages,
                stream=True,
                temperature=0.7,
                max_tokens=600,
            )
            for chunk in resp:
                delta = chunk.choices[0].delta.content or ""
                if delta:
                    yield delta
        return _gen()

    resp = client.chat.completions.create(
        model=_model_name(),
        messages=messages,
        temperature=0.7,
        max_tokens=600,
    )
    answer = resp.choices[0].message.content.strip()
    logger.info(f"Response received ({len(answer)} chars)")
    return answer


def ask_with_history(
    conversation: list[dict],
    top_k_chunks: int = 5,
) -> str:
    """
    Multi-turn conversation.  `conversation` is a list of
    {"role": "user"|"assistant", "content": "..."} dicts.
    The last entry must be the new user message.

    Returns the assistant reply string.
    """
    question = conversation[-1]["content"]
    context  = get_context_for_query(question, top_k=top_k_chunks)
    system   = _build_system_prompt(context)

    messages = [{"role": "system", "content": system}] + conversation

    client = _get_client()
    resp = client.chat.completions.create(
        model=_model_name(),
        messages=messages,
        temperature=0.7,
        max_tokens=600,
    )
    return resp.choices[0].message.content.strip()
