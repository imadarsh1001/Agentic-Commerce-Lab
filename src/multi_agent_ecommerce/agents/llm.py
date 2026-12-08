"""LLM backends: Numes (direct or via Cloudflare AI Gateway), Workers AI fallback.

Retry semantics live here so every graph node pays the Numes retry budget at
most once per cooldown; a process-wide timestamp skips dead Numes calls.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

import openai
from langchain_openai import ChatOpenAI

from multi_agent_ecommerce import config

logger = logging.getLogger(__name__)

PRIMARY = "numes"
FALLBACK = "workers"

RETRY_CAP_S = 16.0
FALLBACK_RETRY_S = 2.0

_fallback_until = 0.0


def _normalize_payload(payload: dict) -> dict:
    """Workers AI wants plain-string content; LangChain can send null or blocks.

    shortcut: text-only (images/audio blocks are dropped); extend if the app
    ever sends multimodal content.
    """
    for message in payload.get("messages", []):
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        message["content"] = content or ""
    return payload


class _ReasoningChatOpenAI(ChatOpenAI):
    """ChatOpenAI that keeps the non-standard reasoning fields for the UI."""

    def _create_chat_result(self, response, generation_info=None):
        result = super()._create_chat_result(response, generation_info)
        data = response if isinstance(response, dict) else response.model_dump()
        message = ((data.get("choices") or [{}])[0].get("message") or {})
        # Gemma on Workers AI reports thinking as reasoning_content in tool loops.
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        if reasoning:
            for generation in result.generations:
                generation.message.additional_kwargs["reasoning"] = reasoning
        return result

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        return _normalize_payload(
            super()._get_request_payload(input_, stop=stop, **kwargs)
        )


def _gateway_ready() -> bool:
    return bool(
        config.CF_ACCOUNT_ID and config.CF_GATEWAY_ID and config.CF_AIG_TOKEN
    )


def backend_ready(backend: str) -> bool:
    if backend == PRIMARY:
        return _gateway_ready() or bool(config.LLM_API_KEY)
    return bool(config.CF_ACCOUNT_ID and config.CF_API_TOKEN)


def primary_label() -> str:
    if _gateway_ready():
        return f"AI Gateway · {config.CF_GATEWAY_MODEL}"
    return f"Numes · {config.LLM_MODEL}"


def make_llm(backend: str = PRIMARY) -> ChatOpenAI:
    """Build a chat model for one backend; retries are owned by run_with_fallback."""
    if backend == FALLBACK:
        return _ReasoningChatOpenAI(
            model=config.WORKERS_AI_MODEL,
            base_url=config.WORKERS_AI_BASE_URL,
            api_key=config.CF_API_TOKEN or None,
            timeout=config.LLM_TIMEOUT_S,
            temperature=0,
            max_tokens=4096,  # reasoning tokens count toward the output budget
            max_retries=0,
        )
    if _gateway_ready():
        return _ReasoningChatOpenAI(
            model=config.CF_GATEWAY_MODEL,
            base_url=config.CF_GATEWAY_BASE_URL,
            api_key=config.CF_AIG_TOKEN,
            default_headers={"cf-aig-authorization": f"Bearer {config.CF_AIG_TOKEN}"},
            timeout=config.LLM_TIMEOUT_S,
            temperature=0,
            max_retries=0,
            reasoning_effort=config.LLM_REASONING_EFFORT,
            # Numes routes to any matching endpoint; require the ones that really
            # support the tools / structured output each call sends.
            extra_body={"provider": {"require_parameters": True}},
        )
    return _ReasoningChatOpenAI(
        model=config.LLM_MODEL,
        base_url=config.LLM_BASE_URL,
        api_key=config.LLM_API_KEY or None,
        timeout=config.LLM_TIMEOUT_S,
        temperature=0,
        max_retries=0,
        reasoning_effort=config.LLM_REASONING_EFFORT,
        extra_body={"provider": {"require_parameters": True}},
    )


def _is_transient(error: Exception) -> bool:
    if isinstance(error, openai.APIConnectionError):
        return True
    if isinstance(error, openai.APIStatusError):
        return error.status_code == 429 or error.status_code >= 500
    return False


def _is_primary_unavailable(error: Exception) -> bool:
    """Auth/credit failures will not fix themselves; skip the retry budget."""
    return isinstance(error, openai.APIStatusError) and error.status_code in {
        401,
        402,
        403,
    }


def _short(error: Exception) -> str:
    return " ".join(str(error).split())[:160]


def _emit(
    events: list[dict],
    on_event: Callable[[dict], None] | None,
    kind: str,
    text: str,
) -> None:
    event = {"kind": kind, "text": text}
    events.append(event)
    logger.info("%s: %s", kind, text)
    if on_event:
        on_event(event)


def run_with_fallback(
    run: Callable[[str], Any], on_event: Callable[[dict], None] | None = None
) -> tuple[Any, list[dict]]:
    """Run `run(backend)` on Numes, then Workers AI; return (value, trace events)."""
    global _fallback_until

    events: list[dict] = []

    if not backend_ready(PRIMARY) and not backend_ready(FALLBACK):
        raise RuntimeError(
            "No LLM backend configured: set CF_GATEWAY_ID + CF_AIG_TOKEN for the "
            "AI Gateway, or LLM_API_KEY (or NUMES_API_KEY) for direct Numes, "
            "and/or CF_ACCOUNT_ID + CF_API_TOKEN for Workers AI."
        )

    if backend_ready(PRIMARY) and time.monotonic() >= _fallback_until:
        deadline = time.monotonic() + config.LLM_RETRY_BUDGET_S
        for attempt in range(config.LLM_RETRIES + 1):
            try:
                result = run(PRIMARY)
                _fallback_until = 0.0
                _emit(events, on_event, "backend", primary_label())
                return result, events
            except Exception as error:
                if not _is_transient(error) and not _is_primary_unavailable(error):
                    raise
                if _is_primary_unavailable(error):
                    _emit(
                        events,
                        on_event,
                        "fallback",
                        f"Numes unavailable ({_short(error)}); switching to Workers AI",
                    )
                    break
                if attempt >= config.LLM_RETRIES or time.monotonic() >= deadline:
                    _emit(
                        events,
                        on_event,
                        "fallback",
                        f"Numes still failing ({_short(error)}); switching to Workers AI",
                    )
                    break
                delay = min(config.LLM_RETRY_BASE_S * (2**attempt), RETRY_CAP_S)
                if time.monotonic() + delay > deadline:
                    _emit(
                        events,
                        on_event,
                        "fallback",
                        "Numes retry budget exhausted; switching to Workers AI",
                    )
                    break
                _emit(
                    events,
                    on_event,
                    "retry",
                    f"Numes error ({_short(error)}); retry "
                    f"{attempt + 1}/{config.LLM_RETRIES} in {delay:g}s",
                )
                time.sleep(delay)
        _fallback_until = time.monotonic() + config.LLM_FALLBACK_COOLDOWN_S
    elif backend_ready(PRIMARY):
        _emit(events, on_event, "fallback", "Numes cooldown active; using Workers AI")

    if not backend_ready(FALLBACK):
        raise RuntimeError(
            "Numes is unavailable and Workers AI is not configured: set "
            "CF_ACCOUNT_ID and CF_API_TOKEN (or CF_AIG_TOKEN) in .env."
        )

    last_error: Exception | None = None
    for attempt in range(config.LLM_FALLBACK_RETRIES + 1):
        try:
            result = run(FALLBACK)
            _emit(events, on_event, "backend", f"Workers AI · {config.WORKERS_AI_MODEL}")
            return result, events
        except Exception as error:
            last_error = error
            if not _is_transient(error) or attempt >= config.LLM_FALLBACK_RETRIES:
                raise
            _emit(
                events,
                on_event,
                "retry",
                f"Workers AI error ({_short(error)}); retry "
                f"{attempt + 1}/{config.LLM_FALLBACK_RETRIES} in {FALLBACK_RETRY_S:g}s",
            )
            time.sleep(FALLBACK_RETRY_S)
    raise last_error  # pragma: no cover — the loop either returns or raises
