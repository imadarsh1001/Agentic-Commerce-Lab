"""LLM backend tests: retry/fallback policy, reasoning capture, payload shims."""

import time

import httpx
import openai
import pytest

from multi_agent_ecommerce import config
from multi_agent_ecommerce.agents import llm


def _request() -> httpx.Request:
    return httpx.Request("POST", "https://example.test/v1/chat/completions")


def _status_error(status: int) -> openai.APIStatusError:
    return openai.APIStatusError(
        "boom",
        response=httpx.Response(status, request=_request()),
        body=None,
    )


def _connection_error() -> openai.APIConnectionError:
    return openai.APIConnectionError(request=_request())


def _ready(monkeypatch):
    monkeypatch.setattr(llm, "backend_ready", lambda backend: True)


def test_transient_classification():
    assert llm._is_transient(_connection_error())
    assert llm._is_transient(_status_error(429))
    assert llm._is_transient(_status_error(503))
    assert not llm._is_transient(_status_error(400))
    assert not llm._is_transient(_status_error(402))
    assert not llm._is_transient(RuntimeError("nope"))


def test_retries_then_falls_back(monkeypatch):
    _ready(monkeypatch)
    monkeypatch.setattr(config, "LLM_RETRIES", 2)
    monkeypatch.setattr(config, "LLM_RETRY_BUDGET_S", 1000.0)
    monkeypatch.setattr(config, "LLM_RETRY_BASE_S", 0.0)
    monkeypatch.setattr(config, "LLM_FALLBACK_RETRIES", 1)
    monkeypatch.setattr(config, "LLM_FALLBACK_COOLDOWN_S", 60)
    monkeypatch.setattr(llm, "_fallback_until", 0.0)
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)

    calls = []

    def run(backend):
        calls.append(backend)
        if backend == llm.PRIMARY:
            raise _connection_error()
        return "ok"

    result, events = llm.run_with_fallback(run)

    assert result == "ok"
    assert calls == ["numes", "numes", "numes", "workers"]
    assert any(event["kind"] == "retry" for event in events)
    assert any(event["kind"] == "fallback" for event in events)
    assert llm._fallback_until > time.monotonic()


def test_non_transient_fails_fast(monkeypatch):
    _ready(monkeypatch)
    monkeypatch.setattr(llm, "_fallback_until", 0.0)

    calls = []

    def run(backend):
        calls.append(backend)
        raise _status_error(400)

    with pytest.raises(openai.APIStatusError):
        llm.run_with_fallback(run)
    assert calls == ["numes"]


def test_credit_error_falls_back_without_retries(monkeypatch):
    _ready(monkeypatch)
    monkeypatch.setattr(config, "LLM_FALLBACK_COOLDOWN_S", 60)
    monkeypatch.setattr(llm, "_fallback_until", 0.0)

    calls = []

    def run(backend):
        calls.append(backend)
        if backend == llm.PRIMARY:
            raise _status_error(402)
        return "ok"

    result, events = llm.run_with_fallback(run)
    assert result == "ok"
    assert calls == ["numes", "workers"]
    assert any(event["kind"] == "fallback" for event in events)


def test_cooldown_skips_primary(monkeypatch):
    _ready(monkeypatch)
    monkeypatch.setattr(llm, "_fallback_until", time.monotonic() + 60)

    calls = []

    def run(backend):
        calls.append(backend)
        if backend == llm.PRIMARY:
            raise AssertionError("primary must not run during cooldown")
        return "ok"

    result, events = llm.run_with_fallback(run)
    assert result == "ok"
    assert calls == ["workers"]
    assert any("cooldown" in event["text"] for event in events)


def test_make_llm_selects_backend(monkeypatch):
    monkeypatch.setattr(config, "LLM_API_KEY", "numes-key")
    monkeypatch.setattr(config, "LLM_BASE_URL", "https://numes.test/v1")
    monkeypatch.setattr(config, "LLM_MODEL", "deepseek/test:free")
    monkeypatch.setattr(config, "CF_API_TOKEN", "cf-key")
    monkeypatch.setattr(config, "CF_ACCOUNT_ID", "acct")
    monkeypatch.setattr(config, "CF_GATEWAY_ID", "")  # exercise the direct-Numes path
    monkeypatch.setattr(config, "WORKERS_AI_BASE_URL", "https://workers.test/v1")
    monkeypatch.setattr(config, "WORKERS_AI_MODEL", "@cf/google/gemma-4-26b-a4b-it")

    primary = llm.make_llm(llm.PRIMARY)
    assert primary.model_name == "deepseek/test:free"
    assert primary.openai_api_base == "https://numes.test/v1"

    fallback = llm.make_llm(llm.FALLBACK)
    assert fallback.model_name == "@cf/google/gemma-4-26b-a4b-it"
    assert fallback.openai_api_base == "https://workers.test/v1"


def test_make_llm_uses_gateway(monkeypatch):
    monkeypatch.setattr(config, "CF_ACCOUNT_ID", "acct")
    monkeypatch.setattr(config, "CF_GATEWAY_ID", "gw")
    monkeypatch.setattr(config, "CF_AIG_TOKEN", "cf-token")
    monkeypatch.setattr(config, "CF_GATEWAY_BASE_URL", "https://gateway.test/compat")
    monkeypatch.setattr(config, "CF_GATEWAY_MODEL", "custom-nume/deepseek/test:free")

    primary = llm.make_llm(llm.PRIMARY)
    assert primary.model_name == "custom-nume/deepseek/test:free"
    assert primary.openai_api_base == "https://gateway.test/compat"
    assert primary.default_headers["cf-aig-authorization"] == "Bearer cf-token"


def test_reasoning_is_preserved():
    model = llm._ReasoningChatOpenAI(api_key="test", model="m")
    result = model._create_chat_result(
        {
            "id": "test",
            "model": "m",
            "created": 0,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "hi",
                        "reasoning": "because",
                    },
                }
            ],
        }
    )
    assert result.generations[0].message.additional_kwargs["reasoning"] == "because"


def test_reasoning_content_is_preserved():
    model = llm._ReasoningChatOpenAI(api_key="test", model="m")
    result = model._create_chat_result(
        {
            "id": "test",
            "model": "m",
            "created": 0,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "thinking",
                    },
                }
            ],
        }
    )
    assert result.generations[0].message.additional_kwargs["reasoning"] == "thinking"


def test_payload_normalizes_null_and_block_content():
    payload = {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "assistant", "content": None},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "a"},
                    {"type": "text", "text": "b"},
                ],
            },
        ]
    }
    llm._normalize_payload(payload)
    assert [message["content"] for message in payload["messages"]] == ["s", "", "ab"]
