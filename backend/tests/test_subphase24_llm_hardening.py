"""Unit tests for Sub-Phase 2.4: LiteLLM retry/backoff, Retry-After, envelope & YAML hardening."""

import email.utils
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
import yaml
from fastapi import HTTPException

from app.core.config import Settings
from app.services.rag import llm_client as llm_mod
from app.services.rag.llm_client import (
    BudgetExceededError,
    LiteLLMChatClient,
    MalformedLLMOutputError,
)


def _test_settings() -> Settings:
    return Settings(
        app_env="local",
        database_user="aabe_app",
        litellm_base_url="http://litellm.local:4000",
        litellm_master_key="sk-test-master-key",
        chat_model="aabe-chat-default",
        chat_timeout_seconds=15.0,
    )


async def test_retry_after_header_is_honored_and_clamped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    calls = 0

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(llm_mod.asyncio, "sleep", fake_sleep)

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "120"},
                json={"error": "rate limit"},
            )
        return httpx.Response(
            200,
            json={
                "model": "aabe-chat-default",
                "choices": [{"message": {"content": "extracted summary"}}],
                "usage": {"total_tokens": 22},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = LiteLLMChatClient(_test_settings(), http)
        text, usage, model = await client.complete_text(
            messages=[{"role": "user", "content": "summarize"}],
        )

    assert text == "extracted summary"
    assert usage == {"total_tokens": 22}
    assert model == "aabe-chat-default"
    assert calls == 2
    assert len(sleeps) == 1
    assert sleeps[0] == llm_mod._MAX_RETRY_AFTER_SECONDS


async def test_budget_exceeded_fails_fast_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    calls = 0

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(llm_mod.asyncio, "sleep", fake_sleep)

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            429,
            json={"error": {"message": "Budget has been exceeded for key"}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = LiteLLMChatClient(_test_settings(), http)
        with pytest.raises(BudgetExceededError):
            await client.complete_text(messages=[{"role": "user", "content": "hi"}])

    assert calls == 1
    assert sleeps == []


async def test_transient_503_and_transport_errors_exhaust_into_http_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    status_calls = 0

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(llm_mod.asyncio, "sleep", fake_sleep)

    def overload_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal status_calls
        status_calls += 1
        return httpx.Response(503, text="overloaded")

    async with httpx.AsyncClient(transport=httpx.MockTransport(overload_handler)) as http:
        client = LiteLLMChatClient(_test_settings(), http)
        with pytest.raises(HTTPException) as exc_info:
            await client.complete_text(messages=[{"role": "user", "content": "hi"}])
    assert exc_info.value.status_code == 503
    assert status_calls == 3
    assert len(sleeps) == 2

    transport_calls = 0
    sleeps.clear()

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        nonlocal transport_calls
        transport_calls += 1
        raise httpx.ConnectTimeout("timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as http:
        client = LiteLLMChatClient(_test_settings(), http)
        with pytest.raises(HTTPException) as exc_info:
            await client.complete_text(messages=[{"role": "user", "content": "hi"}])
    assert exc_info.value.status_code == 503
    assert transport_calls == 3
    assert len(sleeps) == 2


async def test_invalid_json_envelope_raises_502_and_bad_llm_content_raises_malformed() -> None:
    def html_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>bad gateway</html>")

    async with httpx.AsyncClient(transport=httpx.MockTransport(html_handler)) as http:
        client = LiteLLMChatClient(_test_settings(), http)
        with pytest.raises(HTTPException) as exc_info:
            await client.complete_text(messages=[{"role": "user", "content": "hi"}])
        assert exc_info.value.status_code == 502

        with pytest.raises(HTTPException) as exc_info2:
            await client.complete_structured(messages=[{"role": "user", "content": "hi"}])
        assert exc_info2.value.status_code == 502

    def empty_choice_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": ""}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(empty_choice_handler)) as http:
        client = LiteLLMChatClient(_test_settings(), http)
        with pytest.raises(MalformedLLMOutputError):
            await client.complete_structured(messages=[{"role": "user", "content": "hi"}])


async def test_provision_virtual_key_guards_missing_key_and_transport_error() -> None:
    def missing_key_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"token_id": "tok-1"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(missing_key_handler)) as http:
        client = LiteLLMChatClient(_test_settings(), http)
        with pytest.raises(HTTPException) as exc_info:
            await client.provision_virtual_key(
                tenant_id=uuid4(),
                max_budget_usd=Decimal("10.00"),
            )
        assert exc_info.value.status_code == 502

    def down_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(down_handler)) as http:
        client = LiteLLMChatClient(_test_settings(), http)
        with pytest.raises(HTTPException) as exc_info:
            await client.provision_virtual_key(
                tenant_id=uuid4(),
                max_budget_usd=Decimal("10.00"),
            )
        assert exc_info.value.status_code == 503


def test_retry_after_http_date_and_negative_clamping() -> None:
    assert llm_mod._parse_retry_after_seconds("-5") == 0.0
    assert llm_mod._parse_retry_after_seconds("not-a-date") is None
    assert llm_mod._parse_retry_after_seconds("") is None
    assert llm_mod._parse_retry_after_seconds("3.5") == 3.5
    future_hdr = email.utils.format_datetime(
        datetime.now(UTC) + timedelta(seconds=30),
        usegmt=True,
    )
    assert llm_mod._parse_retry_after_seconds(future_hdr) == llm_mod._MAX_RETRY_AFTER_SECONDS


async def test_retry_deadline_stops_retries_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter([0.0, 20.0])
    # Replace only the module-local time binding so asyncio's event loop clock stays intact
    monkeypatch.setattr(llm_mod, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, text="busy")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = LiteLLMChatClient(_test_settings(), http)
        with pytest.raises(HTTPException) as exc_info:
            await client.complete_text(messages=[{"role": "user", "content": "hi"}])
        assert exc_info.value.status_code == 503

    assert calls == 1


def test_litellm_config_yaml_hardening_is_valid() -> None:
    config_path = Path(__file__).resolve().parents[2] / "infra" / "litellm" / "config.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_names = {entry["model_name"] for entry in cfg["model_list"]}
    assert {
        "aabe-chat-default",
        "aabe-chat-openai",
        "aabe-embed-gemini",
        "aabe-embed-local",
    }.issubset(model_names)
    assert cfg["litellm_settings"]["drop_params"] is True
    assert cfg["litellm_settings"]["request_timeout"] == 45
    assert cfg["router_settings"]["num_retries"] == 0
    assert cfg["router_settings"]["timeout"] == 45
    assert cfg["router_settings"]["allowed_fails"] == 3
    assert cfg["router_settings"]["cooldown_time"] == 30
    assert cfg["general_settings"]["disable_spend_logs"] is False
