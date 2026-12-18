"""LiteLLM Proxy chat & virtual-key client with bounded retry, Retry-After, and strict error handling."""

import asyncio
import email.utils
import re
import secrets
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Protocol
from uuid import UUID

import httpx
from fastapi import HTTPException, status
from pydantic import ValidationError

from app.core.config import Settings
from app.schemas.chat import LLMChatOutput

_TRANSIENT_STATUS_CODES = frozenset({429, 502, 503, 504})
_RETRY_BACKOFF_SECONDS = (0.8, 1.8)
_MAX_JITTER_MS = 350
_MAX_RETRY_AFTER_SECONDS = 8.0
_MAX_TOTAL_RETRY_DELAY_SECONDS = 12.0
_CONNECT_TIMEOUT_SECONDS = 5.0
_WRITE_TIMEOUT_SECONDS = 10.0
_POOL_TIMEOUT_SECONDS = 5.0

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


class BudgetExceededError(RuntimeError):
    """Raised when a tenant's LiteLLM virtual key hits its hard spend cap."""


class MalformedLLMOutputError(ValueError):
    """Raised when the LLM returns invalid JSON or fails LLMChatOutput schema validation."""

    def __init__(self, message: str, *, raw_content: str = "") -> None:
        super().__init__(message)
        self.raw_content = raw_content


def extract_json_payload(raw_content: str) -> str:
    """Strip optional Markdown ```json fences and extract the outer JSON object if wrapped."""
    cleaned = raw_content.strip()
    fence_match = _JSON_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return cleaned


def _parse_retry_after_seconds(header_value: str | None) -> float | None:
    """Parse HTTP Retry-After header (delta-seconds or HTTP-date), clamped to safe bounds."""
    if not header_value:
        return None
    raw = header_value.strip()
    if not raw:
        return None
    try:
        delay = float(raw)
    except ValueError:
        try:
            retry_dt = email.utils.parsedate_to_datetime(raw)
        except (TypeError, ValueError):
            return None
        if retry_dt.tzinfo is None:
            retry_dt = retry_dt.replace(tzinfo=UTC)
        delay = (retry_dt - datetime.now(UTC)).total_seconds()
    return min(max(delay, 0.0), _MAX_RETRY_AFTER_SECONDS)


def _compute_retry_delay(attempt: int, retry_after_header: str | None = None) -> float:
    """Return bounded retry delay honoring Retry-After with small jitter."""
    parsed_header = _parse_retry_after_seconds(retry_after_header)
    if parsed_header is not None:
        return parsed_header
    base = _RETRY_BACKOFF_SECONDS[attempt]
    jitter = secrets.randbelow(_MAX_JITTER_MS + 1) / 1000.0
    return min(base + jitter, _MAX_RETRY_AFTER_SECONDS)


def _parse_json_envelope(resp: httpx.Response) -> dict[str, Any]:
    """Decode LiteLLM HTTP response as a JSON object or raise HTTP 502."""
    try:
        data = resp.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Upstream LLM proxy returned invalid JSON.",
        ) from exc
    if not isinstance(data, dict):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Upstream LLM proxy returned unexpected JSON payload.",
        )
    return data


def _extract_choice_content(data: dict[str, Any]) -> str:
    """Safely extract choices[0].message.content from an OpenAI-compatible response dict."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    return str(content) if content is not None else ""


@dataclass(frozen=True)
class LLMCompletionResult:
    """Validated Pydantic output + token usage metadata from LiteLLM."""

    output: LLMChatOutput
    token_usage: dict[str, Any]
    model: str


class ChatCompletionProvider(Protocol):
    """Protocol enabling clean offline mocking in pytest without touching production code."""

    async def complete_structured(
        self,
        *,
        messages: list[dict[str, str]],
        virtual_key: str | None = None,
    ) -> LLMCompletionResult:
        ...


class LiteLLMChatClient:
    """Direct httpx client for LiteLLM Proxy /v1/chat/completions and /key/generate."""

    def __init__(self, settings: Settings, http_client: httpx.AsyncClient) -> None:
        self._base_url = settings.litellm_base_url.rstrip("/")
        self._master_key = settings.litellm_master_key.get_secret_value()
        self._chat_model = settings.chat_model
        self._timeout = httpx.Timeout(
            connect=_CONNECT_TIMEOUT_SECONDS,
            read=float(settings.chat_timeout_seconds),
            write=_WRITE_TIMEOUT_SECONDS,
            pool=_POOL_TIMEOUT_SECONDS,
        )
        self._http = http_client

    async def provision_virtual_key(
        self,
        *,
        tenant_id: UUID,
        max_budget_usd: Decimal,
        duration: str | None = None,
    ) -> tuple[str, str]:
        """Create a spend-capped LiteLLM virtual key for a tenant; returns (key_id, key_secret)."""
        payload: dict[str, Any] = {
            "max_budget": float(max_budget_usd),
            "metadata": {"tenant_id": str(tenant_id)},
            "key_alias": f"tenant-{tenant_id}",
        }
        if duration:
            payload["duration"] = duration

        try:
            resp = await self._http.post(
                f"{self._base_url}/key/generate",
                headers={"Authorization": f"Bearer {self._master_key}"},
                json=payload,
                timeout=self._timeout,
            )
        except httpx.TransportError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Upstream LLM proxy unreachable while provisioning virtual key.",
            ) from exc

        resp.raise_for_status()
        data = _parse_json_envelope(resp)
        key_secret = data.get("key")
        if not isinstance(key_secret, str) or not key_secret.strip():
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Upstream LLM proxy response missing virtual key.",
            )
        key_id = str(data.get("token_id") or data.get("key_name") or "")
        return key_id, key_secret

    async def _post_chat_with_retry(
        self,
        *,
        api_key: str,
        payload: dict[str, Any],
    ) -> httpx.Response:
        """POST /v1/chat/completions with bounded Retry-After + jittered backoff on 429/5xx."""
        last_exc: Exception | None = None
        retry_deadline = time.monotonic() + _MAX_TOTAL_RETRY_DELAY_SECONDS

        for attempt in range(len(_RETRY_BACKOFF_SECONDS) + 1):
            try:
                resp = await self._http.post(
                    f"{self._base_url}/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self._timeout,
                )
            except httpx.TransportError as exc:
                last_exc = exc
                remaining = retry_deadline - time.monotonic()
                if attempt < len(_RETRY_BACKOFF_SECONDS) and remaining > 0:
                    delay = min(_compute_retry_delay(attempt), remaining)
                    await asyncio.sleep(delay)
                    continue
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Upstream LLM proxy unreachable. Please retry in a moment.",
                ) from exc

            if resp.status_code in {400, 402, 429}:
                body_lower = resp.text.lower()
                if "budget_exceeded" in body_lower or "budget has been exceeded" in body_lower:
                    raise BudgetExceededError("Tenant monthly/demo LiteLLM spend cap reached.")

            if resp.status_code in _TRANSIENT_STATUS_CODES:
                remaining = retry_deadline - time.monotonic()
                if attempt < len(_RETRY_BACKOFF_SECONDS) and remaining > 0:
                    delay = min(
                        _compute_retry_delay(attempt, resp.headers.get("retry-after")),
                        remaining,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=(
                        f"Upstream LLM provider is temporarily overloaded "
                        f"(HTTP {resp.status_code}). Please retry in a few seconds."
                    ),
                )

            resp.raise_for_status()
            return resp

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Upstream LLM request failed after retries.",
        ) from last_exc

    async def complete_structured(
        self,
        *,
        messages: list[dict[str, str]],
        virtual_key: str | None = None,
    ) -> LLMCompletionResult:
        """Call LiteLLM /v1/chat/completions and validate strict JSON via LLMChatOutput."""
        api_key = virtual_key or self._master_key
        resp = await self._post_chat_with_retry(
            api_key=api_key,
            payload={
                "model": self._chat_model,
                "messages": messages,
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
            },
        )
        data = _parse_json_envelope(resp)
        raw_content = _extract_choice_content(data)
        if not raw_content.strip():
            raise MalformedLLMOutputError("LLM returned empty content.", raw_content=raw_content)

        candidate_json = extract_json_payload(raw_content)
        try:
            parsed = LLMChatOutput.model_validate_json(candidate_json)
        except ValidationError as exc:
            raise MalformedLLMOutputError(
                f"Invalid structured JSON output: {exc.errors()[0]['msg']}",
                raw_content=raw_content,
            ) from exc

        usage = data.get("usage")
        return LLMCompletionResult(
            output=parsed,
            token_usage=usage if isinstance(usage, dict) else {},
            model=str(data.get("model") or self._chat_model),
        )

    async def complete_text(
        self,
        *,
        messages: list[dict[str, str]],
        virtual_key: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1400,
    ) -> tuple[str, dict[str, Any], str]:
        """Call LiteLLM /v1/chat/completions for fast plain-text Map extraction."""
        api_key = virtual_key or self._master_key
        resp = await self._post_chat_with_retry(
            api_key=api_key,
            payload={
                "model": self._chat_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        )
        data = _parse_json_envelope(resp)
        raw_content = _extract_choice_content(data)
        usage = data.get("usage")
        return (
            raw_content.strip(),
            usage if isinstance(usage, dict) else {},
            str(data.get("model") or self._chat_model),
        )
