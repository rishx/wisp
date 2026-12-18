"""Batched LiteLLM Proxy embeddings client with 429 retryDelay backoff and query TTL cache."""

import asyncio
import logging
import re
import time
from collections import OrderedDict
from typing import Protocol

import httpx

from app.core.config import Settings

logger = logging.getLogger("wisp.embeddings")
_RETRYABLE_STATUS_CODES = {429, 502, 503, 504}
_GOOGLE_RETRY_RE = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')


class EmbeddingProvider(Protocol):
    model_name: str

    async def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class LiteLLMEmbeddingClient:
    """Calls LiteLLM Proxy /v1/embeddings in paced batches with 429 backoff and query caching."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient,
        *,
        max_retries: int = 6,
        inter_batch_delay_seconds: float = 4.0,
        query_cache_ttl_seconds: float = 3600.0,
        query_cache_max_entries: int = 512,
    ) -> None:
        self._base_url = settings.litellm_base_url.rstrip("/")
        self._api_key = settings.litellm_master_key.get_secret_value()
        self.model_name = settings.embedding_model
        self._expected_dims = settings.embedding_dimensions
        self._timeout = settings.embedding_timeout_seconds
        self._batch_size = settings.embedding_batch_size
        self._max_retries = max_retries
        self._inter_batch_delay = inter_batch_delay_seconds
        self._cache_ttl = query_cache_ttl_seconds
        self._cache_max = query_cache_max_entries
        self._query_cache: OrderedDict[str, tuple[float, list[float]]] = OrderedDict()
        self._http = http_client

    def _cache_get(self, key: str) -> list[float] | None:
        entry = self._query_cache.get(key)
        if entry is None:
            return None
        expires_at, vec = entry
        if time.monotonic() >= expires_at:
            self._query_cache.pop(key, None)
            return None
        self._query_cache.move_to_end(key)
        return vec

    def _cache_set(self, key: str, vec: list[float]) -> None:
        if self._cache_ttl <= 0 or self._cache_max <= 0:
            return
        self._query_cache[key] = (time.monotonic() + self._cache_ttl, vec)
        self._query_cache.move_to_end(key)
        while len(self._query_cache) > self._cache_max:
            self._query_cache.popitem(last=False)

    def _compute_retry_wait(self, resp: httpx.Response, attempt: int) -> float:
        retry_after = resp.headers.get("Retry-After")
        if retry_after:
            try:
                return min(float(retry_after) + 1.0, 65.0)
            except ValueError:
                pass
        body_match = _GOOGLE_RETRY_RE.search(resp.text)
        if body_match:
            return min(float(body_match.group(1)) + 2.0, 65.0)
        return min(5.0 * (2**attempt), 60.0)

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        for attempt in range(self._max_retries + 1):
            resp = await self._http.post(
                f"{self._base_url}/v1/embeddings",
                headers=headers,
                json={"model": self.model_name, "input": batch, "dimensions": self._expected_dims},
                timeout=self._timeout,
            )
            if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                wait_s = self._compute_retry_wait(resp, attempt)
                logger.warning(
                    "Embedding batch hit HTTP %s; retrying in %.1fs (attempt %d/%d)",
                    resp.status_code,
                    wait_s,
                    attempt + 1,
                    self._max_retries,
                )
                await asyncio.sleep(wait_s)
                continue

            resp.raise_for_status()
            payload = resp.json()
            data = sorted(payload["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in data]

            if len(vectors) != len(batch):
                raise ValueError(f"Expected {len(batch)} embeddings, received {len(vectors)}.")
            for vec in vectors:
                if len(vec) != self._expected_dims:
                    raise ValueError(
                        f"Embedding dim mismatch: expected {self._expected_dims}, got {len(vec)}."
                    )
            return vectors

        raise RuntimeError("Embedding batch failed after retries.")

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Cache single-query lookups and slice large document lists into paced batches."""
        if not texts:
            return []
        if len(texts) == 1:
            norm_key = " ".join(texts[0].strip().lower().split())
            cached = self._cache_get(norm_key)
            if cached is not None:
                return [cached]
            vec = (await self._embed_batch(texts))[0]
            self._cache_set(norm_key, vec)
            return [vec]

        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            if start > 0 and self._inter_batch_delay > 0:
                await asyncio.sleep(self._inter_batch_delay)
            batch = texts[start : start + self._batch_size]
            all_vectors.extend(await self._embed_batch(batch))
        return all_vectors
