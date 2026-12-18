"""Atomic Valkey fixed-window rate limiter for public widget endpoints."""

from fastapi import HTTPException, status
from redis.asyncio import Redis


async def enforce_valkey_rate_limit(
    valkey: Redis,
    *,
    scope_key: str,
    max_requests: int,
    window_seconds: int,
) -> None:
    """Increment counter in Valkey and raise HTTP 429 with Retry-After when exceeded."""
    redis_key = f"aabe:rl:{scope_key}"
    count = await valkey.incr(redis_key)
    if count == 1:
        await valkey.expire(redis_key, window_seconds)

    if count > max_requests:
        ttl = await valkey.ttl(redis_key)
        retry_after = max(int(ttl), 1)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please wait before sending another message.",
            headers={"Retry-After": str(retry_after)},
        )
