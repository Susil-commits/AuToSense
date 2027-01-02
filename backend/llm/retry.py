"""Shared retry helper for HTTP 429 and 5xx responses with exponential backoff + jitter."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import TypeVar

import httpx

T = TypeVar("T")

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def _extract_status_code(exc: BaseException) -> int | None:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    return None


def _extract_retry_after(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if not raw:
        return None
    try:
        val = float(raw)
        return max(0.0, min(val, 30.0))
    except (TypeError, ValueError):
        return None


def retry_with_backoff(
    fn: Callable[[], T],
    *,
    max_attempts: int = 4,
    base_delay: float = 0.5,
    max_delay: float = 12.0,
    sleep_fn: Callable[[float], None] | None = None,
    jitter_fn: Callable[[float, float], float] | None = None,
) -> T:
    """Execute `fn` with bounded exponential backoff + jitter on HTTP 429/5xx errors.

    Honors numeric `Retry-After` headers when present (capped at 30s).
    Non-retryable errors (e.g. 400, 401, 403, 404, ValueError) fail immediately.
    """
    sleeper = sleep_fn if sleep_fn is not None else time.sleep
    jitter = jitter_fn if jitter_fn is not None else random.uniform
    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            status = _extract_status_code(exc)
            is_retryable_status = status in RETRYABLE_STATUS_CODES
            is_transient_net = isinstance(
                exc, (httpx.ConnectTimeout, httpx.ReadTimeout, httpx.RemoteProtocolError)
            )
            if attempt >= max_attempts or not (is_retryable_status or is_transient_net):
                raise

            retry_after = _extract_retry_after(exc)
            if retry_after is not None:
                delay = retry_after
            else:
                exp = min(max_delay, base_delay * (2 ** (attempt - 1)))
                delay = exp + jitter(0.0, min(0.5, exp * 0.25))
            sleeper(delay)

    assert last_exc is not None
    raise last_exc
