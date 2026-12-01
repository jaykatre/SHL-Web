"""Gemini client wrapper, designed around failure.

The LLM is an *enhancement*, never a dependency: every method returns None (or ends
its stream early) instead of raising into the request, and callers fall back to the
non-LLM path. Free-tier Gemini really does fail: during development a flash-lite
call returned 503 "high demand", then a stream died with 504 halfway through an answer.

Resilience patterns (each one learned from a real failure):
- **Latency budget:** interactive calls use a short timeout and no backoff sleeps,
  so the user never waits 20 s for a fallback. Offline evaluation passes a longer
  timeout and patient retries.
- **Model fallback:** on 429/503/504, try the next model in the chain at once
  (it has separate capacity and quota) instead of sleeping and retrying the busy one.
- **Circuit breaker:** after N consecutive failures, skip the LLM for a cool-down,
  so during an outage each request fails fast instead of each paying a timeout.
- **Disk cache** keyed by (model chain, system prompt, prompt): repeat queries cost no
  quota, and evaluation is reproducible without a key. Only validated output is cached.
- **Partial streams:** a stream that dies midway raises StreamInterrupted, so callers
  can discard the half-written line instead of showing it.
- **Dead models:** a model can appear in the API's model list yet return
  404 "no longer available" (this happened to gemini-2.5-flash-lite). A 404 marks the
  model dead for the rest of the process, so it's never tried again.
- **Daily budget:** a public demo must never be able to drain the key's quota. After
  N API calls in a UTC day, LLM features switch off until midnight (retrieval keeps
  working). Cache hits are free and don't count.
- **Client-side rate limit:** a minimum interval between API calls keeps a burst
  (e.g. an evaluation run) under the free tier's requests-per-minute quota instead of
  hitting 429s. Cache hits don't count.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

_RETRYABLE_CODES = {408, 429, 500, 502, 503, 504}
MIN_API_TIMEOUT_S = 10.0  # Gemini API minimum request deadline


class StreamInterrupted(Exception):
    """The LLM stream failed after (possibly) producing some output."""


class ResponseCache:
    """A small JSON-file cache. Thread-safe, and written atomically via a temp file and rename."""

    def __init__(self, path: Path | None):
        self.path = path
        self._lock = threading.Lock()
        self._data: dict[str, str] = {}
        if path and path.exists():
            self._data = json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:24]

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def put(self, key: str, value: str) -> None:
        with self._lock:
            self._data[key] = value
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self._data, indent=0, ensure_ascii=False), "utf-8")
                tmp.replace(self.path)


class CircuitBreaker:
    """Closed (normal) -> open after `threshold` consecutive failures -> half-open after cooldown.

    While open, calls are skipped immediately. The first call after the cool-down is
    a probe: success closes the circuit, failure re-opens it.
    """

    def __init__(
        self, threshold: int = 3, cooldown_s: float = 60.0, clock: Callable = time.monotonic
    ):
        self.threshold, self.cooldown_s, self._clock = threshold, cooldown_s, clock
        self._failures = 0
        self._open_until = 0.0
        self._lock = threading.Lock()

    def allow(self) -> bool:
        return self._clock() >= self._open_until

    def record(self, ok: bool) -> None:
        with self._lock:
            if ok:
                self._failures = 0
                return
            self._failures += 1
            if self._failures >= self.threshold:
                self._open_until = self._clock() + self.cooldown_s
                log.warning("LLM circuit open for %.0fs after %d failures",
                            self.cooldown_s, self._failures)


def _is_retryable(e: Exception) -> bool:
    code = getattr(e, "code", None) or getattr(e, "status_code", None)
    return code in _RETRYABLE_CODES or "timeout" in type(e).__name__.lower()


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        models: list[str],
        timeout_s: float = 8.0,
        retries: int = 0,
        backoff_s: float = 2.0,
        cache_path: Path | None = None,
        breaker: CircuitBreaker | None = None,
        min_interval_s: float = 0.0,
        daily_budget: int | None = None,
    ):
        from google import genai
        from google.genai import types

        self._types = types
        self.models = models  # primary first, then fallbacks
        self.retries = retries  # extra full passes over the chain (0 = interactive)
        self.backoff_s = backoff_s
        self.cache = ResponseCache(cache_path)
        self.breaker = breaker or CircuitBreaker()
        self.min_interval_s = min_interval_s
        self._dead: set[str] = set()
        self._rate_lock = threading.Lock()
        self._last_call = 0.0
        self.daily_budget = daily_budget
        self._budget_day = ""
        self._calls_today = 0
        # The Gemini API rejects deadlines under 10 s with 400 INVALID_ARGUMENT (found in a live
        # smoke test: an 8 s budget silently disabled every LLM call). Clamp to the minimum.
        timeout_s = max(timeout_s, MIN_API_TIMEOUT_S)
        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000))
        )

    @property
    def model(self) -> str:
        return self.models[0]

    def _attempts(self) -> Iterator[str]:
        """Live models in the chain, repeated `retries` extra times with backoff between passes."""
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(self.backoff_s * 2 ** (attempt - 1))
            for model in self.models:
                if model not in self._dead:
                    if not self._spend():
                        return
                    self._throttle()
                    yield model

    def _spend(self) -> bool:
        """Count one API call against today's budget. False once the budget is used up."""
        if self.daily_budget is None:
            return True
        with self._rate_lock:
            today = time.strftime("%Y-%m-%d", time.gmtime())
            if today != self._budget_day:
                self._budget_day, self._calls_today = today, 0
            if self._calls_today >= self.daily_budget:
                return False
            self._calls_today += 1
            return True

    @property
    def budget_exhausted(self) -> bool:
        today = time.strftime("%Y-%m-%d", time.gmtime())
        return (
            self.daily_budget is not None
            and today == self._budget_day
            and self._calls_today >= self.daily_budget
        )

    def _throttle(self) -> None:
        if self.min_interval_s <= 0:
            return
        with self._rate_lock:
            wait = self.min_interval_s - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()

    def _handle_error(self, model: str, e: Exception) -> bool:
        """Log, update dead-model state, and return True if the next model is worth trying."""
        log.warning("Gemini %s failed: %s", model, str(e)[:160])
        code = getattr(e, "code", None) or getattr(e, "status_code", None)
        if code == 404:
            self._dead.add(model)
            log.warning("Model %s is unavailable (404); skipping it from now on", model)
            return True
        return _is_retryable(e)

    def generate_json(self, prompt: str, schema: type[T], system: str) -> T | None:
        """Structured output: Gemini is constrained to the schema; the result is re-validated."""
        key = ResponseCache.key(",".join(self.models), system, prompt, schema.__name__)
        raw = self.cache.get(key)
        if raw is None:
            if not self.breaker.allow() or self.budget_exhausted:
                return None
            config = self._types.GenerateContentConfig(
                system_instruction=system,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=schema,
            )
            for model in self._attempts():
                try:
                    raw = self._client.models.generate_content(
                        model=model, contents=prompt, config=config
                    ).text
                    break
                except Exception as e:
                    if not self._handle_error(model, e):
                        break
            self.breaker.record(ok=raw is not None)
            if raw is None:
                return None
        try:
            parsed = schema.model_validate_json(raw)
        except ValidationError as e:
            log.warning("Gemini returned invalid JSON for %s: %s", schema.__name__, e)
            return None
        self.cache.put(key, raw)  # only cache output that validated
        return parsed

    def stream_text(self, prompt: str, system: str, temperature: float = 0.2) -> Iterator[str]:
        """Yield text chunks as they arrive; cached responses replay as one chunk.

        Fails over to the next model only if nothing has been yielded yet; once output
        has gone out, switching models would splice two different answers together.
        Raises StreamInterrupted if the stream dies midway.
        """
        key = ResponseCache.key(",".join(self.models), system, prompt, "stream", str(temperature))
        if (cached := self.cache.get(key)) is not None:
            yield cached
            return
        if not self.breaker.allow() or self.budget_exhausted:
            return
        config = self._types.GenerateContentConfig(
            system_instruction=system, temperature=temperature
        )
        for model in self._attempts():
            parts: list[str] = []
            try:
                for chunk in self._client.models.generate_content_stream(
                    model=model, contents=prompt, config=config
                ):
                    if chunk.text:
                        parts.append(chunk.text)
                        yield chunk.text
            except Exception as e:
                if parts:
                    log.warning("Gemini stream %s died midway: %s", model, str(e)[:160])
                    self.breaker.record(ok=False)
                    raise StreamInterrupted(model) from e
                if self._handle_error(model, e):
                    continue
                break
            self.breaker.record(ok=True)
            if parts:
                self.cache.put(key, "".join(parts))
            return
        self.breaker.record(ok=False)


def make_client(settings, interactive: bool = True, cache_path: Path | None = None):
    """Build a client from settings, or None if no key is configured (LLM features off).

    interactive=True: short timeout, no backoff sleeps (a user is waiting).
    interactive=False: patient settings for offline evaluation.
    """
    if settings.gemini_api_key is None or not settings.gemini_api_key.get_secret_value():
        log.info("GEMINI_API_KEY not set: LLM features disabled, retrieval-only mode")
        return None
    models = [settings.gemini_model] + [
        m.strip() for m in settings.gemini_fallback_models.split(",") if m.strip()
    ]
    return GeminiClient(
        settings.gemini_api_key.get_secret_value(),
        models,
        timeout_s=settings.llm_timeout_s if interactive else 60.0,
        retries=0 if interactive else 3,
        backoff_s=2.0 if interactive else 10.0,
        cache_path=cache_path or settings.llm_cache_path,
        breaker=CircuitBreaker() if interactive else CircuitBreaker(threshold=10**6),
        min_interval_s=settings.llm_min_interval_s if interactive else 6.0,
        daily_budget=settings.llm_daily_budget if interactive else None,
    )
