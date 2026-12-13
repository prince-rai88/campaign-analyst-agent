"""Cloud API provider client with configurable failover, rate-limit pacing, and explicit error taxonomy."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

from ..config import (
    CLOUD_API_PROVIDERS,
    DEFAULT_PROVIDER_CHAIN,
    GROQ_DEFAULT_BASE_URL,
    MISTRAL_DEFAULT_BASE_URL,
    OPENAI_DEFAULT_BASE_URL,
)
from .usage import UsageLedger


def supports_vision(provider: str, model: str) -> bool:
    """Return True only when the target cloud endpoint accepts multimodal image inputs."""
    p = provider.lower().strip()
    m = model.lower().strip()
    if p == "gemini":
        return True
    if p == "groq":
        return any(tok in m for tok in ("qwen3.8", "llama-4", "vision"))
    if p == "mistral":
        return any(tok in m for tok in ("pixtral", "mistral-small", "mistral-medium", "ministral"))
    if p == "openai_compat":
        return True
    return False


def supports_tools(provider: str, model: str) -> bool:
    """Return True when the cloud endpoint reliably executes multi-tool schema calling."""
    p = provider.lower().strip()
    m = model.lower().strip()
    if p == "groq" and "qwen3.8" in m:
        return False
    return p in CLOUD_API_PROVIDERS


def _parse_duration_s(raw: Optional[str]) -> Optional[float]:
    """Parse HTTP Retry-After or Groq rate-limit reset durations (e.g. `1m26.4s`, `30.78s`)."""
    if not raw:
        return None
    s = raw.strip().lower()
    if not s:
        return None
    try:
        return max(0.0, float(s))
    except ValueError:
        pass
    total = 0.0
    matched = False
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", s):
        matched = True
        val = float(num)
        if unit == "ms":
            total += val / 1000.0
        elif unit == "s":
            total += val
        elif unit == "m":
            total += val * 60.0
        elif unit == "h":
            total += val * 3600.0
    return total if matched else None


class LLMError(RuntimeError):
    """Structured error carrying provider, model, HTTP status code, and category."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        model: str = "",
        status_code: Optional[int] = None,
        category: str = "unknown",
        retry_after_s: Optional[float] = None,
        scope: str = "endpoint",  # "endpoint" | "provider"
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.status_code = status_code
        self.category = category
        self.retry_after_s = retry_after_s
        self.scope = scope


class QuotaExhaustedError(LLMError):
    """Daily/monthly quota or billing budget exhausted; do not retry during this run."""


class AuthError(LLMError):
    """Authentication or authorization failure (HTTP 401/403 or invalid API key)."""


class RateLimitError(LLMError):
    """Transient RPM/TPM rate limit or single-request token ceiling exceeded."""


class TemporaryServerError(LLMError):
    """Transient 5xx server failure, network timeout, or connection reset."""


class InvalidRequestError(LLMError):
    """HTTP 400/404/422 invalid payload, unknown model, or malformed tool/JSON output."""


class AllProvidersExhaustedError(LLMError):
    """All configured cloud API endpoints are exhausted or unavailable."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMMessage:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str = ""
    images_b64: list[str] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: Optional[str] = None
    tool_name: Optional[str] = None
    raw_provider_parts: Optional[list[dict[str, Any]]] = None


@dataclass
class LLMResponse:
    provider: str
    model: str
    content: str
    tool_calls: list[ToolCall]
    prompt_tokens: int
    output_tokens: int
    thinking_tokens: int
    wall_s: float
    raw_provider_parts: Optional[list[dict[str, Any]]] = None


class SlidingWindowLimiter:
    """Thread-safe RPM limiter to smooth out burst traffic against free-tier APIs."""

    def __init__(self, rpm: int) -> None:
        self.rpm = max(1, rpm)
        self._lock = threading.Lock()
        self._timestamps: deque[float] = deque()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                while self._timestamps and now - self._timestamps[0] >= 60.5:
                    self._timestamps.popleft()
                if len(self._timestamps) < self.rpm:
                    self._timestamps.append(now)
                    return
                sleep_for = 60.5 - (now - self._timestamps[0])
            time.sleep(max(0.1, min(sleep_for, 5.0)))


class TokenBudgetLimiter:
    """Header-synchronized TPM pacer to prevent HTTP 413/429 bursts on token-capped endpoints."""

    def __init__(self, default_tpm: int = 8000) -> None:
        self.default_tpm = max(1000, default_tpm)
        self._lock = threading.Lock()
        self._state: dict[str, dict[str, Any]] = {}

    def _entry(self, key: str) -> dict[str, Any]:
        return self._state.setdefault(
            key,
            {"limit": self.default_tpm, "remaining": self.default_tpm, "reset_at": 0.0, "waiters": 0},
        )

    def update_from_headers(self, key: str, headers: Optional[dict[str, str]]) -> None:
        if not headers:
            return
        hdrs = {k.lower(): v for k, v in headers.items()}
        with self._lock:
            st = self._entry(key)
            if hdrs.get("x-ratelimit-limit-tokens"):
                try:
                    st["limit"] = max(1000, int(float(hdrs["x-ratelimit-limit-tokens"])))
                except ValueError:
                    pass
            if hdrs.get("x-ratelimit-remaining-tokens"):
                try:
                    st["remaining"] = max(0, int(float(hdrs["x-ratelimit-remaining-tokens"])))
                except ValueError:
                    pass
            reset_s = _parse_duration_s(hdrs.get("x-ratelimit-reset-tokens") or hdrs.get("retry-after"))
            if reset_s is not None:
                st["reset_at"] = max(st["reset_at"], time.monotonic() + reset_s)

    def acquire(
        self,
        key: str,
        *,
        provider: str,
        model: str,
        est_prompt_tokens: int,
        requested_max_tokens: int,
        max_wait_s: float,
        allow_wait: bool = True,
    ) -> int:
        while True:
            wait_s = 0.0
            with self._lock:
                st = self._entry(key)
                limit = int(st["limit"])
                now = time.monotonic()
                if now >= st["reset_at"]:
                    st["remaining"] = limit

                headroom = limit - est_prompt_tokens - 120
                if headroom < 384:
                    raise RateLimitError(
                        f"{provider} {model} estimated prompt ({est_prompt_tokens} tok) exceeds {limit} TPM ceiling",
                        provider=provider,
                        model=model,
                        status_code=413,
                        category="rate_limit",
                        retry_after_s=None,
                    )

                safe_max_tokens = min(requested_max_tokens, headroom)
                est_needed = est_prompt_tokens + min(safe_max_tokens, 550)
                if st["remaining"] >= est_needed:
                    st["remaining"] = max(0, st["remaining"] - est_needed)
                    return safe_max_tokens

                wait_s = max(0.5, st["reset_at"] - now + 0.5) if st["reset_at"] > now else 15.0
                if not allow_wait or wait_s > max_wait_s or (st["waiters"] > 0 and wait_s > 8.0):
                    raise RateLimitError(
                        f"{provider} {model} TPM window cooling down ({st['remaining']}/{limit} rem, reset in {wait_s:.1f}s)",
                        provider=provider,
                        model=model,
                        status_code=429,
                        category="rate_limit",
                        retry_after_s=wait_s,
                    )
                st["waiters"] += 1

            try:
                time.sleep(wait_s)
            finally:
                with self._lock:
                    st = self._entry(key)
                    st["waiters"] = max(0, st["waiters"] - 1)
                    if time.monotonic() >= st["reset_at"]:
                        st["remaining"] = st["limit"]


def _to_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Convert JSON Schema types (including nullable lists) to Gemini OpenAPI schema format."""
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    type_map = {
        "object": "OBJECT",
        "string": "STRING",
        "number": "NUMBER",
        "integer": "INTEGER",
        "boolean": "BOOLEAN",
        "array": "ARRAY",
    }
    for k, v in schema.items():
        if k == "type":
            if isinstance(v, str):
                out[k] = type_map.get(v.lower(), v.upper())
            elif isinstance(v, list):
                non_null = [t for t in v if isinstance(t, str) and t.lower() != "null"]
                if non_null:
                    out[k] = type_map.get(non_null[0].lower(), non_null[0].upper())
                if any(isinstance(t, str) and t.lower() == "null" for t in v):
                    out["nullable"] = True
        elif k == "properties" and isinstance(v, dict):
            out[k] = {pk: _to_gemini_schema(pv) for pk, pv in v.items()}
        elif k == "items" and isinstance(v, dict):
            out[k] = _to_gemini_schema(v)
        elif k in ("description", "required", "enum"):
            out[k] = v
    return out


class LLMClient:
    """Unified cloud API client with configurable ordered fallback across Gemini, Groq, and Mistral."""

    def __init__(
        self,
        *,
        provider_chain: Optional[list[tuple[str, str]]] = None,
        gemini_rpm: int = 14,
        groq_rpm: int = 25,
        mistral_rpm: int = 25,
        groq_tpm: int = 8000,
        rate_limit_max_wait_s: float = 62.0,
        ledger: Optional[UsageLedger] = None,
    ) -> None:
        raw_chain = provider_chain if provider_chain else list(DEFAULT_PROVIDER_CHAIN)
        self.provider_chain: list[tuple[str, str]] = []
        for prov, mod in raw_chain:
            pair = (prov.lower().strip(), mod.strip())
            if pair[0] not in CLOUD_API_PROVIDERS:
                raise ValueError(f"Unsupported provider `{pair[0]}`; only {sorted(CLOUD_API_PROVIDERS)} are allowed.")
            if pair[1] and pair not in self.provider_chain:
                self.provider_chain.append(pair)

        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.groq_base_url = os.getenv("GROQ_BASE_URL", GROQ_DEFAULT_BASE_URL).rstrip("/")
        self.mistral_api_key = os.getenv("MISTRAL_API_KEY", "").strip()
        self.mistral_base_url = os.getenv("MISTRAL_BASE_URL", MISTRAL_DEFAULT_BASE_URL).rstrip("/")
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.openai_base_url = os.getenv("OPENAI_BASE_URL", OPENAI_DEFAULT_BASE_URL).rstrip("/")

        self.rate_limit_max_wait_s = max(0.0, float(rate_limit_max_wait_s))
        self.ledger = ledger
        self._rpm_defaults = {"gemini": gemini_rpm, "groq": groq_rpm, "mistral": mistral_rpm}
        self._limiters: dict[str, SlidingWindowLimiter] = {}
        self._token_limiters: dict[str, TokenBudgetLimiter] = {
            "groq": TokenBudgetLimiter(default_tpm=groq_tpm),
        }
        self._state_lock = threading.Lock()
        self._exhausted_endpoints: set[tuple[str, str]] = set()
        self._exhausted_providers: set[str] = set()
        self._cooldowns: dict[tuple[str, str], float] = {}

    def _get_rpm_limiter(self, provider: str, model: str) -> Optional[SlidingWindowLimiter]:
        rpm = self._rpm_defaults.get(provider)
        if not rpm:
            return None
        key = f"{provider}:{model}"
        with self._state_lock:
            lim = self._limiters.get(key)
            if lim is None:
                lim = SlidingWindowLimiter(rpm)
                self._limiters[key] = lim
            return lim

    def _redact_secrets(self, text: str) -> str:
        out = text or ""
        for secret in (self.gemini_api_key, self.groq_api_key, self.mistral_api_key, self.openai_api_key):
            if secret:
                out = out.replace(secret, "REDACTED")
        return out

    def _has_credentials(self, provider: str) -> bool:
        if provider == "gemini":
            return bool(self.gemini_api_key)
        if provider == "groq":
            return bool(self.groq_api_key)
        if provider == "mistral":
            return bool(self.mistral_api_key)
        if provider == "openai_compat":
            return bool(self.openai_api_key)
        return False

    def has_any_available_endpoint(self) -> bool:
        with self._state_lock:
            for prov, mod in self.provider_chain:
                if not self._has_credentials(prov):
                    continue
                if prov in self._exhausted_providers or (prov, mod) in self._exhausted_endpoints:
                    continue
                return True
        return False

    def mark_exhausted(self, provider: str, model: Optional[str] = None, *, scope: str = "endpoint") -> None:
        with self._state_lock:
            if scope == "provider" or not model:
                self._exhausted_providers.add(provider)
            if model:
                self._exhausted_endpoints.add((provider, model))

    def _is_skipped(
        self,
        provider: str,
        model: str,
        *,
        needs_vision: bool,
        needs_tools: bool,
    ) -> Optional[str]:
        if provider not in CLOUD_API_PROVIDERS:
            return "unsupported_provider"
        if not self._has_credentials(provider):
            return "missing_credentials"
        if needs_vision and not supports_vision(provider, model):
            return "no_vision_support"
        if needs_tools and not supports_tools(provider, model):
            return "no_tool_support"
        with self._state_lock:
            if provider in self._exhausted_providers or (provider, model) in self._exhausted_endpoints:
                return "exhausted"
            cd = self._cooldowns.get((provider, model), 0.0)
            if cd > time.monotonic():
                return "cooldown"
        return None

    def _next_cooldown_wait_s(self, *, needs_vision: bool, needs_tools: bool) -> Optional[float]:
        now = time.monotonic()
        earliest: Optional[float] = None
        with self._state_lock:
            for prov, mod in self.provider_chain:
                if prov not in CLOUD_API_PROVIDERS or not self._has_credentials(prov):
                    continue
                if needs_vision and not supports_vision(prov, mod):
                    continue
                if needs_tools and not supports_tools(prov, mod):
                    continue
                if prov in self._exhausted_providers or (prov, mod) in self._exhausted_endpoints:
                    continue
                rem = max(0.0, self._cooldowns.get((prov, mod), 0.0) - now)
                if earliest is None or rem < earliest:
                    earliest = rem
        return earliest

    def _set_cooldown(self, provider: str, model: str, seconds: float) -> None:
        if seconds <= 0:
            return
        with self._state_lock:
            self._cooldowns[(provider, model)] = max(
                self._cooldowns.get((provider, model), 0.0),
                time.monotonic() + seconds,
            )

    def probe_provider(self, provider: str, model: str) -> dict[str, Any]:
        """Lightweight readiness check (zero-charge) before running a batch."""
        if provider not in CLOUD_API_PROVIDERS:
            return {"provider": provider, "model": model, "ready": False, "reason": "unsupported_provider"}
        if not self._has_credentials(provider):
            return {"provider": provider, "model": model, "ready": False, "reason": "missing_credentials"}
        try:
            self._dispatch(
                provider,
                model,
                [LLMMessage(role="user", content="Reply OK")],
                tools=None,
                json_mode=False,
                temperature=0.0,
                max_tokens=16,
                allow_rate_limit_wait=False,
            )
            return {"provider": provider, "model": model, "ready": True, "reason": "ok"}
        except QuotaExhaustedError as e:
            self.mark_exhausted(provider, model, scope=e.scope)
            return {"provider": provider, "model": model, "ready": False, "reason": f"{e.category} (HTTP {e.status_code})"}
        except AuthError as e:
            self.mark_exhausted(provider, model, scope="provider")
            return {"provider": provider, "model": model, "ready": False, "reason": f"auth_error (HTTP {e.status_code})"}
        except RateLimitError as e:
            if e.retry_after_s and e.retry_after_s > 0:
                self._set_cooldown(provider, model, min(e.retry_after_s, 65.0))
            return {"provider": provider, "model": model, "ready": True, "reason": f"cooldown ({e.retry_after_s or 'rpm'}s)"}
        except LLMError as e:
            if e.status_code == 404:
                self.mark_exhausted(provider, model, scope="endpoint")
            return {"provider": provider, "model": model, "ready": False, "reason": f"{e.category} (HTTP {e.status_code})"}
        except Exception as e:
            return {"provider": provider, "model": model, "ready": False, "reason": self._redact_secrets(str(e))[:160]}

    def chat(
        self,
        messages: list[LLMMessage],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        json_mode: bool = False,
        temperature: float = 0.1,
        max_tokens: int = 4096,
        provider_override: Optional[str] = None,
        model_override: Optional[str] = None,
        request_id: str = "unknown",
        stage: str = "agent",
    ) -> LLMResponse:
        if provider_override and model_override:
            prov_o = provider_override.lower().strip()
            if prov_o not in CLOUD_API_PROVIDERS:
                raise InvalidRequestError(
                    f"Unsupported provider `{prov_o}`; only {sorted(CLOUD_API_PROVIDERS)} are enabled.",
                    provider=prov_o,
                    model=model_override,
                    category="unsupported_provider",
                )
            candidates = [(prov_o, model_override.strip())]
        else:
            candidates = list(self.provider_chain)

        needs_vision = any(bool(m.images_b64) for m in messages)
        needs_tools = bool(tools)
        last_err: Optional[Exception] = None
        skipped_reasons: list[str] = []

        for cycle in range(2):
            skipped_reasons.clear()
            for prov, mod in candidates:
                if not (provider_override and model_override):
                    skip = self._is_skipped(prov, mod, needs_vision=needs_vision, needs_tools=needs_tools)
                    if skip:
                        skipped_reasons.append(f"{prov}:{mod}={skip}")
                        continue

                try:
                    resp = self._dispatch(
                        prov,
                        mod,
                        messages,
                        tools=tools,
                        json_mode=json_mode,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    if self.ledger:
                        self.ledger.record(
                            request_id=request_id,
                            stage=stage,
                            provider=resp.provider,
                            model=resp.model,
                            prompt_tokens=resp.prompt_tokens,
                            output_tokens=resp.output_tokens,
                            thinking_tokens=resp.thinking_tokens,
                            wall_s=resp.wall_s,
                            estimated_cost_usd=0.0,
                        )
                    return resp

                except (QuotaExhaustedError, AuthError) as e:
                    self.mark_exhausted(prov, mod, scope=e.scope)
                    last_err = e
                    if self.ledger:
                        self.ledger.record_fallback(
                            request_id=request_id,
                            stage=stage,
                            from_provider=prov,
                            from_model=mod,
                            error_category=e.category,
                            status_code=e.status_code,
                            detail=str(e),
                        )
                    continue

                except RateLimitError as e:
                    if e.retry_after_s and e.retry_after_s > 0:
                        self._set_cooldown(prov, mod, min(e.retry_after_s, 90.0))
                    last_err = e
                    if self.ledger:
                        self.ledger.record_fallback(
                            request_id=request_id,
                            stage=stage,
                            from_provider=prov,
                            from_model=mod,
                            error_category=e.category,
                            status_code=e.status_code,
                            detail=str(e),
                        )
                    continue

                except InvalidRequestError as e:
                    if e.status_code == 404:
                        self.mark_exhausted(prov, mod, scope="endpoint")
                    last_err = e
                    if self.ledger:
                        self.ledger.record_fallback(
                            request_id=request_id,
                            stage=stage,
                            from_provider=prov,
                            from_model=mod,
                            error_category=e.category,
                            status_code=e.status_code,
                            detail=str(e),
                        )
                    continue

                except (TemporaryServerError, LLMError, Exception) as e:
                    last_err = e
                    cat = e.category if isinstance(e, LLMError) else "unexpected_error"
                    code = e.status_code if isinstance(e, LLMError) else None
                    if self.ledger:
                        self.ledger.record_fallback(
                            request_id=request_id,
                            stage=stage,
                            from_provider=prov,
                            from_model=mod,
                            error_category=cat,
                            status_code=code,
                            detail=self._redact_secrets(str(e)),
                        )
                    continue

            if cycle == 0 and not (provider_override and model_override):
                cd_wait = self._next_cooldown_wait_s(needs_vision=needs_vision, needs_tools=needs_tools)
                if cd_wait is not None and 0.0 <= cd_wait <= self.rate_limit_max_wait_s:
                    time.sleep(max(1.0, cd_wait + 0.5))
                    continue
            break

        if not self.has_any_available_endpoint() or self._next_cooldown_wait_s(needs_vision=needs_vision, needs_tools=needs_tools) is None:
            raise AllProvidersExhaustedError(
                f"All configured API providers are exhausted or unavailable ({'; '.join(skipped_reasons)}): {last_err}",
                category="quota_exhausted",
            )
        if last_err is not None:
            raise RuntimeError(
                f"Request failed across available API backends ({'; '.join(skipped_reasons)}): {last_err}"
            ) from last_err
        raise AllProvidersExhaustedError(
            f"No eligible API backends available ({'; '.join(skipped_reasons)})",
            category="quota_exhausted",
        )

    def _dispatch(
        self,
        provider: str,
        model: str,
        messages: list[LLMMessage],
        *,
        tools: Optional[list[dict[str, Any]]],
        json_mode: bool,
        temperature: float,
        max_tokens: int,
        allow_rate_limit_wait: bool = True,
    ) -> LLMResponse:
        if provider not in CLOUD_API_PROVIDERS:
            raise InvalidRequestError(
                f"Unsupported provider `{provider}`.",
                provider=provider,
                model=model,
                category="unsupported_provider",
            )
        if provider == "gemini":
            return self._call_gemini(
                model,
                messages,
                tools=tools,
                json_mode=json_mode,
                temperature=temperature,
                max_tokens=max_tokens,
                allow_rate_limit_wait=allow_rate_limit_wait,
            )
        return self._call_openai_compat(
            model,
            messages,
            tools=tools,
            json_mode=json_mode,
            temperature=temperature,
            max_tokens=max_tokens,
            provider=provider,
            allow_rate_limit_wait=allow_rate_limit_wait,
        )

    def classify_http_error(
        self,
        *,
        provider: str,
        model: str,
        status_code: int,
        err_body: str,
        headers: Optional[dict[str, str]] = None,
    ) -> LLMError:
        clean_body = self._redact_secrets(err_body)
        low = clean_body.lower()
        hdrs = {k.lower(): v for k, v in (headers or {}).items()}
        retry_after = _parse_duration_s(hdrs.get("retry-after") or hdrs.get("x-ratelimit-reset-tokens"))

        if status_code in (401, 403) or "api_key_invalid" in low or "invalid_api_key" in low or "permission_denied" in low:
            return AuthError(
                f"{provider} {model} authentication failed (HTTP {status_code}): {clean_body[:240]}",
                provider=provider,
                model=model,
                status_code=status_code,
                category="auth",
                scope="provider",
            )

        if status_code == 402 or "billing_no_api_budget_configured" in low or "need a subscription" in low or "insufficient_quota" in low:
            return QuotaExhaustedError(
                f"{provider} {model} billing/subscription required (HTTP {status_code}): {clean_body[:240]}",
                provider=provider,
                model=model,
                status_code=status_code,
                category="quota_exhausted",
                scope="provider",
            )

        if status_code == 429:
            is_daily = any(
                tok in clean_body
                for tok in ("PerDay", "GenerateRequestsPerDay", "limit: 0", "RequestsPerDay", "TokensPerDay", "RPD", "TPD")
            ) or any(tok in low for tok in ("per day", "daily limit", "insufficient_quota"))
            if is_daily:
                return QuotaExhaustedError(
                    f"{provider} {model} daily/zero quota exhausted (HTTP 429): {clean_body[:240]}",
                    provider=provider,
                    model=model,
                    status_code=429,
                    category="quota_exhausted",
                    scope="endpoint",
                )
            if retry_after is None:
                m = re.search(r"try again in\s+([0-9.]+(?:ms|s|m|h))", low)
                if m:
                    retry_after = _parse_duration_s(m.group(1))
            return RateLimitError(
                f"{provider} {model} rate limited (HTTP 429): {clean_body[:240]}",
                provider=provider,
                model=model,
                status_code=429,
                category="rate_limit",
                retry_after_s=retry_after,
            )

        if status_code == 413 or "request too large" in low or ("tokens per minute" in low and "exceed" in low):
            return RateLimitError(
                f"{provider} {model} request exceeds TPM limit (HTTP {status_code}): {clean_body[:240]}",
                provider=provider,
                model=model,
                status_code=status_code,
                category="rate_limit",
                retry_after_s=None,
            )

        if status_code in (400, 404, 422):
            return InvalidRequestError(
                f"{provider} {model} invalid request (HTTP {status_code}): {clean_body[:260]}",
                provider=provider,
                model=model,
                status_code=status_code,
                category="invalid_request",
            )

        if status_code >= 500 or status_code == 408:
            return TemporaryServerError(
                f"{provider} {model} temporary server error (HTTP {status_code}): {clean_body[:240]}",
                provider=provider,
                model=model,
                status_code=status_code,
                category="temp_server",
            )

        return LLMError(
            f"{provider} {model} HTTP {status_code}: {clean_body[:240]}",
            provider=provider,
            model=model,
            status_code=status_code,
            category="http_error",
        )

    def _call_gemini(
        self,
        model: str,
        messages: list[LLMMessage],
        *,
        tools: Optional[list[dict[str, Any]]],
        json_mode: bool,
        temperature: float,
        max_tokens: int,
        allow_rate_limit_wait: bool = True,
    ) -> LLMResponse:
        if not self.gemini_api_key:
            raise AuthError("GEMINI_API_KEY is missing.", provider="gemini", model=model, status_code=401, category="auth", scope="provider")

        sys_parts = []
        contents: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "system":
                if m.content:
                    sys_parts.append({"text": m.content})
            elif m.role == "user":
                parts: list[dict[str, Any]] = []
                for b64 in m.images_b64:
                    parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})
                if m.content:
                    parts.append({"text": m.content})
                contents.append({"role": "user", "parts": parts})
            elif m.role == "assistant":
                if m.raw_provider_parts is not None:
                    contents.append({"role": "model", "parts": m.raw_provider_parts})
                else:
                    parts = []
                    if m.content:
                        parts.append({"text": m.content})
                    for tc in m.tool_calls:
                        parts.append({"functionCall": {"name": tc.name, "args": tc.arguments}})
                    contents.append({"role": "model", "parts": parts})
            elif m.role == "tool":
                try:
                    parsed_res = json.loads(m.content) if m.content else {}
                except Exception:
                    parsed_res = {"output": m.content}
                resp_part = {"functionResponse": {"name": m.tool_name or "tool", "response": {"result": parsed_res}}}
                if contents and contents[-1]["role"] == "user" and all("functionResponse" in p for p in contents[-1]["parts"]):
                    contents[-1]["parts"].append(resp_part)
                else:
                    contents.append({"role": "user", "parts": [resp_part]})

        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        # gemini-3.5-flash-lite rejects thinkingBudget=0 with HTTP 400; apply only on compatible Gemini 2.5/3.x models
        if ("gemini-3" in model or "gemini-2.5" in model) and "3.5-flash-lite" not in model:
            tb = os.getenv("GEMINI_THINKING_BUDGET", "0").strip()
            if tb:
                body["generationConfig"]["thinkingConfig"] = {"thinkingBudget": int(tb)}
        if sys_parts:
            body["systemInstruction"] = {"parts": sys_parts}
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"
        if tools:
            decls = [
                {
                    "name": t["function"]["name"],
                    "description": t["function"].get("description", ""),
                    "parameters": _to_gemini_schema(t["function"].get("parameters", {"type": "object", "properties": {}})),
                }
                for t in tools
            ]
            body["tools"] = [{"functionDeclarations": decls}]

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={self.gemini_api_key}"
        max_attempts = 3 if allow_rate_limit_wait else 1
        retried_no_tb = False
        for attempt in range(max_attempts):
            lim = self._get_rpm_limiter("gemini", model)
            if lim:
                lim.acquire()
            req = urllib.request.Request(
                url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                wall_s = time.perf_counter() - t0
                cand = (data.get("candidates") or [{}])[0]
                parts = cand.get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                tcalls = [
                    ToolCall(id=f"call_{idx}", name=p["functionCall"]["name"], arguments=p["functionCall"].get("args", {}))
                    for idx, p in enumerate(parts)
                    if "functionCall" in p
                ]
                um = data.get("usageMetadata", {})
                return LLMResponse(
                    provider="gemini",
                    model=model,
                    content=text,
                    tool_calls=tcalls,
                    prompt_tokens=um.get("promptTokenCount", 0),
                    output_tokens=um.get("candidatesTokenCount", 0),
                    thinking_tokens=um.get("thoughtsTokenCount", 0),
                    wall_s=wall_s,
                    raw_provider_parts=parts,
                )
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")
                if e.code == 400 and not retried_no_tb and "thinkingConfig" in body["generationConfig"]:
                    retried_no_tb = True
                    body["generationConfig"].pop("thinkingConfig", None)
                    continue
                classified = self.classify_http_error(
                    provider="gemini",
                    model=model,
                    status_code=e.code,
                    err_body=err_body,
                    headers=dict(e.headers) if e.headers else None,
                )
                if isinstance(classified, (QuotaExhaustedError, AuthError, InvalidRequestError)):
                    raise classified
                if isinstance(classified, RateLimitError):
                    if allow_rate_limit_wait and attempt == 0 and classified.retry_after_s and classified.retry_after_s <= 6.0:
                        time.sleep(classified.retry_after_s + 0.5)
                        continue
                    if classified.retry_after_s is None:
                        classified.retry_after_s = 20.0
                    raise classified
                if isinstance(classified, TemporaryServerError) and attempt < max_attempts - 1:
                    time.sleep(min(10.0, 2.5 * (attempt + 1)))
                    continue
                raise classified
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt < max_attempts - 1:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise TemporaryServerError(
                    f"gemini {model} network error: {self._redact_secrets(str(e))}",
                    provider="gemini",
                    model=model,
                    category="temp_server",
                ) from e
        raise TemporaryServerError(f"gemini {model} exhausted retries", provider="gemini", model=model, category="temp_server")

    def _resolve_openai_endpoint(self, provider: str) -> tuple[str, str]:
        if provider == "groq":
            return self.groq_base_url, self.groq_api_key
        if provider == "mistral":
            return self.mistral_base_url, self.mistral_api_key
        return self.openai_base_url, self.openai_api_key

    def _call_openai_compat(
        self,
        model: str,
        messages: list[LLMMessage],
        *,
        tools: Optional[list[dict[str, Any]]],
        json_mode: bool,
        temperature: float,
        max_tokens: int,
        provider: str = "openai_compat",
        allow_rate_limit_wait: bool = True,
    ) -> LLMResponse:
        base_url, api_key = self._resolve_openai_endpoint(provider)
        if not api_key:
            raise AuthError(
                f"{provider} API key is missing.",
                provider=provider,
                model=model,
                status_code=401,
                category="auth",
                scope="provider",
            )

        omsgs: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "tool":
                tmsg: dict[str, Any] = {
                    "role": "tool",
                    "tool_call_id": m.tool_call_id or "call_0",
                    "content": m.content,
                }
                if provider != "mistral" and m.tool_name:
                    tmsg["name"] = m.tool_name
                omsgs.append(tmsg)
            elif m.role == "assistant" and m.tool_calls:
                omsgs.append({
                    "role": "assistant",
                    "content": m.content if m.content else ("" if provider == "mistral" else None),
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)},
                        }
                        for tc in m.tool_calls
                    ],
                })
            elif m.images_b64:
                parts: list[dict[str, Any]] = [{"type": "text", "text": m.content}]
                for b64 in m.images_b64:
                    parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                omsgs.append({"role": m.role, "content": parts})
            else:
                omsgs.append({"role": m.role, "content": m.content})

        body: dict[str, Any] = {
            "model": model,
            "messages": omsgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if provider == "groq" and "gpt-oss" in model.lower():
            body["reasoning_effort"] = "low"
        if tools:
            body["tools"] = tools
        if json_mode and not tools:
            body["response_format"] = {"type": "json_object"}

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "campaign-analyst-agent/1.0",
        }

        tpm_limiter = self._token_limiters.get(provider)
        max_attempts = 2 if allow_rate_limit_wait else 1
        retried_no_tools = False
        retried_tool_fix = False
        for attempt in range(max_attempts):
            payload_json = json.dumps(body)
            if tpm_limiter:
                est_prompt = max(32, int(len(payload_json) / 4.2) + 60)
                capped_max = tpm_limiter.acquire(
                    model,
                    provider=provider,
                    model=model,
                    est_prompt_tokens=est_prompt,
                    requested_max_tokens=body["max_tokens"],
                    max_wait_s=self.rate_limit_max_wait_s,
                    allow_wait=allow_rate_limit_wait,
                )
                if capped_max != body["max_tokens"]:
                    body["max_tokens"] = capped_max
                    payload_json = json.dumps(body)

            limiter = self._get_rpm_limiter(provider, model)
            if limiter:
                limiter.acquire()
            req = urllib.request.Request(
                f"{base_url}/chat/completions",
                data=payload_json.encode("utf-8"),
                headers=headers,
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    resp_hdrs = dict(resp.headers) if resp.headers else None
                    if tpm_limiter:
                        tpm_limiter.update_from_headers(model, resp_hdrs)
                    data = json.loads(resp.read().decode("utf-8"))
                wall_s = time.perf_counter() - t0
                choice = data["choices"][0]["message"]
                tcalls: list[ToolCall] = []
                for idx, tc in enumerate(choice.get("tool_calls") or []):
                    fn = tc["function"]
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            args = json.loads(raw_args) if raw_args.strip() else {}
                        except Exception:
                            args = {}
                    else:
                        args = raw_args or {}
                    tcalls.append(ToolCall(id=tc.get("id") or f"{provider}_{idx}", name=fn["name"], arguments=args))
                usage = data.get("usage", {})
                comp_details = usage.get("completion_tokens_details") or {}
                raw_comp = int(usage.get("completion_tokens", 0) or 0)
                reasoning_toks = int(comp_details.get("reasoning_tokens", 0) or 0)
                visible_output = max(0, raw_comp - reasoning_toks)
                return LLMResponse(
                    provider=provider,
                    model=model,
                    content=choice.get("content") or "",
                    tool_calls=tcalls,
                    prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                    output_tokens=visible_output,
                    thinking_tokens=reasoning_toks,
                    wall_s=wall_s,
                )
            except urllib.error.HTTPError as e:
                err_hdrs = dict(e.headers) if e.headers else None
                if tpm_limiter:
                    tpm_limiter.update_from_headers(model, err_hdrs)
                err_body = e.read().decode("utf-8", errors="replace")

                # Recover from GPT-OSS Harmony channel mismatch (`attempted to call tool 'json'`)
                if e.code == 400 and not retried_no_tools and "attempted to call tool 'json'" in err_body.lower():
                    try:
                        err_obj = json.loads(err_body).get("error", {})
                        fg = str(err_obj.get("failed_generation") or "").strip()
                        if fg.startswith("{"):
                            parsed_fg = json.loads(fg)
                            if isinstance(parsed_fg, dict) and "evidence_refs_json" in parsed_fg and "rationale" in parsed_fg:
                                return LLMResponse(
                                    provider=provider,
                                    model=model,
                                    content=json.dumps(parsed_fg, ensure_ascii=False),
                                    tool_calls=[],
                                    prompt_tokens=int(len(payload_json) / 4.2),
                                    output_tokens=int(len(fg) / 4.2),
                                    thinking_tokens=0,
                                    wall_s=time.perf_counter() - t0,
                                )
                    except Exception:
                        pass
                    if body.get("tools"):
                        retried_no_tools = True
                        body.pop("tools", None)
                        body["response_format"] = {"type": "json_object"}
                        continue
                elif e.code == 400 and not retried_tool_fix and "tool_use_failed" in err_body.lower():
                    retried_tool_fix = True
                    body["temperature"] = max(0.25, float(body.get("temperature", 0.1)))
                    continue

                classified = self.classify_http_error(
                    provider=provider,
                    model=model,
                    status_code=e.code,
                    err_body=err_body,
                    headers=err_hdrs,
                )
                if isinstance(classified, (QuotaExhaustedError, AuthError, InvalidRequestError)):
                    raise classified
                if isinstance(classified, RateLimitError):
                    wait_s = classified.retry_after_s
                    if (
                        allow_rate_limit_wait
                        and attempt < max_attempts - 1
                        and wait_s is not None
                        and 0.0 < wait_s <= self.rate_limit_max_wait_s
                    ):
                        time.sleep(wait_s + 0.5)
                        continue
                    raise classified
                if isinstance(classified, TemporaryServerError) and attempt < max_attempts - 1:
                    time.sleep(2.5 * (attempt + 1))
                    continue
                raise classified
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt < max_attempts - 1:
                    time.sleep(2.5)
                    continue
                raise TemporaryServerError(
                    f"{provider} {model} network error: {self._redact_secrets(str(e))}",
                    provider=provider,
                    model=model,
                    category="temp_server",
                ) from e
        raise TemporaryServerError(
            f"{provider} {model} exhausted retries", provider=provider, model=model, category="temp_server"
        )
