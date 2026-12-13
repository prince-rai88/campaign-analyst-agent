"""Tests for provider configuration, error classification, failover, pacing, and capability gating."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from campaign_analyst.config import parse_provider_chain
from campaign_analyst.llm import (
    AllProvidersExhaustedError,
    AuthError,
    InvalidRequestError,
    LLMClient,
    LLMMessage,
    LLMResponse,
    QuotaExhaustedError,
    RateLimitError,
    TemporaryServerError,
    UsageLedger,
    supports_tools,
    supports_vision,
)
from campaign_analyst.llm.providers import TokenBudgetLimiter


class TestProvidersAndFailover(unittest.TestCase):
    def test_parse_provider_chain_rejects_unsupported_providers(self) -> None:
        chain = parse_provider_chain("gemini:gemini-3.7-flash,groq:openai/gpt-oss-120b,mistral:mistral-small-latest")
        self.assertEqual(
            chain,
            [
                ("gemini", "gemini-3.7-flash"),
                ("groq", "openai/gpt-oss-120b"),
                ("mistral", "mistral-small-latest"),
            ],
        )
        with self.assertRaises(ValueError):
            parse_provider_chain("local:some-model")

    def test_http_error_classification_and_secret_redaction(self) -> None:
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "SECRET_GEM_999", "GROQ_API_KEY": "SECRET_GROQ_888", "MISTRAL_API_KEY": "SECRET_MIST_777"},
        ):
            client = LLMClient()

            e_quota = client.classify_http_error(
                provider="gemini", model="gemini-3.5-flash-lite", status_code=429, err_body="GenerateRequestsPerDay SECRET_GEM_999"
            )
            self.assertIsInstance(e_quota, QuotaExhaustedError)
            self.assertNotIn("SECRET_GEM_999", str(e_quota))

            e_bill = client.classify_http_error(
                provider="mistral", model="mistral-small-latest", status_code=402, err_body="billing_no_api_budget_configured"
            )
            self.assertIsInstance(e_bill, QuotaExhaustedError)
            self.assertEqual(e_bill.scope, "provider")

            e_auth = client.classify_http_error(
                provider="groq", model="openai/gpt-oss-120b", status_code=401, err_body="bad key SECRET_GROQ_888"
            )
            self.assertIsInstance(e_auth, AuthError)
            self.assertNotIn("SECRET_GROQ_888", str(e_auth))

            e_rate = client.classify_http_error(
                provider="groq",
                model="openai/gpt-oss-120b",
                status_code=429,
                err_body="rate limit",
                headers={"x-ratelimit-reset-tokens": "12.5s"},
            )
            self.assertIsInstance(e_rate, RateLimitError)
            self.assertAlmostEqual(e_rate.retry_after_s or 0.0, 12.5, places=2)

            self.assertIsInstance(
                client.classify_http_error(provider="gemini", model="m", status_code=503, err_body="down"),
                TemporaryServerError,
            )
            self.assertIsInstance(
                client.classify_http_error(provider="groq", model="m", status_code=400, err_body="bad"),
                InvalidRequestError,
            )

    def test_failover_cascade_and_capability_gating(self) -> None:
        self.assertFalse(supports_vision("groq", "openai/gpt-oss-120b"))
        self.assertTrue(supports_tools("groq", "openai/gpt-oss-120b"))
        self.assertTrue(supports_vision("groq", "qwen/qwen3.8-27b"))
        self.assertFalse(supports_tools("groq", "qwen/qwen3.8-27b"))

        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "g", "GROQ_API_KEY": "q", "MISTRAL_API_KEY": "m"}),
            tempfile.TemporaryDirectory() as td,
        ):
            ledger = UsageLedger(Path(td) / "usage.jsonl")
            client = LLMClient(
                provider_chain=[
                    ("gemini", "gemini-3.7-flash"),
                    ("groq", "openai/gpt-oss-120b"),
                    ("groq", "qwen/qwen3.8-27b"),
                    ("mistral", "mistral-small-latest"),
                ],
                rate_limit_max_wait_s=0.0,
                ledger=ledger,
            )

            seen: list[tuple[str, str]] = []

            def mock_dispatch(prov, mod, messages, **kwargs):
                seen.append((prov, mod))
                if prov == "gemini":
                    raise QuotaExhaustedError("daily cap", provider=prov, model=mod, status_code=429, category="quota_exhausted")
                if prov == "groq" and mod == "openai/gpt-oss-120b":
                    return LLMResponse(prov, mod, '{"ok": true}', [], 10, 5, 0, 0.1)
                if prov == "groq" and mod == "qwen/qwen3.8-27b":
                    return LLMResponse(prov, mod, '{"vision": "red"}', [], 20, 8, 0, 0.1)
                raise QuotaExhaustedError("billing required", provider=prov, model=mod, status_code=402, category="quota_exhausted", scope="provider")

            client._dispatch = mock_dispatch

            r1 = client.chat(
                [LLMMessage(role="user", content="plan")],
                tools=[{"type": "function", "function": {"name": "t"}}],
                request_id="r1",
            )
            self.assertEqual(r1.model, "openai/gpt-oss-120b")

            seen.clear()
            r2 = client.chat([LLMMessage(role="user", content="see", images_b64=["AAAA"])], request_id="r2")
            self.assertEqual(r2.model, "qwen/qwen3.8-27b")
            self.assertEqual(seen, [("groq", "qwen/qwen3.8-27b")])

            client.mark_exhausted("groq", "openai/gpt-oss-120b")
            with self.assertRaises(AllProvidersExhaustedError):
                client.chat(
                    [LLMMessage(role="user", content="plan")],
                    tools=[{"type": "function", "function": {"name": "t"}}],
                    request_id="r3",
                )

    def test_token_budget_limiter_preflight_ceiling(self) -> None:
        lim = TokenBudgetLimiter(default_tpm=8000)
        capped = lim.acquire("m", provider="groq", model="m", est_prompt_tokens=6800, requested_max_tokens=1536, max_wait_s=5.0)
        self.assertEqual(capped, 1080)
        with self.assertRaises(RateLimitError) as ctx:
            lim.acquire("m", provider="groq", model="m", est_prompt_tokens=7600, requested_max_tokens=1536, max_wait_s=5.0)
        self.assertEqual(ctx.exception.status_code, 413)


if __name__ == "__main__":
    unittest.main()
