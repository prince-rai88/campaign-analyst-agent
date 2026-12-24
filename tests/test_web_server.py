"""HTTP integration tests for the Campaign Analyst AI web server and static dashboard."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path
import unittest
from unittest.mock import patch

from campaign_analyst.llm import LLMClient, LLMResponse, ToolCall
from campaign_analyst.web.server import WebAppState, make_handler
from http.server import ThreadingHTTPServer


SAMPLE_DATA_DIR = Path(__file__).resolve().parent.parent / "examples" / "sample_campaign"


class TestWebServer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        tmp_path = Path(self.tmp.name)
        self.state = WebAppState(
            SAMPLE_DATA_DIR,
            traces_dir=tmp_path / "traces",
            cache_dir=tmp_path / "cache",
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.state))
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def _get(self, path: str) -> tuple[int, str, bytes]:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=5) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()

    def _post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_static_pages_and_media_serving(self) -> None:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/health", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get("Cache-Control"), "no-store")
            self.assertEqual(json.loads(resp.read()), {"status": "ok"})

        code, ctype, body = self._get("/")
        self.assertEqual(code, 200)
        self.assertIn("text/html", ctype)
        self.assertIn(b"Campaign Analyst AI", body)

        code_js, _, _ = self._get("/static/app.js")
        self.assertEqual(code_js, 200)

        code_img, ctype_img, img_bytes = self._get("/api/media/media/northstar_clean.jpg")
        self.assertEqual(code_img, 200)
        self.assertIn("image/jpeg", ctype_img)
        self.assertGreater(len(img_bytes), 500)

    def test_requests_context_and_deterministic_preview(self) -> None:
        _, _, reqs_raw = self._get("/api/requests")
        reqs = json.loads(reqs_raw)["requests"]
        self.assertEqual([r["request_id"] for r in reqs], ["req_01", "req_02"])

        _, _, prev_raw = self._get("/api/preview?request_id=req_01")
        prev = json.loads(prev_raw)
        self.assertEqual(prev["mode"], "deterministic_preview")
        self.assertEqual(prev["optimization"]["unallocated_budget_usd"], 0)
        self.assertEqual(len(prev["optimization"]["allocations_json"]), 2)

    def test_analyze_endpoint_with_mocked_llm(self) -> None:
        turns = [
            LLMResponse(
                "gemini", "gemini-3.7-flash", "",
                [ToolCall("t1", "get_campaign_context", {"request_id": "req_01"})],
                100, 10, 0, 0.1,
            ),
            LLMResponse(
                "gemini", "gemini-3.7-flash", "",
                [ToolCall("t2", "optimize_budget_plan", {
                    "request_id": "req_01",
                    "eligible_candidates": [
                        {"ad_id": "ad_clean_product", "scope_id": "scope_us_east"},
                        {"ad_id": "ad_search_text", "scope_id": "scope_ca_all"},
                    ],
                })],
                150, 20, 0, 0.1,
            ),
            LLMResponse(
                "gemini", "gemini-3.7-flash",
                json.dumps({
                    "creative_recommendations_json": [],
                    "comparisons_json": [
                        {
                            "status": "analyzed",
                            "comparison_id": "ab_01",
                            "arms": ["ad_clean_product", "ad_promo_banner"],
                            "varied": ["banner"],
                            "held_fixed": ["audience"],
                            "finding": "Fund ad_clean_product.",
                        }
                    ],
                    "evidence_refs_json": [{"source_id": "out_01", "detail": "25 orders"}],
                    "rationale": "Allocated $120 to East and $80 to Canada within limits.",
                }),
                [], 200, 40, 0, 0.1,
            ),
        ]

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            llm = LLMClient(provider_chain=[("gemini", "gemini-3.7-flash")], ledger=self.state.ledger)
            llm._dispatch = lambda *a, **kw: turns.pop(0)
            with patch.object(self.state, "build_llm", return_value=llm):
                status, data = self._post_json("/api/analyze", {"request_id": "req_01"})
                self.assertEqual(status, 200)
                self.assertEqual(data["mode"], "agent")
                self.assertEqual(data["validation"]["verdict"], "PASS")
                self.assertEqual(data["recommendation"]["unallocated_budget_usd"], 0)

    def test_web_cli_version_flag(self) -> None:
        from campaign_analyst.web.server import main

        with self.assertRaises(SystemExit) as ctx:
            main(["--version"])
        self.assertEqual(ctx.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
