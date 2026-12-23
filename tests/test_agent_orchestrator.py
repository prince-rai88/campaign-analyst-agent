"""End-to-end orchestration test driving CampaignAnalystAgent with a scripted LLM stub."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from campaign_analyst.agent import CampaignAnalystAgent
from campaign_analyst.analysis import BudgetOptimizer, CampaignAnalyzer, CreativeAnalyzer
from campaign_analyst.data import CampaignRepository
from campaign_analyst.llm import LLMClient, LLMResponse, ToolCall, UsageLedger
from campaign_analyst.tools import ToolRegistry
from campaign_analyst.validation import PlanValidator


SAMPLE_DATA_DIR = Path(__file__).resolve().parent.parent / "examples" / "sample_campaign"


class TestAgentOrchestrator(unittest.TestCase):
    def test_agent_end_to_end_with_scripted_turns(self) -> None:
        repo = CampaignRepository(SAMPLE_DATA_DIR)
        analyzer = CampaignAnalyzer(repo)
        optimizer = BudgetOptimizer(analyzer)

        turns = [
            LLMResponse(
                provider="gemini",
                model="gemini-3.7-flash",
                content="",
                tool_calls=[ToolCall("c1", "get_campaign_context", {"request_id": "req_01"})],
                prompt_tokens=100,
                output_tokens=15,
                thinking_tokens=0,
                wall_s=0.1,
            ),
            LLMResponse(
                provider="gemini",
                model="gemini-3.7-flash",
                content="",
                tool_calls=[
                    ToolCall(
                        "c2",
                        "optimize_budget_plan",
                        {
                            "request_id": "req_01",
                            "eligible_candidates": [
                                {"ad_id": "ad_clean_product", "scope_id": "scope_us_east"},
                                {"ad_id": "ad_search_text", "scope_id": "scope_ca_all"},
                            ],
                            "excluded_candidates": [],
                        },
                    )
                ],
                prompt_tokens=200,
                output_tokens=25,
                thinking_tokens=0,
                wall_s=0.1,
            ),
            LLMResponse(
                provider="gemini",
                model="gemini-3.7-flash",
                content=json.dumps({
                    "creative_recommendations_json": [
                        {
                            "ad_variant_id": "ad_promo_banner",
                            "element": "promotional banner overlay",
                            "proposed_change": "Remove 40% OFF overlay to comply with US East full-price limit.",
                            "source_id": "lim_01",
                        }
                    ],
                    "comparisons_json": [
                        {
                            "status": "analyzed",
                            "comparison_id": "ab_01",
                            "arms": ["ad_clean_product", "ad_promo_banner"],
                            "varied": ["banner overlay"],
                            "held_fixed": ["audience", "placement", "copy"],
                            "finding": "ad_promo_banner failed US East policy despite lower CPO; fund ad_clean_product.",
                        }
                    ],
                    "evidence_refs_json": [
                        {"source_id": "out_01", "detail": "25 orders at $4.00 CPO in US East"},
                        {"source_id": "lim_01", "detail": "Promo banner blocked ($0 cap)"},
                        {"source_id": "lim_02", "detail": "Canada search capped at $80"},
                    ],
                    "rationale": "Allocated $120 to ad_clean_product in US East and $80 to ad_search_text in Canada while respecting caps and 6% return limit.",
                }),
                tool_calls=[],
                prompt_tokens=250,
                output_tokens=90,
                thinking_tokens=0,
                wall_s=0.2,
            ),
        ]

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ledger = UsageLedger(tmp / "usage.jsonl")
            llm = LLMClient(provider_chain=[("gemini", "gemini-3.7-flash")], ledger=ledger)
            llm._dispatch = lambda *args, **kwargs: turns.pop(0)

            creative = CreativeAnalyzer(repo, llm_client=llm)
            registry = ToolRegistry(repo, analyzer, creative, optimizer)
            traces_dir = tmp / "traces"
            agent = CampaignAnalystAgent(llm=llm, registry=registry, traces_dir=traces_dir)

            row = agent.analyze_request("req_01")
            allocs = json.loads(row["allocations_json"])
            self.assertEqual(sum(a["allocation_usd"] for a in allocs), 200)
            self.assertEqual(row["unallocated_budget_usd"], "0")
            self.assertTrue((traces_dir / "req_01.json").exists())

            validator = PlanValidator(repo, analyzer)
            audit = validator.validate_row("req_01", row, traces_dir=traces_dir)
            self.assertEqual(audit["verdict"], "PASS", audit)
            self.assertEqual(ledger.summarize(1)["requests_by_provider"], {"gemini": 1})

    def test_cli_version_flag(self) -> None:
        from campaign_analyst import __version__
        from campaign_analyst.cli import parse_args

        with self.assertRaises(SystemExit) as ctx:
            parse_args(["--version"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertEqual(__version__, "0.1.0")

    def test_cli_list_requests(self) -> None:
        import contextlib
        import io
        from campaign_analyst.cli import main

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["--data-dir", str(SAMPLE_DATA_DIR), "--list-requests"])
        self.assertEqual(code, 0)
        lines = [line.strip() for line in buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(
            lines,
            ["req_01 (northstar_q4 2026-11-15)", "req_02 (northstar_q4 2026-11-15)"],
        )

    def test_cli_list_requests_json(self) -> None:
        import contextlib
        import io
        from campaign_analyst.cli import main

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["--data-dir", str(SAMPLE_DATA_DIR), "--list-requests", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual([row["request_id"] for row in payload], ["req_01", "req_02"])
        self.assertEqual(payload[0]["as_of"], "2026-11-15")
        self.assertEqual(payload[0]["budget_usd"], "200")


if __name__ == "__main__":
    unittest.main()
