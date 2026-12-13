"""Tests for deterministic budget optimization, constraint checks, and plan validation."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from campaign_analyst.analysis import BudgetOptimizer, CampaignAnalyzer
from campaign_analyst.data import CampaignRepository
from campaign_analyst.validation import PlanValidator, normalize_evidence_refs


SAMPLE_DATA_DIR = Path(__file__).resolve().parent.parent / "examples" / "sample_campaign"


class TestOptimizerAndValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = CampaignRepository(SAMPLE_DATA_DIR)
        self.analyzer = CampaignAnalyzer(self.repo)
        self.optimizer = BudgetOptimizer(self.analyzer)

    def test_optimizer_respects_scope_and_ad_caps(self) -> None:
        res = self.optimizer.optimize_and_verify(
            request_id="req_01",
            eligible_candidates=[
                {"ad_id": "ad_clean_product", "scope_id": "scope_us_east"},
                {"ad_id": "ad_search_text", "scope_id": "scope_ca_all"},
            ],
        )
        self.assertEqual(res["warnings"], [])
        self.assertEqual(
            res["allocations_json"],
            [
                {"ad_variant_id": "ad_clean_product", "scope": {"scope_id": "scope_us_east"}, "allocation_usd": 120},
                {"ad_variant_id": "ad_search_text", "scope": {"scope_id": "scope_ca_all"}, "allocation_usd": 80},
            ],
        )
        self.assertEqual(res["unallocated_budget_usd"], 0)

    def test_optimizer_flags_omitted_passing_candidates(self) -> None:
        res = self.optimizer.optimize_and_verify(
            request_id="req_01",
            eligible_candidates=[{"ad_id": "ad_clean_product", "scope_id": "scope_us_east"}],
            excluded_candidates=[],
        )
        self.assertTrue(any("OMITTED NUMERICALLY PASSING CANDIDATES" in w for w in res["warnings"]))
        self.assertTrue(any("ad_search_text@scope_ca_all" in w for w in res["warnings"]))

    def test_optimizer_leaves_unsupported_budget_unallocated_and_prices_test(self) -> None:
        res = self.optimizer.optimize_and_verify(
            request_id="req_02",
            eligible_candidates=[],
            proposed_test={"num_arms": 2, "arm_media_usd": 30, "setup_fee_usd": 15},
        )
        self.assertEqual(res["allocations_json"], [])
        self.assertEqual(res["unallocated_budget_usd"], 150)
        self.assertEqual(
            res["test_feasibility"],
            {"estimated_cost_usd": 75, "available_for_test_usd": 150, "fits_budget": True},
        )

    def test_plan_validator_detects_bad_budget_and_future_citation(self) -> None:
        validator = PlanValidator(self.repo, self.analyzer)
        opt = self.optimizer.optimize_and_verify(
            request_id="req_01",
            eligible_candidates=[
                {"ad_id": "ad_clean_product", "scope_id": "scope_us_east"},
                {"ad_id": "ad_search_text", "scope_id": "scope_ca_all"},
            ],
        )
        valid_row = {
            "request_id": "req_01",
            "allocations_json": json.dumps(opt["allocations_json"]),
            "unallocated_budget_usd": "0",
            "decision_metrics_json": json.dumps(opt["decision_metrics_json"]),
            "creative_recommendations_json": "[]",
            "comparisons_json": json.dumps([
                {
                    "status": "analyzed",
                    "comparison_id": "ab_01",
                    "arms": ["ad_clean_product", "ad_promo_banner"],
                    "varied": ["banner overlay"],
                    "held_fixed": ["audience", "placement"],
                    "finding": "Promo overlay disallowed under active limit lim_01.",
                }
            ]),
            "evidence_refs_json": json.dumps([{"source_id": "out_01", "detail": "Confirmed 25 orders"}]),
            "rationale": "Allocated $120 to East and $80 to Canada within caps and return rate limit.",
        }
        ok = validator.validate_row("req_01", valid_row)
        self.assertEqual(ok["verdict"], "PASS")

        bad_row = dict(valid_row)
        bad_row["evidence_refs_json"] = json.dumps([{"source_id": "out_01_future", "detail": "Post-cutoff"}])
        bad = validator.validate_row("req_01", bad_row)
        self.assertEqual(bad["verdict"], "FAIL")
        self.assertTrue(any("Post-cutoff" in issue for issue in bad["evidence_issues"]))

    def test_normalize_evidence_refs(self) -> None:
        refs = normalize_evidence_refs(
            [{"source_id": "ad_limit_01", "detail": "cap"}, {"source_id": "question", "detail": "q"}],
            "req_01",
        )
        self.assertEqual(refs[0]["source_id"], "ad-limit_01")
        self.assertEqual(refs[1]["source_id"], "req_01")


if __name__ == "__main__":
    unittest.main()
