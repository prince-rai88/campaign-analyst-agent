"""Tests for CSV data ingestion, temporal cutoff enforcement, and underperformance diagnostics."""

from __future__ import annotations

from pathlib import Path
import unittest

from campaign_analyst.analysis import CampaignAnalyzer
from campaign_analyst.data import CampaignRepository


SAMPLE_DATA_DIR = Path(__file__).resolve().parent.parent / "examples" / "sample_campaign"


class TestIngestionAndAnalysis(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = CampaignRepository(SAMPLE_DATA_DIR)
        self.analyzer = CampaignAnalyzer(self.repo)

    def test_loads_briefs_requests_and_ads(self) -> None:
        self.assertIn("northstar_q4", self.repo.briefs)
        self.assertEqual(self.repo.list_request_ids(), ["req_01", "req_02"])
        self.assertEqual(self.repo.ads["ad_clean_product"]["media_files"], ["media/northstar_clean.jpg"])
        self.assertEqual(self.repo.ads["ad_search_text"]["media_files"], [])

    def test_cutoff_filters_future_outcomes_and_limits(self) -> None:
        ctx = self.analyzer.get_compact_context("req_01")
        us_east = next(s for s in ctx["scopes"] if s["scope_id"] == "scope_us_east")

        # Post-cutoff limit lim_03_future (2026-11-19 > 2026-11-15) must be ignored
        self.assertEqual(us_east["ignored_future_limits_count"], 1)
        self.assertEqual([l["limit_id"] for l in us_east["active_ad_limits"]], ["lim_01"])

        # Post-cutoff outcome out_01_future (2026-11-20 > 2026-11-15) must be ignored; out_01 count=25 kept
        del_01 = next(d for d in us_east["deliveries"] if d["delivery_id"] == "del_01")
        self.assertEqual(del_01["computed"]["outcomes"], 25)
        self.assertEqual(del_01["computed"]["cpo"], 4.0)
        self.assertEqual(del_01["secondary_reports"]["return_rate"]["pct"], 4.0)

    def test_underperforming_diagnostics_identifies_pending_and_guardrail_failures(self) -> None:
        ctx = self.analyzer.get_compact_context("req_02")
        diag_by_del = {d["delivery_id"]: d["reasons"] for d in ctx["underperforming_diagnostics"]}

        self.assertTrue(any("status=pending" in r for r in diag_by_del["del_05"]))
        self.assertTrue(any("failed secondary limit (15.0%)" in r for r in diag_by_del["del_06"]))
        self.assertEqual(ctx["numerically_passing_candidates"], [])

        us_west = ctx["scopes"][0]
        del_05 = next(d for d in us_west["deliveries"] if d["delivery_id"] == "del_05")
        self.assertTrue(any(fr["event"] == "dashboard_display_count" and "warning" in fr for fr in del_05["funnel_reports"]))


if __name__ == "__main__":
    unittest.main()
