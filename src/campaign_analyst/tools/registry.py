"""Tool schema definitions and execution dispatcher for the Campaign Analyst agent."""

from __future__ import annotations

from typing import Any

from ..analysis.campaign import CampaignAnalyzer
from ..analysis.creative import CreativeAnalyzer
from ..analysis.optimizer import BudgetOptimizer
from ..data.ingestion import CampaignRepository


AGENT_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_campaign_brief",
            "description": "Retrieve the campaign brief (business goals, qualifying outcomes, budget rules) for a campaign_id.",
            "parameters": {
                "type": "object",
                "properties": {"campaign_id": {"type": "string"}},
                "required": ["campaign_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_campaign_context",
            "description": (
                "Retrieve cutoff-filtered metrics and constraints for a request_id: campaign brief, audience scopes, "
                "active/superseded ad_limits, deliveries with primary/secondary metrics, underperforming diagnostics, "
                "video segments, and A/B test summaries."
            ),
            "parameters": {
                "type": "object",
                "properties": {"request_id": {"type": "string"}},
                "required": ["request_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_creative_asset",
            "description": (
                "Inspect an ad's copy, CTA, and visual creative (images, multi-slide carousels, crops, or video frames). "
                "Optionally pass delivery_id to auto-resolve a video segment window, crop_top_pct, or start_ms/end_ms."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ad_id": {"type": "string"},
                    "delivery_id": {"type": ["string", "null"]},
                    "crop_top_pct": {"type": ["number", "null"]},
                    "start_ms": {"type": ["integer", "null"]},
                    "end_ms": {"type": ["integer", "null"]},
                },
                "required": ["ad_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_reference_delivery",
            "description": "Inspect an external or historical reference delivery_id filtered by as_of to evaluate comparability.",
            "parameters": {
                "type": "object",
                "properties": {
                    "delivery_id": {"type": "string"},
                    "as_of": {"type": "string"},
                },
                "required": ["delivery_id", "as_of"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "optimize_budget_plan",
            "description": (
                "Deterministically compute optimal budget allocations, unallocated_budget_usd, decision_metrics_json, "
                "and optional experiment cost/timeline feasibility from semantically filtered eligible_candidates."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "request_id": {"type": "string"},
                    "eligible_candidates": {
                        "type": "array",
                        "description": "Compliant (ad_id, scope_id) pairs passing all secondary, creative, and rule checks.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "ad_id": {"type": "string"},
                                "scope_id": {"type": "string"},
                                "delivery_ids": {"type": ["array", "null"], "items": {"type": "string"}},
                                "unit_contribution_usd": {"type": ["number", "null"]},
                                "block_price_usd": {"type": ["number", "null"]},
                            },
                            "required": ["ad_id", "scope_id"],
                        },
                    },
                    "excluded_candidates": {
                        "type": ["array", "null"],
                        "description": "Numerically passing candidates excluded due to creative, policy, or data rules.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "ad_id": {"type": "string"},
                                "scope_id": {"type": "string"},
                                "reason": {"type": "string"},
                            },
                            "required": ["ad_id", "scope_id", "reason"],
                        },
                    },
                    "shared_caps": {
                        "type": ["array", "null"],
                        "description": "Optional shared spend caps across multiple ad IDs.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "ad_ids": {"type": "array", "items": {"type": "string"}},
                                "max_spend_usd": {"type": "number"},
                            },
                            "required": ["ad_ids", "max_spend_usd"],
                        },
                    },
                    "mutually_exclusive_blocks": {"type": ["boolean", "null"]},
                    "proposed_test": {
                        "type": ["object", "null"],
                        "properties": {
                            "arm_media_usd": {"type": ["number", "null"]},
                            "num_arms": {"type": ["integer", "null"]},
                            "setup_fee_usd": {"type": ["number", "null"]},
                            "slot_date": {"type": ["string", "null"]},
                            "recipients_per_arm": {"type": ["integer", "null"]},
                            "available_per_arm": {"type": ["integer", "null"]},
                            "daily_capacity_per_arm": {"type": ["integer", "null"]},
                            "review_days": {"type": ["integer", "null"]},
                            "target_result_date": {"type": ["string", "null"]},
                        },
                    },
                },
                "required": ["request_id", "eligible_candidates"],
            },
        },
    },
]


class ToolRegistry:
    """Dispatches tool calls from the agent to deterministic analysis and creative inspection modules."""

    def __init__(
        self,
        repo: CampaignRepository,
        analyzer: CampaignAnalyzer,
        creative: CreativeAnalyzer,
        optimizer: BudgetOptimizer,
    ) -> None:
        self.repo = repo
        self.analyzer = analyzer
        self.creative = creative
        self.optimizer = optimizer

    def execute(self, name: str, arguments: dict[str, Any], request_id_hint: str = "unknown") -> dict[str, Any]:
        if name == "get_campaign_brief":
            return self.repo.get_brief(arguments["campaign_id"])
        if name == "get_campaign_context":
            rid = arguments.get("request_id", request_id_hint)
            if request_id_hint != "unknown" and rid != request_id_hint:
                return {"error": f"Wrong request_id '{rid}'. Currently analyzing '{request_id_hint}'."}
            return self.analyzer.get_compact_context(rid)
        if name == "inspect_creative_asset":
            return self.creative.inspect(
                ad_id=arguments["ad_id"],
                delivery_id=arguments.get("delivery_id"),
                crop_top_pct=arguments.get("crop_top_pct"),
                start_ms=arguments.get("start_ms"),
                end_ms=arguments.get("end_ms"),
                request_id_hint=request_id_hint,
            )
        if name == "inspect_reference_delivery":
            return self.analyzer.inspect_reference_delivery(arguments["delivery_id"], arguments["as_of"])
        if name == "optimize_budget_plan":
            rid = arguments.get("request_id", request_id_hint)
            if request_id_hint != "unknown" and rid != request_id_hint:
                return {"error": f"Wrong request_id '{rid}'. Currently analyzing '{request_id_hint}'."}
            return self.optimizer.optimize_and_verify(
                request_id=rid,
                eligible_candidates=arguments.get("eligible_candidates") or [],
                excluded_candidates=arguments.get("excluded_candidates") or [],
                shared_caps=arguments.get("shared_caps"),
                mutually_exclusive_blocks=bool(arguments.get("mutually_exclusive_blocks", False)),
                proposed_test=arguments.get("proposed_test"),
            )
        return {"error": f"Unknown tool: {name}"}
