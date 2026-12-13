"""Multi-turn tool-calling agent orchestrator with structured recommendation output and trace capture."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

from ..llm.providers import LLMClient, LLMMessage
from ..tools.registry import AGENT_TOOLS_SCHEMA, ToolRegistry
from ..validation.evidence import normalize_evidence_refs


SYSTEM_PROMPT = """You are an expert AI Marketing Campaign Analyst.
For each budget review or optimization request, follow this disciplined workflow using your tools—never fabricate metrics or creative details:

1. RETRIEVE CONTEXT: Always call `get_campaign_context(request_id)` first. Review the campaign brief, audience scopes, active vs superseded `ad_limits` (post-cutoff limits are excluded), deliveries, `numerically_passing_candidates`, `underperforming_diagnostics`, `ab_comparisons`, and `video_segments`.
2. BENCHMARK REFERENCES: If the request cites an external or historical `delivery_id`, call `inspect_reference_delivery(delivery_id, as_of)` to verify audience, measurement window, incentive, and metric comparability.
3. CREATIVE & VIDEO INSPECTION: Whenever rules, A/B tests, or visual/copy quality matter—or when recommending creative edits—call `inspect_creative_asset(...)`. When `video_segments` highlights a specific segment, pass `delivery_id` or `start_ms` / `end_ms` to inspect that exact window.
4. SEMANTIC AUDIT BEFORE ALLOCATION:
   - Account for EVERY entry in `numerically_passing_candidates` when calling `optimize_budget_plan`: include compliant pairs in `eligible_candidates`, and place any disqualified pairs in `excluded_candidates` with clear semantic/policy/creative reasons.
   - Verify confirmed primary outcomes (`primary_status == "confirmed"` and positive count) and secondary metric limits (`meets == true`). Pending (`null`) or failing metrics block funding.
   - Ignore placeholder funnel counts (such as `dashboard_display_count`) for settled-outcome checks.
   - Compare every creative detail in `inspect_creative_asset` against active `ad_limits.reason` or request copy/visual rules word-for-word.
   - Audit `ab_comparisons`: pool multi-delivery arms only when `assignment_method` confirms clean deduplicated subjects on eligible scopes. Flag confounded multi-variable tests and propose isolating follow-up experiments when warranted.
5. OPTIMIZE DETERMINISTICALLY: Always call `optimize_budget_plan(...)` before producing your final answer. Re-run if warnings flag omitted passing candidates or contradictions.
6. OUTPUT FORMAT: Return ONLY a valid JSON object (no markdown fences) with these exact keys:
{
  "creative_recommendations_json": [
    {
      "ad_variant_id": "ad_id or null",
      "element": "specific creative part",
      "proposed_change": "keep, edit, or create action",
      "reference": "optional timestamp, image detail, or copy line",
      "reason": "optional short explanation",
      "source_id": "optional source_id"
    }
  ],
  "comparisons_json": [
    {
      "status": "analyzed" or "proposed",
      "comparison_id": "exact comparison_id if analyzed, else null",
      "arms": ["..."],
      "varied": ["..."],
      "held_fixed": ["..."],
      "finding": "required if status=='analyzed'",
      "decision_rule": "required if status=='proposed'",
      "estimated_cost_usd": "optional number if test pricing given",
      "available_for_test_usd": "optional number if test pricing given",
      "fits_budget": "optional boolean if test pricing given",
      "fits_deadline": "optional boolean if test result deadline given"
    }
  ],
  "evidence_refs_json": [
    {"source_id": "exact ID from context", "detail": "concise evidence-backed claim"}
  ],
  "rationale": "2-3 concise sentences explaining the budget split, unallocated funds, underperformance drivers, guardrail compliance, and creative/test actions."
}
Use `[]` when `creative_recommendations_json` or `comparisons_json` has no entries.
CRITICAL TOOL RULE: Only invoke declared tools (`get_campaign_brief`, `get_campaign_context`, `inspect_creative_asset`, `inspect_reference_delivery`, `optimize_budget_plan`). Never invoke a tool named `json`."""


def _parse_json_obj(text: str) -> Optional[dict[str, Any]]:
    t = (text or "").strip()
    if not t:
        return None
    if "```" in t:
        for part in t.split("```"):
            ps = part.strip()
            if ps.startswith("json"):
                ps = ps[4:].strip()
            if ps.startswith("{"):
                t = ps
                break
    start = t.find("{")
    end = t.rfind("}")
    if start != -1 and end != -1 and end > start:
        t = t[start : end + 1]
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _normalize_list(val: Any) -> list[dict[str, Any]]:
    if isinstance(val, list):
        return [x for x in val if isinstance(x, dict)]
    return []


def _fmt_num(val: float | int) -> str:
    if isinstance(val, int) or float(val).is_integer():
        return str(int(round(float(val))))
    return str(round(float(val), 2))


class CampaignAnalystAgent:
    """Orchestrates multi-turn reasoning, tool execution, deterministic optimization, and trace logging."""

    def __init__(self, llm: LLMClient, registry: ToolRegistry, traces_dir: Optional[Path] = None) -> None:
        self.llm = llm
        self.registry = registry
        self.traces_dir = traces_dir
        if traces_dir:
            traces_dir.mkdir(parents=True, exist_ok=True)

    def analyze_request(self, request_id: str, max_turns: int = 10) -> dict[str, Any]:
        t_start = time.perf_counter()
        messages: list[LLMMessage] = [
            LLMMessage(role="system", content=SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=(
                    f"Analyze marketing request `{request_id}` and produce a verified campaign optimization plan. "
                    "Call `get_campaign_context`, inspect creatives/references where relevant, and call "
                    "`optimize_budget_plan` before returning the final JSON."
                ),
            ),
        ]

        trace_turns: list[dict[str, Any]] = []
        last_opt_output: Optional[dict[str, Any]] = None
        parsed_final: Optional[dict[str, Any]] = None
        tool_calls_total = 0

        for turn_idx in range(1, max_turns + 1):
            resp = self.llm.chat(
                messages,
                tools=AGENT_TOOLS_SCHEMA,
                json_mode=False,
                temperature=0.1,
                max_tokens=1536,
                request_id=request_id,
                stage="agent",
            )
            messages.append(
                LLMMessage(
                    role="assistant",
                    content=resp.content,
                    tool_calls=resp.tool_calls,
                    raw_provider_parts=resp.raw_provider_parts,
                )
            )
            trace_turns.append({
                "turn": turn_idx,
                "provider": resp.provider,
                "model": resp.model,
                "wall_s": round(resp.wall_s, 3),
                "tokens": {"prompt": resp.prompt_tokens, "output": resp.output_tokens, "thinking": resp.thinking_tokens},
                "tool_calls": [{"name": tc.name, "arguments": tc.arguments} for tc in resp.tool_calls],
                "content": resp.content,
            })

            if resp.tool_calls:
                for tc in resp.tool_calls:
                    tool_calls_total += 1
                    tool_out = self.registry.execute(tc.name, tc.arguments, request_id_hint=request_id)
                    if tc.name == "optimize_budget_plan" and "error" not in tool_out:
                        last_opt_output = tool_out
                        tool_out_for_llm = {k: v for k, v in tool_out.items() if k != "decision_metrics_json"}
                        tool_out_for_llm["decision_metrics_count"] = len(tool_out.get("decision_metrics_json", []))
                    else:
                        tool_out_for_llm = tool_out
                    messages.append(
                        LLMMessage(
                            role="tool",
                            content=json.dumps(tool_out_for_llm, ensure_ascii=False),
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                        )
                    )
                continue

            if last_opt_output is None and turn_idx < max_turns:
                messages.append(
                    LLMMessage(
                        role="user",
                        content=(
                            "You have not called `optimize_budget_plan` yet. Call `optimize_budget_plan` now with your "
                            "filtered `eligible_candidates` and `excluded_candidates` before giving your final JSON."
                        ),
                    )
                )
                continue

            if any(w.startswith(("OMITTED NUMERICALLY PASSING", "CONTRADICTION ON")) for w in last_opt_output.get("warnings", [])) and turn_idx < max_turns:
                messages.append(
                    LLMMessage(
                        role="user",
                        content=(
                            "Your last `optimize_budget_plan` call returned warnings: "
                            + "; ".join(last_opt_output["warnings"])
                            + ". Re-call `optimize_budget_plan` fixing those candidates first."
                        ),
                    )
                )
                continue

            parsed_final = _parse_json_obj(resp.content)
            if parsed_final is None and turn_idx < max_turns:
                messages.append(
                    LLMMessage(
                        role="user",
                        content="Your response was not valid JSON. Return ONLY a single valid JSON object matching the schema.",
                    )
                )
                continue
            break

        if last_opt_output is None:
            last_opt_output = self.registry.optimizer.optimize_and_verify(
                request_id=request_id, eligible_candidates=[]
            )

        if parsed_final is None:
            messages.append(
                LLMMessage(
                    role="user",
                    content="Now return ONLY the final valid JSON object matching the output schema (no tool calls, no markdown).",
                )
            )
            fin_resp = self.llm.chat(
                messages,
                tools=None,
                json_mode=True,
                temperature=0.1,
                max_tokens=1536,
                request_id=request_id,
                stage="agent_final",
            )
            parsed_final = _parse_json_obj(fin_resp.content)
            trace_turns.append({
                "turn": len(trace_turns) + 1,
                "provider": fin_resp.provider,
                "model": fin_resp.model,
                "wall_s": round(fin_resp.wall_s, 3),
                "tokens": {"prompt": fin_resp.prompt_tokens, "output": fin_resp.output_tokens, "thinking": fin_resp.thinking_tokens},
                "tool_calls": [],
                "content": fin_resp.content,
            })

        if parsed_final is None:
            parsed_final = {
                "creative_recommendations_json": [],
                "comparisons_json": [],
                "evidence_refs_json": [{"source_id": request_id, "detail": "Fallback summary due to JSON parse error"}],
                "rationale": "Structured narrative parse fallback; budget allocations reflect deterministic optimizer output.",
            }

        comparisons = _normalize_list(parsed_final.get("comparisons_json"))
        tf = last_opt_output.get("test_feasibility")
        for comp in comparisons:
            if comp.get("status") == "analyzed":
                for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline"):
                    comp.pop(k, None)
            elif comp.get("status") == "proposed":
                if tf:
                    for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline"):
                        if k in tf and tf[k] is not None:
                            comp[k] = tf[k]
                        elif k not in ("estimated_cost_usd", "available_for_test_usd", "fits_budget"):
                            comp.pop(k, None)
                else:
                    for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline"):
                        comp.pop(k, None)

        erefs = normalize_evidence_refs(_normalize_list(parsed_final.get("evidence_refs_json")), request_id)
        row = {
            "request_id": request_id,
            "allocations_json": json.dumps(last_opt_output["allocations_json"], ensure_ascii=False, separators=(",", ":")),
            "unallocated_budget_usd": _fmt_num(last_opt_output["unallocated_budget_usd"]),
            "decision_metrics_json": json.dumps(last_opt_output["decision_metrics_json"], ensure_ascii=False, separators=(",", ":")),
            "creative_recommendations_json": json.dumps(_normalize_list(parsed_final.get("creative_recommendations_json")), ensure_ascii=False, separators=(",", ":")),
            "comparisons_json": json.dumps(comparisons, ensure_ascii=False, separators=(",", ":")),
            "evidence_refs_json": json.dumps(erefs, ensure_ascii=False, separators=(",", ":")),
            "rationale": " ".join(str(parsed_final.get("rationale") or "").split()),
        }

        wall_total = round(time.perf_counter() - t_start, 3)
        providers_used: list[str] = []
        models_used: list[str] = []
        for t in trace_turns:
            p = t.get("provider", "")
            m = t.get("model", "")
            if p and p not in providers_used:
                providers_used.append(p)
            if m and m not in models_used:
                models_used.append(m)
        handled_by_provider = trace_turns[-1]["provider"] if trace_turns else "none"
        handled_by_model = trace_turns[-1]["model"] if trace_turns else "none"

        if self.llm.ledger:
            self.llm.ledger.record_request_summary(
                request_id=request_id,
                handled_by_provider=handled_by_provider,
                handled_by_model=handled_by_model,
                providers_used=providers_used,
                models_used=models_used,
                turns=len(trace_turns),
                wall_s=wall_total,
            )

        if self.traces_dir:
            trace_payload = {
                "request_id": request_id,
                "wall_s": wall_total,
                "handled_by_provider": handled_by_provider,
                "handled_by_model": handled_by_model,
                "providers_used": providers_used,
                "models_used": models_used,
                "tool_calls_count": tool_calls_total,
                "optimizer_warnings": last_opt_output.get("warnings", []),
                "turns": trace_turns,
                "recommendation": row,
            }
            (self.traces_dir / f"{request_id}.json").write_text(
                json.dumps(trace_payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        return row
