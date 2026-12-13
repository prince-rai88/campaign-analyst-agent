"""Validation and evidence tracking for campaign recommendations and traces."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from ..analysis.campaign import CampaignAnalyzer
from ..data.ingestion import CampaignRepository


def normalize_evidence_refs(refs: list[dict[str, Any]], request_id: str) -> list[dict[str, Any]]:
    """Normalize minor formatting variations in cited source IDs."""
    for ref in refs:
        sid = str(ref.get("source_id") or "").strip()
        for wrong_pfx, right_pfx in (
            ("ad_limit_", "ad-limit_"),
            ("ad-limit-", "ad-limit_"),
            ("video_segment_", "video-segment_"),
            ("outcome_report_", "outcome-report_"),
            ("secondary_report_", "secondary-report_"),
            ("ab_test_", "ab-test_"),
        ):
            if sid.startswith(wrong_pfx):
                ref["source_id"] = right_pfx + sid[len(wrong_pfx):]
                break
        else:
            if sid in ("question", "request", "shared_cap"):
                ref["source_id"] = request_id
    return refs


class PlanValidator:
    """Audits evidence citations, cutoff boundaries, metric constraints, and budget conservation."""

    def __init__(self, repo: CampaignRepository, analyzer: CampaignAnalyzer) -> None:
        self.repo = repo
        self.analyzer = analyzer
        self.source_dates = repo.list_all_source_ids()

    def validate_row(
        self,
        request_id: str,
        pred_row: dict[str, str],
        traces_dir: Path | None = None,
    ) -> dict[str, Any]:
        ctx = self.analyzer.build_full_context(request_id)
        req = ctx["request"]
        as_of = req["as_of"]
        budget = float(req["budget_usd"])
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_lim = float(req["secondary_limit_pct"])
        q_lower = req["question"].lower()

        evidence_issues: list[str] = []
        reasoning_issues: list[str] = []
        decision_issues: list[str] = []

        parsed_cols: dict[str, Any] = {}
        for col in (
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ):
            raw = pred_row.get(col, "")
            if "\n" in raw:
                reasoning_issues.append(f"{col} contains newline")
            try:
                val = json.loads(raw)
                if not isinstance(val, list):
                    reasoning_issues.append(f"{col} is not a JSON array")
                    val = []
                parsed_cols[col] = val
            except Exception as e:
                reasoning_issues.append(f"{col} invalid JSON: {e}")
                parsed_cols[col] = []

        tools_called: list[str] = []
        if traces_dir is not None:
            trace_path = traces_dir / f"{request_id}.json"
            if not trace_path.exists():
                evidence_issues.append("Missing agent trace file")
            else:
                tr = json.loads(trace_path.read_text(encoding="utf-8"))
                for t in tr.get("turns", []):
                    for tc in t.get("tool_calls", []):
                        tools_called.append(tc["name"])
                if "get_campaign_context" not in tools_called:
                    evidence_issues.append("Agent never called get_campaign_context")
                if "optimize_budget_plan" not in tools_called:
                    reasoning_issues.append("Agent never called optimize_budget_plan")
                ref_dels = re.findall(r"delivery_\d+", req["question"])
                if ref_dels and "inspect_reference_delivery" not in tools_called:
                    evidence_issues.append(f"Request references {ref_dels} without inspect_reference_delivery call")

        erefs = parsed_cols["evidence_refs_json"]
        if not erefs:
            evidence_issues.append("evidence_refs_json is empty")
        for ref in erefs:
            sid = ref.get("source_id")
            if not sid or sid not in self.source_dates:
                evidence_issues.append(f"Unknown cited source_id: {sid}")
            elif self.source_dates[sid] > as_of:
                evidence_issues.append(f"Post-cutoff source_id cited: {sid} ({self.source_dates[sid]} > {as_of})")

        scope_map = {s["scope_id"]: s for s in ctx["scopes"]}
        dm_list = parsed_cols["decision_metrics_json"]
        dm_map = {(d.get("ad_variant_id"), (d.get("scope") or {}).get("scope_id")): d for d in dm_list}

        elig_scope_ids = {s["scope_id"] for s in ctx["scopes"] if s["eligible"] == 1}
        for d in dm_list:
            sid = (d.get("scope") or {}).get("scope_id")
            if sid not in elig_scope_ids:
                reasoning_issues.append(f"decision_metrics_json includes ineligible scope {sid}")

        ab_ids_avail = {c["comparison_id"] for c in ctx["ab_comparisons"]}
        comps = parsed_cols["comparisons_json"]
        if ab_ids_avail and any(w in q_lower for w in ("comparison", "trial", "a/b", "challenger", "arm", "credit")):
            cited_ab = {c.get("comparison_id") for c in comps if c.get("status") == "analyzed"}
            if not (cited_ab & ab_ids_avail):
                reasoning_issues.append(f"Available AB comparison(s) {sorted(ab_ids_avail)} not analyzed")
        for c in comps:
            if c.get("status") == "analyzed" and c.get("comparison_id") not in self.source_dates:
                reasoning_issues.append(f"Unknown analyzed comparison_id: {c.get('comparison_id')}")
            if c.get("status") == "proposed" and ("per arm" in q_lower or "setup" in q_lower):
                if "estimated_cost_usd" not in c or "fits_budget" not in c:
                    reasoning_issues.append("Proposed test missing estimated_cost_usd / fits_budget")

        if not (pred_row.get("rationale") or "").strip():
            reasoning_issues.append("rationale is empty")

        allocs = parsed_cols["allocations_json"]
        try:
            unalloc = float(pred_row["unallocated_budget_usd"])
        except Exception:
            unalloc = -1.0
            decision_issues.append("Invalid unallocated_budget_usd")

        alloc_sum = sum(float(a.get("allocation_usd", 0)) for a in allocs)
        if abs((alloc_sum + unalloc) - budget) > 1e-4:
            decision_issues.append(f"Budget mismatch: alloc={alloc_sum} + unalloc={unalloc} != {budget}")
        if unalloc < -1e-6:
            decision_issues.append(f"Negative unallocated_budget_usd: {unalloc}")

        scope_alloc: dict[str, float] = {}
        for a in allocs:
            aid = a.get("ad_variant_id")
            sid = (a.get("scope") or {}).get("scope_id")
            amt = float(a.get("allocation_usd", 0))
            if amt <= 0:
                decision_issues.append(f"Non-positive allocation {amt} for {aid}@{sid}")
            sc = scope_map.get(sid)
            if not sc or sc["eligible"] != 1:
                decision_issues.append(f"Allocated to ineligible/unknown scope {sid}")
                continue
            scope_alloc[sid] = scope_alloc.get(sid, 0.0) + amt

            active_lims = {l["ad_id"]: l for l in sc["active_ad_limits"]}
            if aid in active_lims and active_lims[aid]["max_spend_usd"] is not None:
                if amt > float(active_lims[aid]["max_spend_usd"]) + 1e-4:
                    decision_issues.append(f"Allocation {amt} exceeds active ad_limit {active_lims[aid]['max_spend_usd']} for {aid}@{sid}")

            dm = dm_map.get((aid, sid))
            if not dm:
                decision_issues.append(f"Funded {aid}@{sid} missing from decision_metrics_json")
            else:
                if dm.get("primary", {}).get("status") != "confirmed" or (dm.get("qualifying_outcomes") or 0) <= 0:
                    decision_issues.append(f"Funded {aid}@{sid} without confirmed positive outcomes")
                if dm.get("secondary", {}).get("meets_limit") is not True:
                    decision_issues.append(f"Funded {aid}@{sid} does not meet secondary limit ({sec_metric} {sec_op} {sec_lim}%)")

        for sid, stot in scope_alloc.items():
            smax = scope_map[sid]["max_spend_usd"]
            if smax is not None and stot > float(smax) + 1e-4:
                decision_issues.append(f"Scope {sid} total {stot} exceeds max_spend_usd {smax}")

        if decision_issues or any("invalid" in x.lower() or "post-cutoff" in x.lower() or "never called" in x.lower() for x in evidence_issues + reasoning_issues):
            verdict = "FAIL"
        elif evidence_issues or reasoning_issues:
            verdict = "WARN"
        else:
            verdict = "PASS"

        return {
            "request_id": request_id,
            "verdict": verdict,
            "tools_called": tools_called,
            "evidence_issues": evidence_issues,
            "reasoning_issues": reasoning_issues,
            "decision_issues": decision_issues,
            "alloc_sum": alloc_sum,
            "unalloc": unalloc,
        }

    def validate_csv(
        self,
        csv_path: Path,
        traces_dir: Path | None = None,
        report_out: Path | None = None,
        request_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Validate target request rows in an output CSV and optionally render a Markdown audit report."""
        with open(csv_path, newline="", encoding="utf-8") as f:
            pred_map = {(r.get("request_id") or r.get("case_id") or ""): r for r in csv.DictReader(f)}

        results: list[dict[str, Any]] = []
        counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
        target_ids = request_ids if request_ids is not None else self.repo.list_request_ids()
        for rid in target_ids:
            if rid not in pred_map:
                res = {
                    "request_id": rid,
                    "verdict": "FAIL",
                    "tools_called": [],
                    "evidence_issues": ["Missing row in output CSV"],
                    "reasoning_issues": [],
                    "decision_issues": ["Missing row"],
                    "alloc_sum": 0.0,
                    "unalloc": 0.0,
                }
            else:
                res = self.validate_row(rid, pred_map[rid], traces_dir=traces_dir)
            counts[res["verdict"]] += 1
            results.append(res)

        if report_out is not None:
            lines = [
                "# Plan Validation Report",
                "",
                f"- **Output CSV:** `{csv_path}`",
                f"- **Total requests:** {len(results)}",
                f"- **PASS:** {counts['PASS']} | **WARN:** {counts['WARN']} | **FAIL:** {counts['FAIL']}",
                "",
                "| Request ID | Verdict | Tools Used | Findings |",
                "| --- | --- | --- | --- |",
            ]
            for r in results:
                issues = r["evidence_issues"] + r["reasoning_issues"] + r["decision_issues"]
                reason = "; ".join(issues) if issues else f"All checks passed (allocated=${r['alloc_sum']:.0f}, unallocated=${r['unalloc']:.0f})."
                tools_str = ", ".join(r["tools_called"]) if r["tools_called"] else "none"
                lines.append(f"| `{r['request_id']}` | **{r['verdict']}** | {tools_str} | {reason} |")
            lines.append("")
            report_out.parent.mkdir(parents=True, exist_ok=True)
            report_out.write_text("\n".join(lines), encoding="utf-8", newline="\n")

        return {"counts": counts, "results": results}
