"""Temporal-cutoff campaign analysis, metric aggregation, A/B pooling, and underperformance diagnostics."""

from __future__ import annotations

from typing import Any

from ..data.ingestion import CampaignRepository


class CampaignAnalyzer:
    """Computes cutoff-enforced metrics, eligibility diagnostics, and A/B test summaries."""

    def __init__(self, repo: CampaignRepository) -> None:
        self.repo = repo

    def build_full_context(self, request_id: str) -> dict[str, Any]:
        """Build complete cutoff-filtered campaign context for a request_id."""
        if request_id not in self.repo.requests:
            return {"error": f"Unknown request_id: {request_id}"}

        req = dict(self.repo.requests[request_id])
        as_of = req["as_of"]
        succ_event = req["success_event"]
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_lim = float(req["secondary_limit_pct"])
        oval = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
        icost = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else 0.0

        scope_rows = self.repo.get_scopes(request_id)
        all_delivery_ids: list[str] = []

        for sc in scope_rows:
            sid = sc["scope_id"]
            sc["scope_cap_note"] = "uncapped at scope level" if sc["max_spend_usd"] is None else f"${sc['max_spend_usd']}"

            lim_rows = self.repo.get_ad_limits(sid)
            active_by_ad: dict[str, dict[str, Any]] = {}
            superseded_limits: list[dict[str, Any]] = []
            ignored_future_count = 0
            for lr in lim_rows:
                if (lr.get("reported_on") or "") > as_of or (lr.get("effective_on") or "") > as_of:
                    ignored_future_count += 1
                    continue
                aid = lr["ad_id"]
                if aid not in active_by_ad:
                    active_by_ad[aid] = lr
                else:
                    superseded_limits.append(lr)
            sc["active_ad_limits"] = list(active_by_ad.values())
            sc["superseded_ad_limits"] = superseded_limits
            sc["ignored_post_cutoff_or_future_limits_count"] = ignored_future_count

            del_rows = self.repo.get_deliveries_for_scope(sid)
            for dl in del_rows:
                did = dl["delivery_id"]
                aid = dl["ad_id"]
                all_delivery_ids.append(did)
                ad_info = self.repo.ads.get(aid, {})
                dl["ad_info"] = {
                    "ad_id": aid,
                    "ad_copy": ad_info.get("ad_copy"),
                    "cta": ad_info.get("cta"),
                    "media_files": ad_info.get("media_files", []),
                    "ad_source": ad_info.get("ad_source"),
                    "brand": ad_info.get("brand"),
                }

                out_rows = self.repo.get_outcome_reports(did, as_of)
                latest_by_event: dict[str, dict[str, Any]] = {}
                for o in out_rows:
                    ev = o["event"]
                    if ev not in latest_by_event:
                        latest_by_event[ev] = o

                primary_rep = latest_by_event.get(succ_event)
                funnel_reps = [v for k, v in latest_by_event.items() if k != succ_event]
                for fr in funnel_reps:
                    if fr["event"] == "dashboard_display_count":
                        fr["warning"] = "Placeholder funnel count only; not a qualifying conversion outcome."

                sec_rows = self.repo.get_secondary_reports(did, as_of)
                latest_sec_by_metric: dict[str, dict[str, Any]] = {}
                for sr in sec_rows:
                    if sr["metric"] not in latest_sec_by_metric:
                        latest_sec_by_metric[sr["metric"]] = sr

                for mname, sr in latest_sec_by_metric.items():
                    num, den = sr["numerator"], sr["denominator"]
                    if num is None or den is None:
                        sr["value_pct"] = None
                        sr["status"] = "pending" if sr.get("settles_on") else "unavailable"
                        sr["meets_request_limit"] = None
                    elif den == 0:
                        sr["value_pct"] = None
                        sr["status"] = "unavailable"
                        sr["meets_request_limit"] = None
                    else:
                        val = round((num / den) * 100.0, 2)
                        sr["value_pct"] = val
                        sr["status"] = "confirmed"
                        sr["meets_request_limit"] = ((val <= sec_lim) if sec_op == "<=" else (val >= sec_lim)) if mname == sec_metric else None

                cnt = primary_rep["count"] if primary_rep else None
                mdef = (primary_rep.get("measurement_definition") or "").lower() if primary_rep else ""
                if primary_rep is None:
                    p_status = "unavailable"
                elif cnt is None:
                    p_status = "pending" if primary_rep.get("settles_on") else "unavailable"
                elif "partial export" in mdef or "incomplete" in mdef.split(".")[0]:
                    p_status = "partial_window"
                else:
                    p_status = "confirmed"

                spend = float(dl["spend_usd"])
                cpo = round(spend / cnt, 2) if (cnt is not None and cnt > 0) else None
                net_val = round(cnt * (oval - icost) - spend, 2) if (cnt is not None and oval is not None) else None

                dl["primary_report"] = primary_rep
                dl["funnel_reports"] = funnel_reps
                dl["secondary_reports"] = latest_sec_by_metric
                dl["computed_metrics"] = {
                    "spend_usd": spend,
                    "qualifying_outcomes": cnt,
                    "primary_status": p_status,
                    "cost_per_outcome_usd": cpo,
                    "net_value_usd": net_val,
                    "is_settled_zero_outcome": (p_status == "confirmed" and cnt == 0),
                    "request_secondary_metric": latest_sec_by_metric.get(sec_metric),
                    "all_secondary_metrics": list(latest_sec_by_metric.keys()),
                }

                vs_rows = self.repo.get_video_segments(did, as_of)
                for vs in vs_rows:
                    ps = vs["playbacks_at_start"]
                    vs["cta_clicks_per_100_starts"] = round((vs["cta_clicks"] / ps) * 100.0, 2) if (ps and vs["cta_clicks"] is not None) else None
                    vs["timestamp_bounds"] = f"{vs['segment_start_ms']/1000:.1f}s-{vs['segment_end_ms']/1000:.1f}s"
                dl["video_segments"] = vs_rows

            sc["deliveries"] = del_rows

        ab_comparisons: dict[str, dict[str, Any]] = {}
        if all_delivery_ids:
            ab_rows = self.repo.get_ab_tests(all_delivery_ids, as_of)
            del_lookup = {d["delivery_id"]: (sc["scope_id"], sc["eligible"], d) for sc in scope_rows for d in sc["deliveries"]}
            for ar in ab_rows:
                comp_id = ar["comparison_id"]
                comp = ab_comparisons.setdefault(
                    comp_id,
                    {"comparison_id": comp_id, "reported_on": ar["reported_on"], "arms": {}},
                )
                arm = comp["arms"].setdefault(ar["arm_id"], {"arm_id": ar["arm_id"], "deliveries": []})
                sid, elig, dl_obj = del_lookup.get(ar["delivery_id"], (None, None, None))
                arm["deliveries"].append({
                    "delivery_id": ar["delivery_id"],
                    "scope_id": sid,
                    "scope_eligible": elig,
                    "ad_id": dl_obj["ad_id"] if dl_obj else None,
                    "spend_usd": dl_obj["spend_usd"] if dl_obj else None,
                    "outcomes": dl_obj["computed_metrics"]["qualifying_outcomes"] if dl_obj else None,
                    "cpo_usd": dl_obj["computed_metrics"]["cost_per_outcome_usd"] if dl_obj else None,
                    "secondary": dl_obj["computed_metrics"]["request_secondary_metric"] if dl_obj else None,
                    "assignment_method": ar["assignment_method"],
                    "changed_element": ar["changed_element"],
                    "held_fixed": ar["held_fixed"],
                })

        return {
            "request": req,
            "campaign_brief": self.repo.briefs.get(req["campaign_id"], {}),
            "scopes": scope_rows,
            "ab_comparisons": list(ab_comparisons.values()),
        }

    def list_numerically_passing(self, ctx: dict[str, Any]) -> list[dict[str, Any]]:
        """List every (ad_id, scope_id) clearing numeric caps, confirmed positive outcomes, and secondary limit."""
        sec_metric = ctx["request"]["secondary_metric"]
        out: list[dict[str, Any]] = []
        for sc in ctx["scopes"]:
            if sc["eligible"] != 1:
                continue
            if sc["max_spend_usd"] is not None and float(sc["max_spend_usd"]) <= 0:
                continue
            active_lims = {l["ad_id"]: l for l in sc["active_ad_limits"]}
            by_ad: dict[str, list[dict[str, Any]]] = {}
            for dl in sc["deliveries"]:
                by_ad.setdefault(dl["ad_id"], []).append(dl)
            for aid, dls in by_ad.items():
                lim = active_lims.get(aid)
                if lim and lim["max_spend_usd"] is not None and float(lim["max_spend_usd"]) <= 0:
                    continue
                ok_dls = [
                    d for d in dls
                    if d["computed_metrics"]["primary_status"] == "confirmed"
                    and (d["computed_metrics"]["qualifying_outcomes"] or 0) > 0
                    and (d["secondary_reports"].get(sec_metric) or {}).get("meets_request_limit") is True
                ]
                if ok_dls:
                    sec_rep = ok_dls[0]["secondary_reports"].get(sec_metric, {})
                    out.append({
                        "ad_id": aid,
                        "scope_id": sc["scope_id"],
                        "region": sc.get("region"),
                        "scope_cap_usd": sc["max_spend_usd"],
                        "ad_limit_usd": lim["max_spend_usd"] if lim else None,
                        "ad_limit_reason": lim["reason"] if lim else None,
                        "delivery_ids": [d["delivery_id"] for d in ok_dls],
                        "outcomes": ok_dls[0]["computed_metrics"]["qualifying_outcomes"],
                        "cpo_usd": ok_dls[0]["computed_metrics"]["cost_per_outcome_usd"],
                        "secondary_pct": sec_rep.get("value_pct"),
                        "secondary_status": sec_rep.get("status"),
                        "meets_request_limit": sec_rep.get("meets_request_limit"),
                    })
        return out

    def diagnose_underperforming(self, ctx: dict[str, Any]) -> list[dict[str, Any]]:
        """Identify ineligible, pending, failing-guardrail, or capped-out deliveries with specific reasons."""
        sec_metric = ctx["request"]["secondary_metric"]
        findings: list[dict[str, Any]] = []
        for sc in ctx["scopes"]:
            active_lims = {l["ad_id"]: l for l in sc["active_ad_limits"]}
            for dl in sc["deliveries"]:
                reasons: list[str] = []
                if sc["eligible"] != 1:
                    reasons.append("ineligible scope")
                if sc["max_spend_usd"] is not None and float(sc["max_spend_usd"]) <= 0:
                    reasons.append("scope max_spend_usd is $0")
                lim = active_lims.get(dl["ad_id"])
                if lim and lim["max_spend_usd"] is not None and float(lim["max_spend_usd"]) <= 0:
                    reasons.append(f"active ad limit $0 ({lim['reason']})")
                cm = dl["computed_metrics"]
                if cm["is_settled_zero_outcome"]:
                    reasons.append("settled zero qualifying outcomes")
                elif cm["primary_status"] != "confirmed":
                    reasons.append(f"primary outcome status={cm['primary_status']}")
                sec = dl["secondary_reports"].get(sec_metric)
                if not sec:
                    reasons.append(f"secondary metric `{sec_metric}` unavailable")
                elif sec["status"] != "confirmed":
                    reasons.append(f"secondary metric `{sec_metric}` status={sec['status']}")
                elif sec.get("meets_request_limit") is False:
                    reasons.append(f"failed secondary limit ({sec['value_pct']}%)")
                if cm.get("net_value_usd") is not None and cm["net_value_usd"] <= 0:
                    reasons.append(f"non-positive net value (${cm['net_value_usd']})")
                if reasons:
                    findings.append({
                        "delivery_id": dl["delivery_id"],
                        "ad_id": dl["ad_id"],
                        "scope_id": sc["scope_id"],
                        "reasons": reasons,
                    })
        return findings

    def get_compact_context(self, request_id: str) -> dict[str, Any]:
        """Return cutoff-filtered, LLM-friendly campaign context with diagnostics and A/B previews."""
        ctx = self.build_full_context(request_id)
        if "error" in ctx:
            return ctx

        compact_scopes = []
        for sc in ctx["scopes"]:
            compact_dels = []
            for dl in sc["deliveries"]:
                cm = dl["computed_metrics"]
                pr = dl["primary_report"]
                compact_dels.append({
                    "delivery_id": dl["delivery_id"],
                    "ad_id": dl["ad_id"],
                    "date": dl.get("delivery_date"),
                    "spend_usd": dl["spend_usd"],
                    "ad_copy": dl["ad_info"].get("ad_copy"),
                    "cta": dl["ad_info"].get("cta"),
                    "has_media": bool(dl["ad_info"].get("media_files")),
                    "primary_report": {
                        "report_id": pr["report_id"],
                        "count": pr["count"],
                        "reported_on": pr["reported_on"],
                        **({"settles_on": pr["settles_on"]} if pr.get("settles_on") else {}),
                        **({"def": pr["measurement_definition"]} if pr.get("measurement_definition") else {}),
                    } if pr else None,
                    "funnel_reports": [
                        {
                            "report_id": fr["report_id"],
                            "event": fr["event"],
                            "count": fr["count"],
                            **({"warning": fr["warning"]} if "warning" in fr else {}),
                        }
                        for fr in dl["funnel_reports"]
                    ],
                    "secondary_reports": {
                        k: {
                            "report_id": v["report_id"],
                            "num": v["numerator"],
                            "den": v["denominator"],
                            "pct": v["value_pct"],
                            "status": v["status"],
                            "meets": v["meets_request_limit"],
                            **({"settles_on": v["settles_on"]} if v.get("settles_on") else {}),
                        }
                        for k, v in dl["secondary_reports"].items()
                    },
                    "computed": {
                        "outcomes": cm["qualifying_outcomes"],
                        "status": cm["primary_status"],
                        "cpo": cm["cost_per_outcome_usd"],
                        **({"net_val": cm["net_value_usd"]} if cm["net_value_usd"] is not None else {}),
                        **({"settled_zero": True} if cm["is_settled_zero_outcome"] else {}),
                    },
                    **({"video_segments": dl["video_segments"]} if dl["video_segments"] else {}),
                })

            compact_scopes.append({
                "scope_id": sc["scope_id"],
                "country": sc.get("country"),
                "region": sc.get("region"),
                "audience": sc.get("audience"),
                "platform": sc.get("platform"),
                "channel": sc.get("channel"),
                "device": sc.get("device"),
                "os": sc.get("os"),
                "language": sc.get("language"),
                "age_band": sc.get("age_band"),
                "eligible": sc["eligible"],
                "max_spend_usd": sc["max_spend_usd"],
                "scope_cap_note": sc["scope_cap_note"],
                "active_ad_limits": [
                    {
                        "limit_id": l["limit_id"],
                        "ad_id": l["ad_id"],
                        "max_spend_usd": l["max_spend_usd"],
                        "remaining_capacity": l.get("remaining_capacity"),
                        "effective_on": l.get("effective_on"),
                        "reported_on": l.get("reported_on"),
                        "reason": l.get("reason"),
                    }
                    for l in sc["active_ad_limits"]
                ],
                "superseded_ad_limits_count": len(sc["superseded_ad_limits"]),
                "ignored_future_limits_count": sc["ignored_post_cutoff_or_future_limits_count"],
                "deliveries": compact_dels,
            })

        ab_out = []
        for comp in ctx["ab_comparisons"]:
            arms_out = {}
            for arm_id, arm in comp["arms"].items():
                ds = arm["deliveries"]
                tot_spend = round(sum(d["spend_usd"] or 0.0 for d in ds), 2)
                elig_ds = [d for d in ds if d["scope_eligible"] == 1]
                all_have_out = all(d["outcomes"] is not None for d in ds)
                tot_out = sum(d["outcomes"] for d in ds) if all_have_out else None
                sec_nums = [d["secondary"]["numerator"] for d in ds if d.get("secondary") and d["secondary"].get("numerator") is not None]
                sec_dens = [d["secondary"]["denominator"] for d in ds if d.get("secondary") and d["secondary"].get("denominator")]
                pooled_sec = round(sum(sec_nums) / sum(sec_dens) * 100.0, 2) if len(sec_nums) == len(ds) and sum(sec_dens) > 0 else None
                arms_out[arm_id] = {
                    "deliveries": ds,
                    "pooled_if_valid": {
                        "total_spend_usd": tot_spend,
                        "total_outcomes": tot_out,
                        "pooled_cpo_usd": round(tot_spend / tot_out, 2) if (tot_out and tot_out > 0) else None,
                        "pooled_secondary_pct": pooled_sec,
                        "eligible_deliveries_only_count": len(elig_ds),
                    },
                }
            ab_out.append({"comparison_id": comp["comparison_id"], "reported_on": comp["reported_on"], "arms": arms_out})

        return {
            "request": ctx["request"],
            "campaign_brief": ctx["campaign_brief"],
            "scopes": compact_scopes,
            "numerically_passing_candidates": self.list_numerically_passing(ctx),
            "underperforming_diagnostics": self.diagnose_underperforming(ctx),
            "ab_comparisons": ab_out,
        }

    def inspect_reference_delivery(self, delivery_id: str, as_of: str) -> dict[str, Any]:
        """Retrieve a benchmark/peer delivery filtered by as_of to evaluate comparability."""
        dl = self.repo.get_delivery(delivery_id)
        if not dl:
            return {"error": f"Unknown delivery_id: {delivery_id}"}
        sc = self.repo.get_scope(dl["scope_id"]) or {}
        return {
            "delivery": dl,
            "scope": sc,
            "ad": self.repo.ads.get(dl["ad_id"], {}),
            "outcome_reports": self.repo.get_outcome_reports(delivery_id, as_of),
            "secondary_reports": self.repo.get_secondary_reports(delivery_id, as_of),
            "video_segments": self.repo.get_video_segments(delivery_id, as_of),
        }
