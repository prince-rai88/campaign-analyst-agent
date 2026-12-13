"""Deterministic budget allocation optimizer, cap reconciliation, and test feasibility calculator."""

from __future__ import annotations

import datetime as dt
import math
from typing import Any, Optional

from .campaign import CampaignAnalyzer


class BudgetOptimizer:
    """Computes budget splits, decision metrics, constraint checks, and test feasibility deterministically."""

    def __init__(self, analyzer: CampaignAnalyzer) -> None:
        self.analyzer = analyzer

    def optimize_and_verify(
        self,
        *,
        request_id: str,
        eligible_candidates: list[dict[str, Any]],
        excluded_candidates: Optional[list[dict[str, Any]]] = None,
        shared_caps: Optional[list[dict[str, Any]]] = None,
        mutually_exclusive_blocks: bool = False,
        proposed_test: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        ctx = self.analyzer.build_full_context(request_id)
        if "error" in ctx:
            return ctx

        req = ctx["request"]
        budget = float(req["budget_usd"])
        obj = req["objective"]
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_lim = float(req["secondary_limit_pct"])
        default_oval = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
        icost = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else 0.0

        scope_map = {s["scope_id"]: s for s in ctx["scopes"]}
        active_lim_map: dict[tuple[str, str], dict[str, Any]] = {}
        for sc in ctx["scopes"]:
            for lim in sc["active_ad_limits"]:
                active_lim_map[(sc["scope_id"], lim["ad_id"])] = lim

        decision_metrics: list[dict[str, Any]] = []
        for sc in ctx["scopes"]:
            if sc["eligible"] != 1:
                continue
            sid = sc["scope_id"]
            ads_in_scope: dict[str, list[dict[str, Any]]] = {}
            for dl in sc["deliveries"]:
                ads_in_scope.setdefault(dl["ad_id"], []).append(dl)

            for aid, dls in ads_in_scope.items():
                cand_match = [c for c in eligible_candidates if c.get("ad_id") == aid and c.get("scope_id") == sid]
                chosen_dids = cand_match[0].get("delivery_ids") if cand_match and cand_match[0].get("delivery_ids") else None
                use_dls = [d for d in dls if d["delivery_id"] in chosen_dids] if chosen_dids else dls
                if not use_dls:
                    use_dls = dls

                spend_sum = round(sum(float(d["spend_usd"]) for d in use_dls), 2)
                outs_list = [d["computed_metrics"]["qualifying_outcomes"] for d in use_dls]
                p_statuses = [d["computed_metrics"]["primary_status"] for d in use_dls]
                if all(o is not None for o in outs_list) and all(st == "confirmed" for st in p_statuses):
                    q_out = sum(outs_list)
                    p_status = "confirmed"
                elif any(st == "pending" for st in p_statuses):
                    q_out = None
                    p_status = "pending"
                elif any(st == "partial_window" for st in p_statuses):
                    q_out = outs_list[0]
                    p_status = "partial_window"
                else:
                    q_out = None
                    p_status = p_statuses[0] if p_statuses else "unavailable"

                oval = cand_match[0].get("unit_contribution_usd") if cand_match and cand_match[0].get("unit_contribution_usd") is not None else default_oval
                if obj == "cost_per_outcome":
                    pval = round(spend_sum / q_out, 2) if (q_out is not None and q_out > 0) else None
                    p_unit = "USD"
                elif obj == "net_value":
                    pval = round(q_out * ((oval or 0.0) - icost) - spend_sum, 2) if (q_out is not None and oval is not None) else None
                    p_unit = "USD"
                else:
                    pval = q_out
                    p_unit = "count"

                sec_reps = [d["secondary_reports"].get(sec_metric) for d in use_dls]
                if all(sr and sr["status"] == "confirmed" for sr in sec_reps):
                    num_sum = sum(sr["numerator"] for sr in sec_reps)
                    den_sum = sum(sr["denominator"] for sr in sec_reps)
                    s_val = round((num_sum / den_sum) * 100.0, 2) if den_sum > 0 else None
                    s_status = "confirmed" if s_val is not None else "unavailable"
                    meets = ((s_val <= sec_lim) if sec_op == "<=" else (s_val >= sec_lim)) if s_val is not None else None
                elif any(sr and sr["status"] == "pending" for sr in sec_reps):
                    num_sum = None
                    den_sum = sec_reps[0]["denominator"] if sec_reps[0] else None
                    s_val = None
                    s_status = "pending"
                    meets = None
                else:
                    num_sum = None
                    den_sum = None
                    s_val = None
                    s_status = "unavailable"
                    meets = None

                entry: dict[str, Any] = {
                    "ad_variant_id": aid,
                    "scope": {"scope_id": sid},
                    "spend_usd": spend_sum,
                    "qualifying_outcomes": q_out,
                    "primary": {"name": obj, "unit": p_unit, "value": pval, "status": p_status},
                    "secondary": {
                        "name": sec_metric,
                        "unit": "percent",
                        "value": s_val,
                        "status": s_status,
                        "limit": sec_lim,
                        "operator": sec_op,
                        "meets_limit": meets,
                    },
                }
                if num_sum is not None and den_sum is not None:
                    entry["secondary"]["numerator"] = num_sum
                    entry["secondary"]["denominator"] = den_sum
                decision_metrics.append(entry)

        warnings: list[str] = []
        valid_pool: list[dict[str, Any]] = []
        dm_lookup = {(d["ad_variant_id"], d["scope"]["scope_id"]): d for d in decision_metrics}

        num_passing = self.analyzer.list_numerically_passing(ctx)
        np_map = {(np["ad_id"], np["scope_id"]): np for np in num_passing}
        inc_pairs = {(c.get("ad_id"), c.get("scope_id")) for c in eligible_candidates}
        exc_pairs = set()
        exc_ad_only = set()
        for c in (excluded_candidates or []):
            if c.get("scope_id"):
                exc_pairs.add((c.get("ad_id"), c.get("scope_id")))
            elif c.get("ad_id"):
                exc_ad_only.add(c.get("ad_id"))

        missing_accounting = [
            f"{np['ad_id']}@{np['scope_id']}" for np in num_passing
            if (np["ad_id"], np["scope_id"]) not in inc_pairs
            and (np["ad_id"], np["scope_id"]) not in exc_pairs
            and np["ad_id"] not in exc_ad_only
        ]
        if missing_accounting:
            warnings.append(
                "OMITTED NUMERICALLY PASSING CANDIDATES (include in eligible_candidates or excluded_candidates with a semantic reason): "
                + ", ".join(missing_accounting)
            )

        for exc in (excluded_candidates or []):
            aid, sid = exc.get("ad_id"), exc.get("scope_id")
            matched_nps = [np_map[(aid, sid)]] if (aid, sid) in np_map else ([v for (a, _), v in np_map.items() if a == aid] if not sid else [])
            for np in matched_nps:
                pair = (np["ad_id"], np["scope_id"])
                r_low = (exc.get("reason") or "").lower()
                if any(k in r_low for k in (
                    "pending", "failed the", "failed secondary", "exceeds threshold", "exceeds limit", "exceeds the",
                    "higher cpo", "higher cost", "inferior", "cheaper", "won the ab", "lower volume", "budget constraint", "scope cap",
                    "underperforms", "deprioritize", "less efficient", "outperforms",
                )):
                    if "second" not in r_low and "audited" not in r_low and "unproven" not in r_low:
                        warnings.append(
                            f"CONTRADICTION ON {pair[0]}@{pair[1]}: Confirmed ({np['outcomes']} outcomes, CPO ${np['cpo_usd']}) "
                            f"and passes {sec_metric} ({np['secondary_pct']}% {sec_op} {sec_lim}%). Do not exclude compliant candidates solely for ranking."
                        )

        for cand in eligible_candidates:
            aid, sid = cand["ad_id"], cand["scope_id"]
            sc = scope_map.get(sid)
            if not sc:
                warnings.append(f"Rejected {aid}@{sid}: unknown scope_id.")
                continue
            if sc["eligible"] != 1:
                warnings.append(f"Rejected {aid}@{sid}: scope is not eligible (eligible=0).")
                continue
            if sc["max_spend_usd"] is not None and sc["max_spend_usd"] <= 0:
                warnings.append(f"Rejected {aid}@{sid}: scope max_spend_usd is $0.")
                continue
            dm = dm_lookup.get((aid, sid))
            if not dm:
                warnings.append(f"Rejected {aid}@{sid}: no delivery found in scope.")
                continue
            if dm["primary"]["status"] != "confirmed" or dm["qualifying_outcomes"] is None or dm["qualifying_outcomes"] <= 0:
                warnings.append(f"Rejected {aid}@{sid}: primary outcomes not confirmed > 0 (status={dm['primary']['status']}).")
                continue
            if dm["secondary"]["meets_limit"] is not True:
                warnings.append(f"Rejected {aid}@{sid}: secondary limit not met (status={dm['secondary']['status']}).")
                continue

            lim = active_lim_map.get((sid, aid))
            ad_cap = float(lim["max_spend_usd"]) if lim and lim["max_spend_usd"] is not None else (float(sc["max_spend_usd"]) if sc["max_spend_usd"] is not None else budget)
            if ad_cap <= 0:
                warnings.append(f"Rejected {aid}@{sid}: active ad_limit max_spend_usd is $0 ({lim['reason'] if lim else ''}).")
                continue

            spend = float(dm["spend_usd"])
            outcomes = int(dm["qualifying_outcomes"])
            oval = cand.get("unit_contribution_usd") if cand.get("unit_contribution_usd") is not None else default_oval
            block_price = cand.get("block_price_usd")

            if mutually_exclusive_blocks:
                bprice = float(block_price if block_price is not None else min(budget, ad_cap, float(sc["max_spend_usd"]) if sc["max_spend_usd"] is not None else budget))
                if bprice > budget or bprice > ad_cap or (sc["max_spend_usd"] is not None and bprice > sc["max_spend_usd"]):
                    warnings.append(f"Rejected block {aid}@{sid}: block price ${bprice} exceeds caps/budget.")
                    continue
                proj_outcomes = math.floor(bprice * (outcomes / spend))
                if obj == "net_value":
                    if oval is None:
                        warnings.append(f"Missing unit_contribution_usd for net_value block {aid}@{sid}.")
                        continue
                    block_val = round(proj_outcomes * (float(oval) - icost) - bprice, 2)
                    if block_val <= 0:
                        warnings.append(f"Rejected block {aid}@{sid}: projected net_value ${block_val} <= 0.")
                        continue
                    score = block_val
                else:
                    score = float(proj_outcomes)
                valid_pool.append({"aid": aid, "sid": sid, "cap": bprice, "score": score})
            else:
                if obj == "net_value":
                    if oval is None:
                        warnings.append(f"Missing unit_contribution_usd for net_value candidate {aid}@{sid}.")
                        continue
                    nv = outcomes * (float(oval) - icost) - spend
                    if nv <= 0:
                        warnings.append(f"Rejected {aid}@{sid}: historical net_value ${round(nv, 2)} <= 0.")
                        continue
                    score = nv / spend
                else:
                    score = outcomes / spend
                valid_pool.append({"aid": aid, "sid": sid, "cap": ad_cap, "score": score})

        allocations: list[dict[str, Any]] = []
        rem_budget = budget
        if valid_pool:
            valid_pool.sort(key=lambda x: (-x["score"], x["aid"], x["sid"]))
            if mutually_exclusive_blocks:
                best = valid_pool[0]
                amt = int(best["cap"]) if float(best["cap"]).is_integer() else round(best["cap"], 2)
                allocations.append({"ad_variant_id": best["aid"], "scope": {"scope_id": best["sid"]}, "allocation_usd": amt})
                rem_budget = round(budget - amt, 2)
            else:
                rem_scope = {
                    s["scope_id"]: (float(s["max_spend_usd"]) if s["max_spend_usd"] is not None else budget)
                    for s in ctx["scopes"] if s["eligible"] == 1
                }
                shared_rem: list[tuple[set[str], float]] = []
                if shared_caps:
                    for sh in shared_caps:
                        shared_rem.append((set(sh["ad_ids"]), float(sh["max_spend_usd"])))

                for item in valid_pool:
                    aid, sid, cap = item["aid"], item["sid"], item["cap"]
                    room = min(rem_budget, rem_scope.get(sid, 0.0), cap)
                    for ad_set, srem in shared_rem:
                        if aid in ad_set:
                            room = min(room, srem)
                    if room > 1e-6:
                        amt = int(room) if abs(room - round(room)) < 1e-6 else round(room, 2)
                        allocations.append({"ad_variant_id": aid, "scope": {"scope_id": sid}, "allocation_usd": amt})
                        rem_budget = round(rem_budget - amt, 2)
                        rem_scope[sid] = round(rem_scope[sid] - amt, 2)
                        for idx, (ad_set, srem) in enumerate(shared_rem):
                            if aid in ad_set:
                                shared_rem[idx] = (ad_set, round(srem - amt, 2))

        unallocated = int(rem_budget) if abs(rem_budget - round(rem_budget)) < 1e-6 else round(rem_budget, 2)

        test_feasibility: Optional[dict[str, Any]] = None
        if proposed_test:
            num_arms = int(proposed_test.get("num_arms") if proposed_test.get("num_arms") is not None else 2)
            arm_media = float(proposed_test.get("arm_media_usd") or 0.0)
            setup_fee = float(proposed_test.get("setup_fee_usd") or 0.0)
            est_cost = round(num_arms * arm_media + setup_fee, 2)
            est_cost_out = int(est_cost) if est_cost.is_integer() else est_cost
            test_feasibility = {
                "estimated_cost_usd": est_cost_out,
                "available_for_test_usd": unallocated,
                "fits_budget": est_cost <= unallocated + 1e-6,
            }
            if proposed_test.get("slot_date") and proposed_test.get("target_result_date"):
                start_d = dt.date.fromisoformat(proposed_test["slot_date"])
                target_d = dt.date.fromisoformat(proposed_test["target_result_date"])
                rec_per_arm = int(proposed_test.get("recipients_per_arm") or 0)
                avail_per_arm = proposed_test.get("available_per_arm")
                daily_cap = int(proposed_test.get("daily_capacity_per_arm") or 1)
                rev_days = int(proposed_test.get("review_days") or 0)
                del_days = math.ceil(rec_per_arm / daily_cap) if daily_cap > 0 and rec_per_arm > 0 else 0
                result_date = start_d + dt.timedelta(days=del_days + rev_days)
                cap_ok = True if avail_per_arm is None else (rec_per_arm <= int(avail_per_arm))
                test_feasibility["delivery_days"] = del_days
                test_feasibility["review_days"] = rev_days
                test_feasibility["earliest_result_date"] = result_date.isoformat()
                test_feasibility["has_recipient_capacity"] = cap_ok
                test_feasibility["fits_deadline"] = (result_date <= target_d) and cap_ok

        return {
            "allocations_json": allocations,
            "unallocated_budget_usd": unallocated,
            "decision_metrics_json": decision_metrics,
            "test_feasibility": test_feasibility,
            "warnings": warnings,
        }
