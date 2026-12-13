"""Thread-safe usage, fallback, and cost accounting for LLM/VLM calls."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Optional


class UsageLedger:
    """Thread-safe tracker for model calls, fallback transitions, per-request handlers, and costs."""

    def __init__(self, log_path: Optional[Path] = None) -> None:
        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []
        self._events: list[dict[str, Any]] = []
        self._request_summaries: dict[str, dict[str, Any]] = {}
        self.log_path = log_path
        if log_path:
            log_path.parent.mkdir(parents=True, exist_ok=True)

    def _append_line(self, payload: dict[str, Any]) -> None:
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def record(
        self,
        *,
        request_id: str,
        stage: str,
        provider: str,
        model: str,
        prompt_tokens: int,
        output_tokens: int,
        thinking_tokens: int,
        wall_s: float,
        estimated_cost_usd: float = 0.0,
    ) -> None:
        entry = {
            "event_type": "call",
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "request_id": request_id,
            "stage": stage,
            "provider": provider,
            "model": model,
            "prompt_tokens": int(prompt_tokens or 0),
            "output_tokens": int(output_tokens or 0),
            "thinking_tokens": int(thinking_tokens or 0),
            "total_tokens": int(prompt_tokens or 0) + int(output_tokens or 0) + int(thinking_tokens or 0),
            "wall_s": round(wall_s, 3),
            "estimated_cost_usd": float(estimated_cost_usd),
        }
        with self._lock:
            self._records.append(entry)
            self._append_line(entry)

    def record_fallback(
        self,
        *,
        request_id: str,
        stage: str,
        from_provider: str,
        from_model: str,
        error_category: str,
        status_code: Optional[int],
        detail: str,
    ) -> None:
        entry = {
            "event_type": "fallback",
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "request_id": request_id,
            "stage": stage,
            "from_provider": from_provider,
            "from_model": from_model,
            "error_category": error_category,
            "status_code": status_code,
            "detail": detail[:240],
        }
        with self._lock:
            self._events.append(entry)
            self._append_line(entry)

    def record_request_summary(
        self,
        *,
        request_id: str,
        handled_by_provider: str,
        handled_by_model: str,
        providers_used: list[str],
        models_used: list[str],
        turns: int,
        wall_s: float,
    ) -> None:
        entry = {
            "event_type": "request_summary",
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "request_id": request_id,
            "handled_by_provider": handled_by_provider,
            "handled_by_model": handled_by_model,
            "providers_used": providers_used,
            "models_used": models_used,
            "turns": turns,
            "wall_s": round(wall_s, 3),
        }
        with self._lock:
            self._request_summaries[request_id] = entry
            self._append_line(entry)

    def load_existing(self) -> None:
        if not self.log_path or not self.log_path.exists():
            return
        with self._lock:
            self._records.clear()
            self._events.clear()
            self._request_summaries.clear()
            with open(self.log_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    etype = obj.get("event_type", "call")
                    if etype == "call":
                        self._records.append(obj)
                    elif etype == "fallback":
                        self._events.append(obj)
                    elif etype == "request_summary":
                        rid = obj.get("request_id") or obj.get("case_id")
                        if rid:
                            self._request_summaries[rid] = obj

    def summarize(self, num_requests: int) -> dict[str, Any]:
        with self._lock:
            recs = list(self._records)
            events = list(self._events)
            summaries = dict(self._request_summaries)

        by_model: dict[tuple[str, str], dict[str, Any]] = {}
        totals = {
            "calls": 0,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "thinking_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
            "wall_s": 0.0,
        }
        calls_by_req: dict[str, list[dict[str, Any]]] = {}
        for r in recs:
            rid = r.get("request_id") or r.get("case_id") or "unknown"
            calls_by_req.setdefault(rid, []).append(r)
            key = (r["provider"], r["model"])
            b = by_model.setdefault(
                key,
                {
                    "provider": r["provider"],
                    "model": r["model"],
                    "calls": 0,
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                    "thinking_tokens": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0,
                    "wall_s": 0.0,
                },
            )
            for k_src, k_dst in [
                ("prompt_tokens", "prompt_tokens"),
                ("output_tokens", "output_tokens"),
                ("thinking_tokens", "thinking_tokens"),
                ("total_tokens", "total_tokens"),
                ("estimated_cost_usd", "cost_usd"),
                ("wall_s", "wall_s"),
            ]:
                b[k_dst] += r[k_src]
                totals[k_dst] += r[k_src]
            b["calls"] += 1
            totals["calls"] += 1

        requests_by_provider: dict[str, int] = {}
        for rid, rcalls in calls_by_req.items():
            if rid in summaries:
                prov = summaries[rid]["handled_by_provider"]
            else:
                agent_recs = [x for x in rcalls if str(x.get("stage", "")).startswith("agent")] or rcalls
                prov = agent_recs[-1]["provider"]
            requests_by_provider[prov] = requests_by_provider.get(prov, 0) + 1
        for rid, s in summaries.items():
            if rid not in calls_by_req:
                prov = s["handled_by_provider"]
                requests_by_provider[prov] = requests_by_provider.get(prov, 0) + 1

        denom = max(1, num_requests)
        return {
            "num_requests": num_requests,
            "by_model": list(by_model.values()),
            "totals": totals,
            "avg_tokens_per_request": round(totals["total_tokens"] / denom, 2),
            "avg_cost_per_request_usd": round(totals["cost_usd"] / denom, 6),
            "requests_by_provider": requests_by_provider,
            "fallback_events_count": len(events),
        }


def write_usage_report(ledger: UsageLedger, num_requests: int, out_path: Path, run_label: str) -> None:
    """Render a clean Markdown report of token, latency, provider, and cost stats."""
    summary = ledger.summarize(num_requests=num_requests)
    totals = summary["totals"]
    lines = [
        "# Usage and Cost Report",
        "",
        f"- **Run scope:** {run_label} ({num_requests} requests)",
        f"- **Total model calls:** {totals['calls']}",
        f"- **Total input tokens:** {totals['prompt_tokens']:,}",
        f"- **Total output tokens:** {totals['output_tokens']:,}",
        f"- **Total reasoning/thinking tokens:** {totals['thinking_tokens']:,}",
        f"- **Total tokens:** {totals['total_tokens']:,}",
        f"- **Average tokens per request:** {summary['avg_tokens_per_request']:,}",
        f"- **Estimated total cost (USD):** ${totals['cost_usd']:.4f}",
        f"- **Fallback transitions logged:** {summary['fallback_events_count']}",
        "",
        "## Requests Handled by Provider",
        "",
        "| Provider | Requests Handled |",
        "| --- | ---: |",
    ]
    for prov, cnt in sorted(summary["requests_by_provider"].items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| {prov} | {cnt} |")
    lines.extend([
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Thinking Tokens | Total Tokens | Wall Time (s) | Est. Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for m in summary["by_model"]:
        lines.append(
            f"| {m['provider']} | `{m['model']}` | {m['calls']} | {m['prompt_tokens']:,} | "
            f"{m['output_tokens']:,} | {m['thinking_tokens']:,} | {m['total_tokens']:,} | "
            f"{m['wall_s']:.1f} | ${m['cost_usd']:.4f} |"
        )
    lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
