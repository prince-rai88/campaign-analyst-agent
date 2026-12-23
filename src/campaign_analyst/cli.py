"""Command-line entry point for the AI Marketing Campaign Analyst Agent."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import sys
import threading
import time
from pathlib import Path
from typing import Optional

from . import __version__
from .agent.orchestrator import CampaignAnalystAgent
from .analysis.campaign import CampaignAnalyzer
from .analysis.creative import CreativeAnalyzer
from .analysis.optimizer import BudgetOptimizer
from .config import AnalystConfig, format_provider_chain, parse_provider_chain
from .data.ingestion import CampaignRepository
from .llm.providers import AllProvidersExhaustedError, LLMClient
from .llm.usage import UsageLedger, write_usage_report
from .tools.registry import ToolRegistry
from .validation.evidence import PlanValidator


CSV_HEADER = [
    "request_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the AI Marketing Campaign Analyst Agent.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--data-dir", type=Path, required=True, help="Directory containing campaign CSVs/SQLites, briefs/, and media/")
    p.add_argument("--requests-file", type=Path, default=None, help="Optional override path to requests CSV")
    p.add_argument("--request-id", nargs="+", dest="request_ids", help="Run only specific request_id(s)")
    p.add_argument("--list-requests", action="store_true", help="List available request IDs from the dataset and exit")
    p.add_argument("--json", action="store_true", dest="json_output", help="Emit JSON output (currently applies to --list-requests)")
    p.add_argument("--limit", type=int, default=0, help="Limit number of requests to process")
    p.add_argument("--output", type=Path, default=Path("outputs/recommendations.csv"), help="Output recommendations CSV path")
    p.add_argument("--traces-dir", type=Path, default=Path("outputs/traces"), help="Directory to store per-request execution traces")
    p.add_argument("--cache-dir", type=Path, default=Path("outputs/cache"), help="Directory for checkpoints, media cache, and usage logs")
    p.add_argument("--provider-chain", default="", help="Comma-separated `provider:model` fallback chain")
    p.add_argument("--vision-provider", default="", help="Optional VLM provider override (default: auto)")
    p.add_argument("--vision-model", default="", help="Optional VLM model override (default: auto)")
    p.add_argument("--workers", type=int, default=1, help="Concurrent request worker threads")
    p.add_argument("--resume", action="store_true", help="Resume from existing checkpoint without re-running completed requests")
    p.add_argument("--skip-probe", action="store_true", help="Skip initial zero-charge API endpoint readiness probe")
    p.add_argument("--validate", action="store_true", help="Run PlanValidator audit over the generated output CSV")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    cfg = AnalystConfig.from_env(data_dir=args.data_dir)
    if args.provider_chain.strip():
        cfg.provider_chain = parse_provider_chain(args.provider_chain)
    if args.vision_provider.strip():
        cfg.vision_provider = args.vision_provider.strip()
    if args.vision_model.strip():
        cfg.vision_model = args.vision_model.strip()

    repo = CampaignRepository(cfg.data_dir, requests_file=args.requests_file)
    if args.list_requests:
        rows = []
        for rid in repo.list_request_ids():
            req = repo.requests.get(rid, {})
            campaign = req.get("campaign_id", "")
            as_of = req.get("as_of") or req.get("as_of_date", "")
            if args.json_output:
                rows.append(
                    {
                        "request_id": rid,
                        "campaign_id": campaign,
                        "as_of": as_of,
                        "budget_usd": req.get("budget_usd", ""),
                        "objective": req.get("objective", ""),
                    }
                )
            else:
                details = " ".join(part for part in (campaign, as_of) if part)
                print(f"{rid} ({details})" if details else rid)
        if args.json_output:
            print(json.dumps(rows, indent=2))
        return 0

    analyzer = CampaignAnalyzer(repo)
    optimizer = BudgetOptimizer(analyzer)

    target_ids = list(args.request_ids) if args.request_ids else repo.list_request_ids()
    if args.limit and args.limit > 0:
        target_ids = target_ids[: args.limit]
    if not target_ids:
        print("No requests found to analyze.", file=sys.stderr)
        return 1

    cache_dir = Path(args.cache_dir)
    ckpt_path = cache_dir / "checkpoint.jsonl"
    usage_jsonl = cache_dir / "usage.jsonl"

    if not args.resume:
        for p in (ckpt_path, usage_jsonl):
            if p.exists():
                p.unlink()

    ledger = UsageLedger(usage_jsonl)
    if args.resume:
        ledger.load_existing()

    completed: dict[str, dict[str, str]] = {}
    if args.resume and ckpt_path.exists():
        with open(ckpt_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    rid = rec.get("request_id") or rec.get("case_id")
                    if rid:
                        completed[rid] = rec

    llm = LLMClient(
        provider_chain=cfg.provider_chain,
        gemini_rpm=cfg.gemini_rpm,
        groq_rpm=cfg.groq_rpm,
        mistral_rpm=cfg.mistral_rpm,
        groq_tpm=cfg.groq_tpm,
        rate_limit_max_wait_s=cfg.rate_limit_max_wait_s,
        ledger=ledger,
    )
    print(f"Provider chain: {format_provider_chain(llm.provider_chain)}", flush=True)
    if not args.skip_probe:
        for prov, mod in llm.provider_chain:
            status = llm.probe_provider(prov, mod)
            state = "READY" if status["ready"] else f"SKIP ({status['reason']})"
            print(f"  [probe] {prov}:{mod} -> {state}", flush=True)

    pending_ids = [rid for rid in target_ids if rid not in completed]
    print(f"Requests: total={len(target_ids)}, already_done={len(completed)}, pending={len(pending_ids)}, workers={args.workers}", flush=True)

    if pending_ids and not llm.has_any_available_endpoint():
        print(
            f"[PAUSED] All configured API providers are exhausted or missing keys. Checkpoint preserved at {ckpt_path}.",
            flush=True,
        )
        return 2

    creative = CreativeAnalyzer(
        repo,
        llm_client=llm,
        vision_provider=cfg.vision_provider,
        vision_model=cfg.vision_model,
        cache_path=cache_dir / "media_cache.json",
    )
    registry = ToolRegistry(repo=repo, analyzer=analyzer, creative=creative, optimizer=optimizer)
    agent = CampaignAnalystAgent(llm=llm, registry=registry, traces_dir=args.traces_dir)

    ckpt_lock = threading.Lock()
    stop_event = threading.Event()
    exhausted_abort = False
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    def _run_one(rid: str) -> tuple[str, Optional[dict[str, str]]]:
        if stop_event.is_set():
            return rid, None
        row = agent.analyze_request(rid)
        with ckpt_lock:
            completed[rid] = row
            with open(ckpt_path, "a", encoding="utf-8") as cf:
                cf.write(json.dumps(row, ensure_ascii=False) + "\n")
        return rid, row

    if pending_ids:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {pool.submit(_run_one, rid): rid for rid in pending_ids}
            done_cnt = 0
            for fut in concurrent.futures.as_completed(futs):
                rid = futs[fut]
                if fut.cancelled():
                    continue
                done_cnt += 1
                try:
                    _, row = fut.result()
                    if row is None:
                        continue
                    elapsed = time.perf_counter() - t0
                    print(f"  [{done_cnt}/{len(pending_ids)}] {rid} done ({elapsed:.1f}s elapsed)", flush=True)
                except AllProvidersExhaustedError as e:
                    if not stop_event.is_set():
                        stop_event.set()
                        exhausted_abort = True
                        for pf in futs:
                            pf.cancel()
                        print(f"  [PAUSED] Providers exhausted on {rid}: {e}", flush=True)
                except Exception as e:
                    if not stop_event.is_set():
                        print(f"  [ERROR] {rid}: {e}", flush=True)

    if exhausted_abort and len(completed) < len(target_ids):
        write_usage_report(ledger, len(completed), args.output.parent / "usage_report.md", "Partial Campaign Analysis Run")
        return 2

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER, lineterminator="\n")
        writer.writeheader()
        for rid in target_ids:
            if rid in completed:
                writer.writerow(completed[rid])
                written += 1

    print(f"Wrote {written}/{len(target_ids)} recommendations to {args.output}", flush=True)
    write_usage_report(ledger, len(target_ids), args.output.parent / "usage_report.md", "Campaign Analysis Run")

    if args.validate:
        validator = PlanValidator(repo=repo, analyzer=analyzer)
        audit = validator.validate_csv(
            args.output,
            traces_dir=args.traces_dir,
            report_out=args.output.parent / "validation_report.md",
            request_ids=target_ids,
        )
        print(f"Validation: PASS={audit['counts']['PASS']} WARN={audit['counts']['WARN']} FAIL={audit['counts']['FAIL']}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
