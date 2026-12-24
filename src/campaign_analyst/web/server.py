"""Lightweight HTTP API and static web UI server for Campaign Analyst AI."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlparse

from .. import __version__
from ..agent.orchestrator import CampaignAnalystAgent
from ..analysis.campaign import CampaignAnalyzer
from ..analysis.creative import CreativeAnalyzer
from ..analysis.optimizer import BudgetOptimizer
from ..config import AnalystConfig, format_provider_chain, parse_provider_chain
from ..data.ingestion import CampaignRepository
from ..llm.providers import AllProvidersExhaustedError, LLMClient
from ..llm.usage import UsageLedger
from ..tools.registry import ToolRegistry
from ..validation.evidence import PlanValidator


STATIC_DIR = Path(__file__).resolve().parent / "static"


class WebAppState:
    """Thread-safe container holding loaded dataset, analysis engines, and optional run cache."""

    def __init__(
        self,
        data_dir: Path,
        *,
        provider_chain: Optional[list[tuple[str, str]]] = None,
        traces_dir: Path = Path("outputs/traces"),
        cache_dir: Path = Path("outputs/cache"),
    ) -> None:
        self._lock = threading.Lock()
        self.data_dir = Path(data_dir)
        self.traces_dir = Path(traces_dir)
        self.cache_dir = Path(cache_dir)
        self.cfg = AnalystConfig.from_env(data_dir=self.data_dir)
        if provider_chain:
            self.cfg.provider_chain = provider_chain
        self.repo = CampaignRepository(self.data_dir)
        self.analyzer = CampaignAnalyzer(self.repo)
        self.optimizer = BudgetOptimizer(self.analyzer)
        self.validator = PlanValidator(self.repo, self.analyzer)
        self.ledger = UsageLedger(self.cache_dir / "web_usage.jsonl")
        self.last_results: dict[str, dict[str, Any]] = {}

    def reload_dataset(self, new_data_dir: Path) -> dict[str, Any]:
        resolved = Path(new_data_dir)
        if not resolved.exists() or not resolved.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {resolved}")
        with self._lock:
            self.data_dir = resolved
            self.cfg = AnalystConfig.from_env(data_dir=resolved)
            self.repo = CampaignRepository(resolved)
            self.analyzer = CampaignAnalyzer(self.repo)
            self.optimizer = BudgetOptimizer(self.analyzer)
            self.validator = PlanValidator(self.repo, self.analyzer)
            self.last_results.clear()
        return {"data_dir": str(resolved), "request_count": len(self.repo.list_request_ids())}

    def build_llm(self, chain_override: str = "") -> LLMClient:
        chain = parse_provider_chain(chain_override) if chain_override.strip() else self.cfg.provider_chain
        return LLMClient(
            provider_chain=chain,
            gemini_rpm=self.cfg.gemini_rpm,
            groq_rpm=self.cfg.groq_rpm,
            mistral_rpm=self.cfg.mistral_rpm,
            groq_tpm=self.cfg.groq_tpm,
            rate_limit_max_wait_s=self.cfg.rate_limit_max_wait_s,
            ledger=self.ledger,
        )

    def list_requests(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for rid in self.repo.list_request_ids():
            req = self.repo.requests[rid]
            out.append({
                "request_id": rid,
                "campaign_id": req.get("campaign_id"),
                "as_of": req.get("as_of"),
                "budget_usd": float(req.get("budget_usd") or 0),
                "objective": req.get("objective"),
                "secondary_metric": req.get("secondary_metric"),
                "secondary_operator": req.get("secondary_operator"),
                "secondary_limit_pct": float(req.get("secondary_limit_pct") or 0),
                "question": req.get("question", ""),
                "has_result": rid in self.last_results,
            })
        return out

    def run_deterministic_preview(self, request_id: str) -> dict[str, Any]:
        ctx = self.analyzer.get_compact_context(request_id)
        if "error" in ctx:
            return ctx
        candidates = [
            {"ad_id": c["ad_id"], "scope_id": c["scope_id"]}
            for c in ctx["numerically_passing_candidates"]
        ]
        opt = self.optimizer.optimize_and_verify(request_id=request_id, eligible_candidates=candidates)
        return {
            "mode": "deterministic_preview",
            "request_id": request_id,
            "context": ctx,
            "optimization": opt,
        }

    def run_agent_analysis(self, request_id: str, chain_override: str = "") -> dict[str, Any]:
        if request_id not in self.repo.requests:
            return {"error": f"Unknown request_id: {request_id}"}
        llm = self.build_llm(chain_override=chain_override)
        creative = CreativeAnalyzer(
            self.repo,
            llm_client=llm,
            vision_provider=self.cfg.vision_provider,
            vision_model=self.cfg.vision_model,
            cache_path=self.cache_dir / "media_cache.json",
        )
        registry = ToolRegistry(self.repo, self.analyzer, creative, self.optimizer)
        agent = CampaignAnalystAgent(llm=llm, registry=registry, traces_dir=self.traces_dir)
        row = agent.analyze_request(request_id)
        audit = self.validator.validate_row(request_id, row, traces_dir=self.traces_dir)
        trace_path = self.traces_dir / f"{request_id}.json"
        trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else {}
        payload = {
            "mode": "agent",
            "request_id": request_id,
            "recommendation": {
                "request_id": row["request_id"],
                "allocations": json.loads(row["allocations_json"]),
                "unallocated_budget_usd": float(row["unallocated_budget_usd"]),
                "decision_metrics": json.loads(row["decision_metrics_json"]),
                "creative_recommendations": json.loads(row["creative_recommendations_json"]),
                "comparisons": json.loads(row["comparisons_json"]),
                "evidence_refs": json.loads(row["evidence_refs_json"]),
                "rationale": row["rationale"],
            },
            "validation": audit,
            "trace": trace,
        }
        with self._lock:
            self.last_results[request_id] = payload
        return payload


def make_handler(state: WebAppState):
    class CampaignHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path) -> None:
            if not path.exists() or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            ctype, _ = mimetypes.guess_type(str(path))
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                self._send_file(STATIC_DIR / "index.html")
                return
            if path.startswith("/static/"):
                rel = unquote(path[len("/static/"):]).lstrip("/")
                target = (STATIC_DIR / rel).resolve()
                if not str(target).startswith(str(STATIC_DIR.resolve())):
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                self._send_file(target)
                return
            if path.startswith("/api/media/"):
                rel = unquote(path[len("/api/media/"):]).lstrip("/")
                base = state.data_dir.resolve()
                target = (base / rel).resolve()
                if not str(target).startswith(str(base)):
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                self._send_file(target)
                return
            if path == "/api/health":
                self._send_json({"status": "ok"})
                return
            if path == "/api/status":
                keys = {
                    "gemini": bool(os.getenv("GEMINI_API_KEY", "").strip()),
                    "groq": bool(os.getenv("GROQ_API_KEY", "").strip()),
                    "mistral": bool(os.getenv("MISTRAL_API_KEY", "").strip()),
                    "openai_compat": bool(os.getenv("OPENAI_API_KEY", "").strip()),
                }
                self._send_json({
                    "data_dir": str(state.data_dir),
                    "provider_chain": format_provider_chain(state.cfg.provider_chain),
                    "configured_keys": keys,
                    "request_count": len(state.repo.list_request_ids()),
                })
                return
            if path == "/api/requests":
                self._send_json({"requests": state.list_requests()})
                return
            if path == "/api/context":
                rid = (qs.get("request_id") or [""])[0]
                ctx = state.analyzer.get_compact_context(rid)
                if "error" in ctx:
                    self._send_json(ctx, status=HTTPStatus.NOT_FOUND)
                    return
                # Attach media URLs for creative preview in UI
                for sc in ctx.get("scopes", []):
                    for dl in sc.get("deliveries", []):
                        ad = state.repo.ads.get(dl["ad_id"], {})
                        dl["media_urls"] = [f"/api/media/{m}" for m in ad.get("media_files", [])]
                self._send_json({"context": ctx, "cached_result": state.last_results.get(rid)})
                return
            if path == "/api/preview":
                rid = (qs.get("request_id") or [""])[0]
                res = state.run_deterministic_preview(rid)
                status = HTTPStatus.NOT_FOUND if "error" in res else HTTPStatus.OK
                self._send_json(res, status=status)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
            except Exception as e:
                self._send_json({"error": f"Invalid JSON body: {e}"}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/dataset":
                new_dir = str(body.get("data_dir") or "").strip()
                if not new_dir:
                    self._send_json({"error": "Missing data_dir"}, status=HTTPStatus.BAD_REQUEST)
                    return
                try:
                    info = state.reload_dataset(Path(new_dir))
                    self._send_json(info)
                except Exception as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/providers/probe":
                chain_str = str(body.get("provider_chain") or "")
                try:
                    llm = state.build_llm(chain_override=chain_str)
                    results = [llm.probe_provider(p, m) for p, m in llm.provider_chain]
                    self._send_json({"providers": results})
                except Exception as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/analyze":
                rid = str(body.get("request_id") or "").strip()
                chain_str = str(body.get("provider_chain") or "")
                if not rid:
                    self._send_json({"error": "Missing request_id"}, status=HTTPStatus.BAD_REQUEST)
                    return
                try:
                    res = state.run_agent_analysis(rid, chain_override=chain_str)
                    status = HTTPStatus.NOT_FOUND if "error" in res else HTTPStatus.OK
                    self._send_json(res, status=status)
                except AllProvidersExhaustedError as e:
                    self._send_json({"error": str(e), "category": "quota_exhausted"}, status=HTTPStatus.TOO_MANY_REQUESTS)
                except Exception as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")

    return CampaignHandler


def create_server(
    data_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    provider_chain: Optional[list[tuple[str, str]]] = None,
) -> ThreadingHTTPServer:
    state = WebAppState(data_dir=data_dir, provider_chain=provider_chain)
    return ThreadingHTTPServer((host, port), make_handler(state))


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Launch the Campaign Analyst AI web dashboard.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--data-dir", type=Path, default=Path("examples/sample_campaign"), help="Campaign dataset directory")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p.add_argument("--provider-chain", default="", help="Optional comma-separated `provider:model` override")
    args = p.parse_args(argv)

    chain = parse_provider_chain(args.provider_chain) if args.provider_chain.strip() else None
    srv = create_server(args.data_dir, host=args.host, port=args.port, provider_chain=chain)
    print(f"Campaign Analyst UI running at http://{args.host}:{args.port} (data: {args.data_dir})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
