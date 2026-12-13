"""Generic CSV and SQLite campaign data ingestion layer."""

from __future__ import annotations

import csv
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional


def _to_opt_int(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    return int(float(val))


def _to_opt_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    return float(val)


class CampaignRepository:
    """Thread-safe read-only store loading campaign briefs, CSVs, or SQLite tables from a data directory."""

    def __init__(self, data_dir: Path, requests_file: Optional[Path] = None) -> None:
        self.data_dir = Path(data_dir)
        self.requests_file = Path(requests_file) if requests_file else self._resolve_requests_file()
        self.briefs = self._load_briefs()
        self.requests = self._load_requests()
        self.ads = self._load_ads()
        self._scopes = self._load_table("scopes.csv", "case_scopes.sqlite", "case_scopes")
        self._ad_limits = self._load_table("ad_limits.csv", "ad_limits.sqlite", "ad_limits")
        self._deliveries = self._load_table("deliveries.csv", "delivery_report.sqlite", "delivery_report")
        self._outcome_reports = self._load_table("outcome_reports.csv", "outcome_reports.sqlite", "outcome_reports")
        self._secondary_reports = self._load_table("secondary_reports.csv", "secondary_reports.sqlite", "secondary_reports")
        self._ab_tests = self._load_table("ab_tests.csv", "ab_tests.sqlite", "ab_tests")
        self._video_segments = self._load_table("video_segments.csv", "video_segment_metrics.sqlite", "video_segment_metrics")
        self._normalize_tables()

    def _resolve_requests_file(self) -> Path:
        for name in ("requests.csv", "marketing_requests.csv"):
            candidate = self.data_dir / name
            if candidate.exists():
                return candidate
        return self.data_dir / "requests.csv"

    def _connect_sqlite(self, db_name: str) -> sqlite3.Connection:
        db_path = (self.data_dir / db_name).resolve()
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def _load_table(self, csv_name: str, sqlite_name: str, sqlite_table: str) -> list[dict[str, Any]]:
        csv_path = self.data_dir / csv_name
        if csv_path.exists():
            with open(csv_path, newline="", encoding="utf-8") as f:
                return [dict(r) for r in csv.DictReader(f)]
        sqlite_path = self.data_dir / sqlite_name
        if sqlite_path.exists():
            with self._connect_sqlite(sqlite_name) as conn:
                return [dict(r) for r in conn.execute(f"SELECT * FROM {sqlite_table}").fetchall()]
        return []

    def _normalize_tables(self) -> None:
        for sc in self._scopes:
            sc["request_id"] = sc.get("request_id") or sc.get("case_id") or ""
            sc["eligible"] = _to_opt_int(sc.get("eligible")) if sc.get("eligible") is not None else 1
            sc["max_spend_usd"] = _to_opt_float(sc.get("max_spend_usd"))
        for lim in self._ad_limits:
            lim["max_spend_usd"] = _to_opt_float(lim.get("max_spend_usd"))
        for dl in self._deliveries:
            dl["spend_usd"] = float(dl.get("spend_usd") or 0.0)
        for out in self._outcome_reports:
            out["count"] = _to_opt_int(out.get("count"))
        for sec in self._secondary_reports:
            sec["numerator"] = _to_opt_int(sec.get("numerator"))
            sec["denominator"] = _to_opt_int(sec.get("denominator"))
        for vs in self._video_segments:
            vs["segment_start_ms"] = _to_opt_int(vs.get("segment_start_ms")) or 0
            vs["segment_end_ms"] = _to_opt_int(vs.get("segment_end_ms")) or 0
            vs["playbacks_at_start"] = _to_opt_int(vs.get("playbacks_at_start"))
            vs["cta_clicks"] = _to_opt_int(vs.get("cta_clicks"))

    def _load_briefs(self) -> dict[str, dict[str, str]]:
        briefs: dict[str, dict[str, str]] = {}
        for folder in ("briefs", "campaign_briefs"):
            brief_dir = self.data_dir / folder
            if not brief_dir.exists():
                continue
            for p in sorted(brief_dir.glob("*.md")):
                text = p.read_text(encoding="utf-8")
                m = re.search(r"\*\*Campaign ID\*\*\s+`([^`]+)`", text)
                cid = m.group(1) if m else p.stem
                briefs[cid] = {"file": f"{folder}/{p.name}", "content": text}
        return briefs

    def _load_requests(self) -> dict[str, dict[str, str]]:
        reqs: dict[str, dict[str, str]] = {}
        if not self.requests_file.exists():
            return reqs
        with open(self.requests_file, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rid = (row.get("request_id") or row.get("case_id") or "").strip()
                if not rid:
                    continue
                row["request_id"] = rid
                row["_source_file"] = self.requests_file.name
                reqs[rid] = row
        return reqs

    def _load_ads(self) -> dict[str, dict[str, Any]]:
        rows = self._load_table("ads.csv", "ads.sqlite", "ads")
        out: dict[str, dict[str, Any]] = {}
        for d in rows:
            raw_media = (d.get("media_path") or "").replace("|", "\n")
            d["media_files"] = [x.strip() for x in raw_media.split("\n") if x.strip()]
            out[d["ad_id"]] = d
        return out

    def list_request_ids(self) -> list[str]:
        return list(self.requests.keys())

    def get_brief(self, campaign_id: str) -> dict[str, Any]:
        if campaign_id not in self.briefs:
            return {"error": f"Unknown campaign_id: {campaign_id}"}
        return {"campaign_id": campaign_id, **self.briefs[campaign_id]}

    def get_scopes(self, request_id: str) -> list[dict[str, Any]]:
        return sorted(
            (dict(s) for s in self._scopes if s["request_id"] == request_id),
            key=lambda x: x["scope_id"],
        )

    def get_ad_limits(self, scope_id: str) -> list[dict[str, Any]]:
        return sorted(
            (dict(l) for l in self._ad_limits if l.get("scope_id") == scope_id),
            key=lambda x: (x.get("effective_on", ""), x.get("reported_on", ""), x.get("limit_id", "")),
            reverse=True,
        )

    def get_deliveries_for_scope(self, scope_id: str) -> list[dict[str, Any]]:
        return sorted(
            (dict(d) for d in self._deliveries if d.get("scope_id") == scope_id),
            key=lambda x: (x.get("delivery_date", ""), x["delivery_id"]),
        )

    def get_delivery(self, delivery_id: str) -> Optional[dict[str, Any]]:
        for d in self._deliveries:
            if d["delivery_id"] == delivery_id:
                return dict(d)
        return None

    def get_scope(self, scope_id: str) -> Optional[dict[str, Any]]:
        for s in self._scopes:
            if s["scope_id"] == scope_id:
                return dict(s)
        return None

    def get_outcome_reports(self, delivery_id: str, as_of: str) -> list[dict[str, Any]]:
        return sorted(
            (
                dict(o)
                for o in self._outcome_reports
                if o.get("delivery_id") == delivery_id and (o.get("reported_on") or "") <= as_of
            ),
            key=lambda x: (x.get("reported_on", ""), x.get("report_id", "")),
            reverse=True,
        )

    def get_secondary_reports(self, delivery_id: str, as_of: str) -> list[dict[str, Any]]:
        return sorted(
            (
                dict(s)
                for s in self._secondary_reports
                if s.get("delivery_id") == delivery_id and (s.get("reported_on") or "") <= as_of
            ),
            key=lambda x: (x.get("reported_on", ""), x.get("report_id", "")),
            reverse=True,
        )

    def get_video_segments(self, delivery_id: str, as_of: str) -> list[dict[str, Any]]:
        return sorted(
            (
                dict(v)
                for v in self._video_segments
                if v.get("delivery_id") == delivery_id and (v.get("reported_on") or "") <= as_of
            ),
            key=lambda x: x["segment_start_ms"],
        )

    def get_ab_tests(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        dset = set(delivery_ids)
        return sorted(
            (
                dict(a)
                for a in self._ab_tests
                if a.get("delivery_id") in dset and (a.get("reported_on") or "") <= as_of
            ),
            key=lambda x: (x.get("comparison_id", ""), x.get("arm_id", ""), x.get("delivery_id", "")),
        )

    def list_all_source_ids(self) -> dict[str, str]:
        """Map every known source ID to its effective/reported date for evidence verification."""
        dates: dict[str, str] = {}
        for o in self._outcome_reports:
            dates[o["report_id"]] = o.get("reported_on") or "0000-00-00"
        for s in self._secondary_reports:
            dates[s["report_id"]] = s.get("reported_on") or "0000-00-00"
        for lim in self._ad_limits:
            dates[lim["limit_id"]] = max(lim.get("effective_on") or "", lim.get("reported_on") or "") or "0000-00-00"
        for ab in self._ab_tests:
            dates[ab["comparison_id"]] = ab.get("reported_on") or "0000-00-00"
        for vs in self._video_segments:
            dates[vs["segment_report_id"]] = vs.get("reported_on") or "0000-00-00"
        for dl in self._deliveries:
            dates[dl["delivery_id"]] = dl.get("delivery_date") or "0000-00-00"
        for sc in self._scopes:
            dates[sc["scope_id"]] = "0000-00-00"
        for aid in self.ads:
            dates[aid] = "0000-00-00"
        for rid in self.requests:
            dates[rid] = "0000-00-00"
        for cid in self.briefs:
            dates[cid] = "0000-00-00"
        return dates
