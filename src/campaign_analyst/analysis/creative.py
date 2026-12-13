"""Multimodal creative asset analysis for single images, multi-slide carousels, crops, and video windows."""

from __future__ import annotations

import base64
import io
import json
import threading
from pathlib import Path
from typing import Any, Optional

import cv2
from PIL import Image

from ..data.ingestion import CampaignRepository
from ..llm.providers import LLMClient, LLMMessage


def _encode_image_b64(path: Path, crop_top_pct: Optional[float] = None) -> str:
    with Image.open(path) as im:
        if crop_top_pct is not None and 0 < crop_top_pct < 1.0:
            w, h = im.size
            im = im.crop((0, 0, w, max(1, int(round(h * crop_top_pct)))))
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_video_frames_b64(
    path: Path,
    start_ms: Optional[int] = None,
    end_ms: Optional[int] = None,
    num_frames: int = 3,
) -> tuple[list[str], dict[str, Any]]:
    cap = cv2.VideoCapture(str(path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur_ms = int((total_frames / fps) * 1000) if fps > 0 and total_frames > 0 else 0
        s_ms = 0 if start_ms is None else max(0, int(start_ms))
        e_ms = dur_ms if end_ms is None else min(dur_ms if dur_ms > 0 else int(end_ms), int(end_ms))
        if e_ms <= s_ms:
            e_ms = s_ms + 1000

        frames_b64: list[str] = []
        timestamps_ms: list[int] = []
        for i in range(max(1, num_frames)):
            t_ms = int(s_ms + (e_ms - s_ms) * (i / max(1, num_frames - 1))) if num_frames > 1 else s_ms
            if dur_ms > 0:
                t_ms = min(max(0, t_ms), max(0, dur_ms - 50))
            cap.set(cv2.CAP_PROP_POS_MSEC, t_ms)
            ok, frame = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=85)
            frames_b64.append(base64.b64encode(buf.getvalue()).decode("ascii"))
            timestamps_ms.append(t_ms)
    finally:
        cap.release()

    return frames_b64, {"duration_ms": dur_ms, "sampled_window_ms": [s_ms, e_ms], "timestamps_ms": timestamps_ms}


def _safe_json(text: str) -> Optional[dict[str, Any]]:
    t = (text or "").strip()
    if "```" in t:
        for part in t.split("```"):
            ps = part.strip()
            if ps.startswith("json"):
                ps = ps[4:].strip()
            if ps.startswith("{"):
                t = ps
                break
    try:
        val = json.loads(t)
        return val if isinstance(val, dict) else None
    except Exception:
        return None


class CreativeAnalyzer:
    """Inspects ad copy, images, carousels, crops, and video playback segments via cloud VLMs."""

    def __init__(
        self,
        repo: CampaignRepository,
        llm_client: Optional[LLMClient] = None,
        *,
        vision_provider: str = "auto",
        vision_model: str = "auto",
        cache_path: Optional[Path] = None,
    ) -> None:
        self.repo = repo
        self.llm = llm_client
        self.vision_provider = None if vision_provider == "auto" else vision_provider
        self.vision_model = None if vision_model == "auto" else vision_model
        self.cache_path = cache_path
        self._cache_lock = threading.Lock()
        self._media_cache: dict[str, Any] = {}
        if cache_path and cache_path.exists():
            self._media_cache = json.loads(cache_path.read_text(encoding="utf-8"))

    def save_cache(self) -> None:
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self._cache_lock:
            self.cache_path.write_text(json.dumps(self._media_cache, indent=2, ensure_ascii=False), encoding="utf-8")

    def inspect(
        self,
        *,
        ad_id: str,
        delivery_id: Optional[str] = None,
        crop_top_pct: Optional[float] = None,
        start_ms: Optional[int] = None,
        end_ms: Optional[int] = None,
        request_id_hint: str = "unknown",
    ) -> dict[str, Any]:
        ad = self.repo.ads.get(ad_id)
        if not ad:
            return {"error": f"Unknown ad_id: {ad_id}"}

        resolved_window = None
        if delivery_id and start_ms is None and end_ms is None:
            vsegs = self.repo.get_video_segments(delivery_id, "9999-12-31")
            if vsegs:
                start_ms = min(v["segment_start_ms"] for v in vsegs)
                end_ms = max(v["segment_end_ms"] for v in vsegs)
                resolved_window = [start_ms, end_ms]

        media_files = ad.get("media_files", [])
        if not media_files:
            return {
                "ad_id": ad_id,
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_type": "text_only",
                "visual_analysis": {"summary": "Text-only ad with no image or video attachment."},
            }

        crop_key = f"top{int(round(crop_top_pct * 100))}" if crop_top_pct is not None else "full"
        win_key = f"{start_ms}_{end_ms}" if (start_ms is not None or end_ms is not None) else "full"
        cache_key = f"{ad_id}|{crop_key}|{win_key}"

        with self._cache_lock:
            cached = self._media_cache.get(cache_key)
        if cached:
            return {
                "ad_id": ad_id,
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_files": media_files,
                "resolved_playback_window_ms": resolved_window,
                "crop_top_pct": crop_top_pct,
                "cached": True,
                "visual_analysis": cached,
            }

        if not self.llm:
            return {"error": "No LLMClient configured for live visual inspection on cache miss."}

        first_path = self.repo.data_dir / media_files[0]
        if not first_path.exists():
            return {"error": f"Creative asset file not found: {first_path}"}

        is_video = first_path.suffix.lower() in (".mp4", ".mov", ".webm")
        extra_meta: dict[str, Any] = {}
        if is_video:
            imgs_b64, extra_meta = _extract_video_frames_b64(first_path, start_ms=start_ms, end_ms=end_ms, num_frames=3)
            if not imgs_b64:
                return {"error": f"Unable to extract video frames from {first_path}"}
            prompt = (
                f"Inspect these {len(imgs_b64)} sequential frames from an ad video "
                f"(window {extra_meta['sampled_window_ms'][0]/1000:.1f}s to {extra_meta['sampled_window_ms'][1]/1000:.1f}s). "
                "Return ONLY JSON with: "
                '{"opening_scene": str, "scenes_chronological": [str], "all_visible_onscreen_text": [str], '
                '"products_or_ui_shown": [str], "prices_or_offers_shown": [str], "presenter_or_setting": str}.'
            )
            res = self.llm.chat(
                [LLMMessage(role="user", content=prompt, images_b64=imgs_b64)],
                json_mode=True,
                max_tokens=768,
                provider_override=self.vision_provider,
                model_override=self.vision_model,
                request_id=request_id_hint,
                stage="vision",
            )
            vis_parsed = _safe_json(res.content) or {"raw_description": res.content}
        elif len(media_files) == 1:
            img_b64 = _encode_image_b64(first_path, crop_top_pct=crop_top_pct)
            prompt = (
                "Inspect this ad image carefully. Read ALL visible text (small captions, addresses, prices, badges, labels) verbatim. "
                "Count distinct products/items shown, note variants/colors, and describe the scene. "
                'Return ONLY JSON: {"scene_summary": str, "item_count": integer_or_null, '
                '"products_or_variants": [str], "all_visible_text": [str], "locations_shown": [str], '
                '"prices_or_discounts": [str], "visual_cues": [str]}.'
            )
            res = self.llm.chat(
                [LLMMessage(role="user", content=prompt, images_b64=[img_b64])],
                json_mode=True,
                max_tokens=768,
                provider_override=self.vision_provider,
                model_override=self.vision_model,
                request_id=request_id_hint,
                stage="vision",
            )
            vis_parsed = _safe_json(res.content) or {"raw_description": res.content}
        else:
            slides = []
            for idx, rel in enumerate(media_files, start=1):
                slide_path = self.repo.data_dir / rel
                if not slide_path.exists():
                    slides.append({"slide": idx, "error": f"Missing slide file: {rel}"})
                    continue
                img_b64 = _encode_image_b64(slide_path, crop_top_pct=crop_top_pct)
                prompt = (
                    f"Inspect slide {idx} of {len(media_files)} in a carousel ad. "
                    "Read all visible text and describe products, colors, framing, or features shown. "
                    'Return ONLY JSON: {"slide": int, "summary": str, "variants_or_colors": [str], "visible_text": [str]}.'
                )
                res = self.llm.chat(
                    [LLMMessage(role="user", content=prompt, images_b64=[img_b64])],
                    json_mode=True,
                    max_tokens=512,
                    provider_override=self.vision_provider,
                    model_override=self.vision_model,
                    request_id=request_id_hint,
                    stage="vision",
                )
                slides.append(_safe_json(res.content) or {"slide": idx, "raw_description": res.content})
            vis_parsed = {"carousel_slide_count": len(media_files), "slides": slides}

        record = {"media_type": "video" if is_video else ("carousel" if len(media_files) > 1 else "image"), **extra_meta, **vis_parsed}
        with self._cache_lock:
            self._media_cache[cache_key] = record
        self.save_cache()

        return {
            "ad_id": ad_id,
            "ad_copy": ad.get("ad_copy"),
            "cta": ad.get("cta"),
            "media_files": media_files,
            "resolved_playback_window_ms": resolved_window,
            "crop_top_pct": crop_top_pct,
            "cached": False,
            "visual_analysis": record,
        }
