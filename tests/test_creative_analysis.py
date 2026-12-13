"""Tests for multimodal creative inspection, image cropping, caching, and video frame sampling."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
import unittest

import cv2
import numpy as np

from campaign_analyst.analysis.creative import CreativeAnalyzer, _extract_video_frames_b64
from campaign_analyst.data import CampaignRepository
from campaign_analyst.llm import LLMResponse


SAMPLE_DATA_DIR = Path(__file__).resolve().parent.parent / "examples" / "sample_campaign"


class _StubVisionLLM:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        assert len(messages[0].images_b64) >= 1
        return LLMResponse(
            provider="gemini",
            model="gemini-3.7-flash",
            content=json.dumps({
                "scene_summary": "Product graphic with 40% OFF banner",
                "item_count": 1,
                "products_or_variants": ["commuter pack"],
                "all_visible_text": ["40% OFF SITEWIDE"],
                "locations_shown": [],
                "prices_or_discounts": ["40% OFF"],
                "visual_cues": ["red promotional ribbon"],
            }),
            tool_calls=[],
            prompt_tokens=150,
            output_tokens=40,
            thinking_tokens=0,
            wall_s=0.2,
        )


class TestCreativeAnalysis(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = CampaignRepository(SAMPLE_DATA_DIR)

    def test_text_only_ad_skips_vlm(self) -> None:
        creative = CreativeAnalyzer(self.repo, llm_client=None)
        res = creative.inspect(ad_id="ad_search_text")
        self.assertEqual(res["media_type"], "text_only")

    def test_image_inspection_and_disk_cache(self) -> None:
        stub = _StubVisionLLM()
        with tempfile.TemporaryDirectory() as td:
            cache_file = Path(td) / "media_cache.json"
            creative = CreativeAnalyzer(self.repo, llm_client=stub, cache_path=cache_file)

            first = creative.inspect(ad_id="ad_promo_banner", request_id_hint="req_01")
            self.assertFalse(first["cached"])
            self.assertIn("40% OFF", first["visual_analysis"]["prices_or_discounts"])
            self.assertEqual(stub.calls, 1)
            self.assertTrue(cache_file.exists())

            creative_reloaded = CreativeAnalyzer(self.repo, llm_client=stub, cache_path=cache_file)
            second = creative_reloaded.inspect(ad_id="ad_promo_banner", crop_top_pct=None)
            self.assertTrue(second["cached"])
            self.assertEqual(stub.calls, 1)

    def test_video_frame_extraction_window(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vid_path = Path(td) / "sample.mp4"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
            for i in range(20):
                writer.write(np.full((64, 64, 3), i * 10, dtype=np.uint8))
            writer.release()

            frames, meta = _extract_video_frames_b64(vid_path, start_ms=200, end_ms=1500, num_frames=3)
            self.assertEqual(len(frames), 3)
            self.assertEqual(meta["sampled_window_ms"], [200, 1500])


if __name__ == "__main__":
    unittest.main()
