import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.benchmark import shadow_recommendations, tally
from photo_cull.photo_metrics import summarize_timings, timing_record
from photo_cull.photo_thresholds import THRESHOLDS, load_thresholds


class AuditRepairsTests(unittest.TestCase):
    def test_threshold_override_can_change_values_and_rejects_invalid_pairs(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "thresholds.json"
            data = json.loads(json.dumps(THRESHOLDS))
            data["presets"]["normal"]["grade_a"] += 1
            config.write_text(json.dumps(data))
            self.assertEqual(load_thresholds(config)["presets"]["normal"]["grade_a"],
                             THRESHOLDS["presets"]["normal"]["grade_a"] + 1)
            data["focus"]["subject"]["normal"] = [2.0, 1.0]
            config.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "soft"):
                load_thresholds(config)

    def test_cached_records_do_not_count_as_zero_stage_work(self):
        measured = timing_record(1, False, .1, {"decode": .02, "detection": .03, "final_score": .05})
        cached = timing_record(2, True, .001, {})
        summary = summarize_timings([measured, cached])
        self.assertEqual(summary["cache_hits"], 1)
        self.assertEqual(summary["decode_ms"], {"p50": 20, "p95": 20})
        self.assertEqual(summary["total_ms"], {"p50": 1, "p95": 100})

    def test_shadow_reorders_only_comparable_rows_without_mutating_them(self):
        rows = []
        for rank, score, category in [(1, 55, "selected"), (2, 70, "selected"), (3, 99, "focus_review")]:
            rows.append({"file": str(rank), "grade": "B", "burst_group_kind": "burst", "burst_group_id": 1,
                         "burst_group_rank": rank, "action": "keep" if rank == 1 else "discard",
                         "technical_category": category, "subject_focus": {"status": "sharp", "source": "face"},
                         "ai_detail": {"nima_score": score}})
        original = json.dumps(rows)
        result = shadow_recommendations(rows)
        self.assertEqual((result["1"]["rank"], result["2"]["rank"]), (2, 1))
        self.assertEqual(result["3"]["reason"], "technical_evidence")
        self.assertEqual(json.dumps(rows), original)
        rows[1]["ai_detail"]["nima_score"] = 55
        self.assertEqual(shadow_recommendations(rows)["1"]["reason"], "tied_score")

    def test_top1_counts_scenes_with_multiple_equivalent_favorites_once(self):
        files = ["one", "two"]
        session = {"session": "test", "files": files, "predictions": {
            name: {"burst_group_id": 1, "burst_group_kind": "burst", "burst_group_rank": rank,
                   "action": "keep" if rank == 1 else "discard", "grade": "B"}
            for rank, name in enumerate(files, 1)
        }}
        labels = {("test", name): {"subject": "", "decision": "keep", "focus": "", "eyes": "",
                                    "scene": "same", "favorite": "yes"} for name in files}
        counts = tally(session, labels)
        self.assertEqual((counts["top1_scene"], counts["preferred_scenes"], counts["ab_keep"]), (1, 1, 1))

    def test_phone_formats_share_orientation_and_preview_contract(self):
        from PIL import Image
        from pillow_heif import HeifImagePlugin  # registers HEIF
        from photo_cull import app

        with tempfile.TemporaryDirectory() as folder:
            for extension, codec in (("heic", "HEIF"), ("heif", "HEIF"), ("avif", "AVIF")):
                path = Path(folder) / f"测试.{extension}"
                image = Image.new("RGB", (160, 240), (230, 20, 30))
                image.save(path, format=codec)
                with Image.open(path) as source:
                    self.assertEqual(source.size, (160, 240))
                pixels = app.analyzer._imread(path)
                self.assertEqual(pixels.shape, (240, 160, 3))
                self.assertGreater(int(pixels[0, 0, 2]), int(pixels[0, 0, 0]))
                client = app.app.test_client()
                query = {"file": str(path), "x": 0.3, "y": 0.3, "w": 0.2, "h": 0.2}
                for route in ("thumbnail", "image", "image_full", "focus_crop"):
                    with client.get(f"/api/{route}", query_string=query) as response:
                        self.assertEqual(response.status_code, 200, (extension, route))
                        if route in ("image", "image_full"):
                            self.assertEqual(response.mimetype, "image/jpeg")

    def test_tilt_penalty_reaches_reason_without_altering_score(self):
        from photo_cull.analyzer import PhotoAnalyzer

        analyzer = PhotoAnalyzer()
        args = (1000, 120, [], 80)
        default = analyzer._compute_ai_score(*args)
        tilted = analyzer._compute_ai_score(*args, tilt_penalty=8)
        self.assertEqual(tilted["total"], default["total"])
        result = {"ai_detail": tilted, "ai_score": tilted["total"], "content_type": "architecture",
                  "sharpness": 1000, "brightness": 120}
        with patch.object(analyzer, "_compute_category", return_value=("selected", 4)):
            classified = analyzer.classify(result)
        self.assertIn("画面倾斜", classified["reasons"])


if __name__ == "__main__":
    unittest.main()
