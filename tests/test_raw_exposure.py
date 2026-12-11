from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from photo_cull.analyzer import PhotoAnalyzer
from photo_cull.photo_exposure import is_exposure_bracket_pair, read_raw_exposure, sample_bayer
from photo_cull.photo_grouping import detect_burst_groups
from photo_cull.photo_workflow import export_sidecars


def frame(**changes):
    return {"file": "frame.nef", "brightness": 128, "ai_score": 75, "sharpness": 150,
            "exposure_analysis": {}, "subject_focus": {"source": "none", "regions": []}, **changes}


class RawExposureTests(unittest.TestCase):
    def setUp(self):
        self.analyzer = PhotoAnalyzer.__new__(PhotoAnalyzer)
        self.analyzer.set_strictness("normal")
        self.analyzer.set_profile("general")
        self.analyzer.set_options({})

    def test_preview_black_white_and_missing_sensor_evidence_do_not_reject_raw(self):
        for change in ({"bright_ratio": .12}, {"dark_ratio": .21}, {"brightness": 5},
                       {"ai_score": 18, "exposure_analysis": {"verdict": "underexposed", "severity": "mild"}},
                       {"raw_exposure": {"direction": "highlight", "status": "unavailable"}}):
            with self.subTest(change=change):
                result = self.analyzer.classify(frame(**change))
                self.assertEqual((result["grade"], result["action"], result["category"]),
                                 ("C", "keep", "exposure_review"))
        rendered = self.analyzer.classify(frame(file="frame.jpg", bright_ratio=.21,
                                                exposure_analysis={"verdict": "overexposed", "severity": "severe"}))
        self.assertEqual((rendered["grade"], rendered["action"]), ("D", "discard"))
        self.assertEqual(self.analyzer.classify(frame())["category"], "selected")

    def test_clipped_raw_with_confirmed_blur_still_has_independent_defect(self):
        row = frame(dark_ratio=.21, subject_focus={"source": "face", "regions": [
            {"detail_ratio": 1.1, "region_ratio": 1.1}]})
        result = self.analyzer.classify(row)
        self.assertEqual((result["grade"], result["action"], result["category"]), ("D", "discard", "blurred"))

    def test_bayer_uses_camera_levels_and_visible_phase(self):
        visible = np.tile(np.array([[200, 700], [350, 200]], dtype=np.uint16), (48, 48))
        pattern = np.array([[0, 1], [3, 2]], dtype=np.uint8)
        raw = SimpleNamespace(raw_pattern=pattern, color_desc=b"RGBG", raw_image_visible=visible,
                              sizes=SimpleNamespace(top_margin=0, left_margin=1),
                              raw_color=lambda y, x: int(pattern[y % 2, x % 2]),
                              white_level=1023, camera_white_level_per_channel=[700, 1023, 1023, 1023],
                              black_level_per_channel=[100, 200, 200, 200])
        result = sample_bayer(raw)
        self.assertEqual(result["clipped_channels"], {"R": 1, "G": 0, "B": 0})
        self.assertEqual((result["all_sites_clipped"], result["headroom_p99_ev"]), (0.0, 0.0))
        raw.raw_pattern = np.zeros((6, 6), dtype=np.uint8)
        self.assertEqual(sample_bayer(raw), {"status": "unavailable"})

    def test_libraw_sampling_failure_is_nonfatal(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "broken.nef"
            path.write_bytes(b"invalid RAW")
            self.assertEqual(read_raw_exposure(path), {"status": "unavailable"})

    def test_bracket_protection_keeps_complements_and_respects_hard_defects(self):
        base = {"camera": "camera", "aperture": 8, "iso": 100}
        settings = [{**base, "shutter": shutter, "bias": bias}
                    for shutter, bias in ((1 / 400, -2), (1 / 100, 0), (1 / 25, 2))]
        self.assertFalse(is_exposure_bracket_pair(settings[0], {**settings[1], "iso": 200}))
        self.assertFalse(is_exposure_bracket_pair(settings[0], {**settings[1], "bias": -2}))
        self.assertFalse(is_exposure_bracket_pair(settings[0], {**settings[1], "shutter": 1 / 800}))
        self.assertTrue(is_exposure_bracket_pair({**settings[0], "bias": None, "auto_bracket": True},
                                                {**settings[1], "bias": None, "auto_bracket": True}))
        rows = [frame(file=f"frame{i}.nef", exposure_settings=setting, phash="0" * 64,
                      grade="D" if i == 2 else "C", action="discard",
                      category="blurred" if i == 2 else "poor", reasons=[])
                for i, setting in enumerate(settings)]
        detect_burst_groups(rows)
        self.analyzer.classify_categories_batch(rows)
        self.assertEqual([row["burst_group_kind"] for row in rows], ["exposure_bracket"] * 3)
        self.assertEqual([row["action"] for row in rows], ["keep", "keep", "discard"])
        self.assertEqual(rows[2]["category"], "blurred")

    def test_raw_review_survives_burst_and_exports_without_reject_flag(self):
        with TemporaryDirectory() as work:
            paths = [Path(work) / f"frame{i}.nef" for i in range(2)]
            for path in paths:
                path.touch()
            rows = [frame(file=str(paths[0]), phash="0" * 64),
                    frame(file=str(paths[1]), bright_ratio=.12, phash="0" * 64)]
            rows = [{**row, **self.analyzer.classify(row)} for row in rows]
            detect_burst_groups(rows)
            self.analyzer.classify_categories_batch(rows)
            self.assertEqual((rows[1]["category"], rows[1]["action"]), ("exposure_review", "keep"))
            report = export_sidecars(rows[1:], {".nef"}, preview=True)
            self.assertEqual(report["counts"], {"2 星": 1})
            self.assertFalse(paths[1].with_suffix(".xmp").exists())


if __name__ == "__main__":
    unittest.main()
