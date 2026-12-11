import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

import cv2
import numpy as np

from photo_cull.analyzer import PhotoAnalyzer
from photo_cull.photo_grouping import detect_burst_groups
from photo_cull.photo_metrics import clip_stats, exposure_severity
from photo_cull.photo_preferences import _delta, comparable, mean_evidence, mean_weights, missing_features
from photo_cull.photo_thresholds import THRESHOLDS, load_thresholds
from photo_cull.photo_workflow import export_sidecars
from test_photo_preferences import burst


class ScoringReviewTests(unittest.TestCase):
    def setUp(self):
        self.analyzer = PhotoAnalyzer.__new__(PhotoAnalyzer)
        self.analyzer.set_options({})
        self.analyzer.set_profile("general")
        self.analyzer.set_strictness("normal")

    def row(self, gray=None, score=58, **changes):
        self.gray = gray if gray is not None else np.full((100, 100), 125, np.uint8)
        exposure = self.analyzer._exposure_analysis(self.gray)
        return {"file": "frame.jpg", "ai_score": score, "sharpness": 120, "brightness": 125,
                "exposure_analysis": exposure, "dark_ratio": exposure["shadow_clip_pct"],
                "bright_ratio": exposure["highlight_clip_pct"], **changes}

    def test_clip_boundaries_and_severe_gate(self):
        pixels = np.array([[0, 7, 8, 247, 248, 255]], dtype=np.uint8)
        self.assertEqual(clip_stats(pixels), {"shadow": .333333, "highlight": .333333})
        for fraction, label in ((.0199, "none"), (.0201, "mild"), (.0799, "mild"),
                                (.0801, "moderate"), (.1599, "moderate"), (.1601, "severe")):
            self.assertEqual(exposure_severity(fraction, .02), label)
        image = np.full((100, 100), 125, np.uint8)
        image.ravel()[:204] = 9
        data = self.row(image)
        self.assertEqual(data["exposure_analysis"]["verdict"], "normal")
        self.assertEqual(self.analyzer.classify(data)["grade"], "A")
        image.ravel()[:1601] = 7
        data = self.row(image)
        self.assertEqual(data["dark_ratio"], clip_stats(image)["shadow"])
        self.assertEqual(self.analyzer.classify(data)["category"], "severe_underexposed")

    def test_golden_scoring_inputs(self):
        fixture = Path(__file__).with_name("fixtures") / "scoring_golden.tsv"
        with fixture.open(newline="", encoding="utf-8") as stream:
            cases = list(csv.DictReader(stream, delimiter="\t"))
        self.assertEqual(len(cases), 20)
        for case in cases:
            with self.subTest(case=case):
                sharp, brightness, composition = (int(case[key]) for key in ("sharpness", "brightness", "composition"))
                content = {"type": case["content"], "features": {"gray_span": int(case["contrast_span"]),
                           "gray_std": 45, "sat_mean": 40, "sat_std": 35}}
                score = self.analyzer._compute_ai_score(sharp, brightness, [], composition, content_type=content)["total"]
                self.assertLessEqual(abs(score - int(case["score"])), 1)
                result = self.analyzer.classify(self.row(score=score, sharpness=sharp, brightness=brightness))
                self.assertEqual(result["grade"], case["grade"])

    def test_model_does_not_change_grade_or_quality_score_and_bonus_is_bounded(self):
        for sharp in (15, 250, 300, 1555.5):
            args = (sharp, 125, [], 70)
            offline = self.analyzer._compute_ai_score(*args)
            modeled = self.analyzer._compute_ai_score(*args, nima_score=60)
            self.assertEqual(offline["total"], modeled["total"])
            self.assertEqual(self.analyzer.classify(self.row(score=offline["total"])),
                             self.analyzer.classify(self.row(score=modeled["total"])))
            self.assertLessEqual(abs(modeled["score_adjustment"]), 5)
        self.assertLess(offline["total"], 100)
        self.assertEqual(modeled["bonus_detail"]["sharp_bonus"], 5)
        self.assertEqual(modeled["nima_score"], 60)

    def test_batch_and_group_do_not_rewrite_absolute_grade(self):
        rows = [{**self.row(score=value), "file": f"img_{i+1:03d}.jpg", "phash": "0" * 64, "exif_datetime": "2026-12-10T10:00:00"}
                for i, value in enumerate((55, 55, 52, 43, 42))]
        rows = [{**row, **self.analyzer.classify(row)} for row in rows]
        original = [row["grade"] for row in rows]
        self.analyzer.batch_adjust_grades([*rows, {"category": "selected", "ai_score": None}])
        self.assertEqual(rows[0]["batch_percentile"], rows[1]["batch_percentile"])
        detect_burst_groups(rows)
        self.analyzer.classify_categories_batch(rows)
        self.assertEqual([row["grade"] for row in rows], original)
        self.assertTrue(all(row["stars"] == -1 for row in rows if not row["burst_group_best"]))

    def test_xmp_matches_rating_after_technical_cull(self):
        with TemporaryDirectory() as folder:
            for i, score in enumerate((60, 51, 38, 24, 56) * 4):
                raw = Path(folder) / f"frame{i}.nef"
                raw.touch()
                row = self.row(score=score, file=str(raw))
                result = {**row, **self.analyzer.classify(row)}
                self.assertEqual(export_sidecars([result], {".nef"})["written"], 1)
                rating = ElementTree.parse(raw.with_suffix(".xmp")).getroot()[0][0].get(
                    "{http://ns.adobe.com/xap/1.0/}Rating")
                self.assertEqual(int(rating), result["stars"])

    def test_wildlife_exposure_and_event_eye_are_reviewed(self):
        self.analyzer.set_profile("bird")
        row = self.row(exposure_analysis={"verdict": "overexposed", "severity": "severe"},
                       subject_focus={"source": "bird", "regions": [
                           {"measured_on": "eye", "detail_ratio": 2.4, "region_ratio": 2.1, "confidence": 1}]})
        result = self.analyzer.classify(row)
        self.assertEqual((result["category"], result["action"]), ("exposure_review", "keep"))
        self.analyzer.set_profile("event")
        result = self.analyzer.classify(self.row(faces=[{"eye_score": 10}], face_count=1))
        self.assertEqual((result["category"], result["action"]), ("closed_eyes_review", "keep"))

    def test_composition_does_not_reward_duplicate_faces_or_inconsistent_tilt(self):
        gray = np.zeros((300, 300), np.uint8)
        color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        face = (80, 80, 40, 40, 1.)
        one = self.analyzer._composition_score(color, [face], gray, negative_space=0)
        duplicate = self.analyzer._composition_score(color, [face] * 5, gray, negative_space=0)
        self.assertEqual(one, duplicate)
        from unittest.mock import patch
        lines = np.array([[[0, 0, 200, 17]], [[0, 40, 200, 22]], [[0, 80, 200, 97]]])
        with patch("photo_cull.analyzer.cv2.HoughLinesP", return_value=lines):
            self.assertEqual(self.analyzer._detect_tilt(gray), 0)

    def test_missing_preference_evidence_and_version_mismatch(self):
        delta = _delta([None, .8, .4, None, .1], [.4, .2, .4, .7, .1])
        self.assertEqual(missing_features(delta), ["nima_score", "color_score"])
        signals = [[.8, None, None, None, None], [None, .4, None, None, None]]
        margin, agreement, votes = mean_evidence(signals, mean_weights(signals), delta)
        self.assertAlmostEqual(margin, .6)
        self.assertEqual((agreement, votes), (1, 1))
        left, right = burst(1)
        left["ai_detail"]["scoring_version"] = "old"
        right["ai_detail"]["scoring_version"] = "new"
        self.assertFalse(comparable(left, right))

    def test_config_rejects_invalid_weights_multipliers_and_fractions(self):
        with TemporaryDirectory() as folder:
            config = Path(folder) / "thresholds.json"
            for key, value in (("contrast", 98), ("exposure_multipliers", [8, 4, 1]),
                               ("sharpness_fractions", [1., .4, .6, .3, .2])):
                data = json.loads(json.dumps(THRESHOLDS))
                (data["weights"]["general"] if key == "contrast" else data["scoring"])[key] = value
                config.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    load_thresholds(config)
            data = json.loads(json.dumps(THRESHOLDS))
            data.pop("scoring")
            data["version"] = "1"
            data["weights"] = {name: list(values.values()) for name, values in data["weights"].items()}
            config.write_text(json.dumps(data))
            self.assertEqual(load_thresholds(config), THRESHOLDS)


if __name__ == "__main__":
    unittest.main()
