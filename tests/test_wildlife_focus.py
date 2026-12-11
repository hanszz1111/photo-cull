import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

if cv2 is not None:
    from photo_cull.wildlife_focus import WildlifeFocus, classify_wildlife_focus, corroborates_eye, measure_landmarks


@unittest.skipUnless(cv2 is not None, "OpenCV and NumPy required")
class WildlifeFocusTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.gray = rng.integers(20, 235, (240, 320), dtype=np.uint8)
        self.coords = np.array([[88, 75], [120, 96], [158, 80]])
        self.scores = [.98, .05, .96]

    def test_thread_setting_and_model_replacement_invalidate_measurements(self):
        with TemporaryDirectory() as directory:
            model_dir = Path(directory)
            with patch.dict("os.environ", {"AI_CULL_WILDLIFE_THREADS": "1"}):
                single = WildlifeFocus(None, model_dir)
            with patch.dict("os.environ", {"AI_CULL_WILDLIFE_THREADS": "2"}):
                dual = WildlifeFocus(None, model_dir)
            self.assertNotEqual(single.cache_variant("bird"), dual.cache_variant("bird"))
            before = dual.cache_variant("bird")
            (model_dir / "cub200_keypoint_resnet50.onnx").write_bytes(b"new weights")
            self.assertNotEqual(before, dual.cache_variant("bird"))

    def classify(self, gray, scores=None):
        regions = measure_landmarks(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), self.coords,
                                    self.scores if scores is None else scores, bird=True)
        return classify_wildlife_focus({"regions": regions}, "normal")

    def test_blurred_eye_and_head_are_not_rescued_by_sharp_wings(self):
        img = self.gray.copy()
        # Low-frequency edges stay measurable after blur, unlike smoothed white noise.
        texture = (127 + 90 * np.sin(np.arange(111) * np.pi / 11)).astype(np.uint8)
        img[22:129, 34:145] = cv2.GaussianBlur(np.tile(texture, (107, 1)), (0, 0), 4.5)
        self.assertEqual(self.classify(img)["status"], "blurred")

    def test_sharp_eye_is_accepted_with_blurred_body(self):
        img = self.gray.copy()
        img[135:] = cv2.GaussianBlur(img[135:], (0, 0), 5)
        self.assertEqual(self.classify(img)["status"], "sharp")

    def test_hidden_eye_with_visible_beak_remains_reviewable(self):
        result = self.classify(self.gray, [.06, .04, .96])
        self.assertEqual((result["status"], result["evidence"]), ("review", "beak"))

    def test_missing_subject_or_landmarks_remains_unknown(self):
        self.assertEqual(self.classify(self.gray, [.06, .04, .05])["status"], "unknown")

    def test_sharp_texture_at_an_unstable_bird_eye_location_needs_review(self):
        rect = (65, 80, 24, 24)
        scores = np.array([.90, .08])
        self.assertFalse(corroborates_eye(rect, np.array([[78, 130], [80, 90]]), scores))
        self.assertTrue(corroborates_eye(rect, np.array([[78, 96], [80, 91]]), scores))
        row = {"measured_on": "eye", "detail_ratio": 2.4, "region_ratio": 2.0,
               "confidence": .9, "stable": False}
        self.assertEqual(classify_wildlife_focus({"regions": [row]}, "normal")["status"], "review")
