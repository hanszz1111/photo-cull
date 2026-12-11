import unittest
import math
from types import SimpleNamespace

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

if cv2 is not None:
    from photo_cull.subject_focus import classify_subject_focus, face_review_eyes, main_faces, measure_subject_focus
    from photo_cull.wildlife_focus import WILDLIFE_PROFILES, classify_wildlife_focus

from test_review_regressions import source_function
from photo_cull.photo_workflow import photo_rating


@unittest.skipUnless(cv2 is not None, "OpenCV and NumPy required")
class SubjectFocusTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.gray = rng.integers(30, 220, (500, 700), dtype=np.uint8)
        self.face = dict(x=210, y=120, w=220, h=200)
        self.patch = np.full((200, 220), 100, dtype=np.uint8)
        for _ in range(60):
            x, y = map(int, rng.integers(0, 190, 2))
            cv2.line(self.patch, (x, y), (x + 25, y + 9), int(rng.integers(30, 230)), 2)

    def measure(self, patch, *, faces=None, landmarks=None, animals=None):
        self.gray[120:320, 210:430] = patch
        return measure_subject_focus(self.gray, [self.face] if faces is None else faces,
                                     landmarks or {}, animals or [], [])

    def test_sharp_background_does_not_hide_subject_blur(self):
        sharp = self.measure(self.patch)
        blurred = self.measure(cv2.GaussianBlur(self.patch, (0, 0), 4.5))
        self.assertEqual(classify_subject_focus(sharp, "normal")["status"], "sharp")
        self.assertEqual(classify_subject_focus(blurred, "normal")["status"], "blurred")

    def test_blurry_background_and_small_face_do_not_veto_sharp_subject(self):
        self.gray[:] = 128
        small_face = dict(x=20, y=20, w=65, h=64)
        measurement = self.measure(self.patch, faces=[small_face, self.face])
        self.assertEqual(len(measurement["regions"]), 1)
        self.assertEqual(classify_subject_focus(measurement, "normal")["status"], "sharp")

    def test_similar_sized_faces_with_mixed_focus_require_review(self):
        other = dict(x=20, y=120, w=170, h=195)
        self.gray[120:315, 20:190] = cv2.GaussianBlur(self.patch[:195, :170], (0, 0), 4.5)
        measurement = self.measure(self.patch, faces=[other, self.face])
        self.assertEqual(len(measurement["regions"]), 2)
        self.assertEqual(classify_subject_focus(measurement, "normal")["status"], "review")

    def test_detected_eyes_are_measured_in_image_coordinates(self):
        points = [SimpleNamespace(x=0, y=0) for _ in range(478)]
        for a, b, x, y in ((33, 133, 258, 194), (362, 263, 323, 194)):
            points[a] = SimpleNamespace(x=x / 700, y=y / 500)
            points[b] = SimpleNamespace(x=(x + 32) / 700, y=y / 500)
        measurement = self.measure(self.patch, landmarks={(210, 120, 220, 200): points})
        region = measurement["regions"][0]
        self.assertEqual(region["measured_on"], "eyes")
        self.assertEqual(len(region["eye_boxes"]), 2)
        left, top, width, height = region["eye_boxes"][0]
        self.assertAlmostEqual(left + width / 2, 274 / 700, places=4)
        self.assertAlmostEqual(top + height / 2, 194 / 500, places=4)
        points[133] = points[33]
        eyes = face_review_eyes(points, 700, 500)
        self.assertIsNone(eyes[0])
        self.assertEqual(eyes[1], region["eye_boxes"][1])

    def test_portrait_blink_needs_both_eyelids_and_blendshapes(self):
        eye_state = source_function("analyzer.py", "portrait_eye_state", "FaceAI", math=math)
        points = [SimpleNamespace(x=0, y=0) for _ in range(478)]
        for corners, lid, left in (((33, 133), (160, 144, 158, 153), .2),
                                   ((362, 263), (385, 380, 387, 373), .55)):
            points[corners[0]], points[corners[1]] = SimpleNamespace(x=left, y=.4), SimpleNamespace(x=left+.1, y=.4)
            for i, d in zip(lid, (-.025, .025, -.025, .025)):
                points[i] = SimpleNamespace(x=left+.05, y=.4+d)
        closed = {"eyeBlinkLeft": .72, "eyeBlinkRight": .76}
        opened = {"eyeBlinkLeft": .08, "eyeBlinkRight": .09}
        self.assertEqual(eye_state(points, closed, 600, 300), "review")
        self.assertEqual(eye_state(points, opened, 600, 300), "open")
        for i in (160, 144, 158, 153, 385, 380, 387, 373):
            points[i].y = .4
        self.assertEqual(eye_state(points, closed, 600, 300), "closed")
        points[160].x = -0.01
        self.assertEqual(eye_state(points, closed, 600, 300), "unknown")
        points[160].x = .25
        closed["eyeBlinkRight"] = float("nan")
        self.assertEqual(eye_state(points, closed, 600, 300), "unknown")

    def test_portrait_closed_eye_hard_reject_requires_sharp_subject(self):
        category = source_function("analyzer.py", "_compute_category", "PhotoAnalyzer",
                                   WILDLIFE_PROFILES=WILDLIFE_PROFILES, main_faces=main_faces)
        analyzer = SimpleNamespace(profile="portrait", options={"detect_closed_eyes": True}, th={})
        row = dict(faces=[dict(w=100, h=100, portrait_eye_state="closed")])
        self.assertEqual(category(analyzer, row, {"status": "sharp"})[0], "closed_eyes")
        self.assertEqual(category(analyzer, row, {"status": "unknown"})[0], "closed_eyes_review")

    def test_primary_faces_with_different_eye_states_are_kept_for_review(self):
        category = source_function("analyzer.py", "_compute_category", "PhotoAnalyzer",
                                   WILDLIFE_PROFILES=WILDLIFE_PROFILES, main_faces=main_faces)
        classify_result = source_function("analyzer.py", "_classify_result", "PhotoAnalyzer", main_faces=main_faces)
        analyzer = SimpleNamespace(profile="portrait", options={}, th={"grade_c": 40},
                                   _compute_stars=lambda _: 4)
        analyzer._compute_category = lambda result, focus: category(analyzer, result, focus)
        faces = [dict(w=110, h=100, portrait_eye_state="closed"),
                 dict(w=100, h=90, portrait_eye_state="open")]
        row = dict(faces=faces, face_count=2, ai_score=75, sharpness=100, brightness=128)
        focus = {"status": "sharp", "source": "face"}
        self.assertEqual(category(analyzer, row, focus)[0], "closed_eyes_review")
        result = classify_result(analyzer, row, focus)
        self.assertEqual((result["category"], result["action"]), ("closed_eyes_review", "keep"))
        row["faces"] = list(reversed(faces))
        self.assertEqual(category(analyzer, row, focus)[0], "closed_eyes_review")
        faces[1]["portrait_eye_state"] = "unknown"
        self.assertEqual(category(analyzer, row, focus)[0], "closed_eyes_review")
        faces[1]["portrait_eye_state"] = "closed"
        self.assertEqual(category(analyzer, row, focus)[0], "closed_eyes")
        faces[0]["portrait_eye_state"] = "open"
        faces[1]["w"] = 35
        self.assertNotIn(category(analyzer, row, focus)[0], ("closed_eyes", "closed_eyes_review"))

    def test_small_and_low_texture_subjects_are_unknown(self):
        flat = np.full(self.patch.shape, 120, dtype=np.uint8)
        low_texture = self.measure(flat)
        small = self.measure(self.patch, faces=[], animals=[dict(x=250, y=180, w=40, h=30)])
        self.assertEqual(classify_subject_focus(low_texture, "high")["status"], "unknown")
        self.assertEqual(classify_subject_focus(small, "high")["status"], "unknown")

    def test_animal_blur_requires_multiple_regions_agreeing(self):
        # Four textured tiles ensure the corroboration rule has observable edges.
        tile = np.repeat(np.array([50, 55, 95, 160, 190, 180, 105, 70], dtype=np.uint8), 5)
        texture = np.tile(np.resize(tile, 220), (200, 1))
        blurred = cv2.GaussianBlur(texture, (0, 0), 5)
        measurement = self.measure(blurred, faces=[], animals=[self.face])
        self.assertEqual(classify_subject_focus(measurement, "normal")["status"], "blurred")
        region = measurement["regions"][0]
        region["witnesses"] = region["witnesses"][:1]
        self.assertEqual(classify_subject_focus(measurement, "normal")["status"], "review")

    def test_unlocated_animal_in_wildlife_mode_is_kept_for_review(self):
        classify = source_function("analyzer.py", "classify", "PhotoAnalyzer",
                                   classify_subject_focus=classify_subject_focus,
                                   classify_wildlife_focus=classify_wildlife_focus,
                                   photo_rating=photo_rating,
                                   WILDLIFE_PROFILES=WILDLIFE_PROFILES)
        category = source_function("analyzer.py", "_compute_category", "PhotoAnalyzer",
                                   WILDLIFE_PROFILES=WILDLIFE_PROFILES)
        result = source_function("analyzer.py", "_classify_result", "PhotoAnalyzer",
                                 WILDLIFE_PROFILES=WILDLIFE_PROFILES)
        analyzer = SimpleNamespace(profile="wildlife", options={"detect_closed_eyes": False},
                                   th=dict(highlight_clip_th=.65, shadow_clip_th=.65,
                                           bright_flag=210, dark_flag=45))
        analyzer._compute_category = lambda row, focus: category(analyzer, row, focus)
        analyzer._classify_result = lambda row, focus: result(analyzer, row, focus)
        decision = classify(analyzer, dict(sharpness=30, brightness=120, ai_score=60))
        self.assertEqual((decision["grade"], decision["action"], decision["category"]),
                         ("C", "keep", "focus_review"))
        row = dict(sharpness=25, brightness=120, ai_score=20, bright_ratio=.80,
                   subject_focus=dict(source="bird", regions=[
                       dict(measured_on="eye", detail_ratio=2.3, region_ratio=2.4, confidence=.96)
                   ]))
        analyzer.profile = "bird"
        analyzer.th.update(grade_a=56)
        decision = classify(analyzer, row)
        self.assertEqual((decision["grade"], decision["action"]), ("B", "keep"))
        row["ai_score"] = 75
        self.assertEqual(classify(analyzer, row)["grade"], "A")
