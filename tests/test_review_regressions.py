"""规则回归：直接提取实际方法，隔离不可用的本机模型运行库。"""
import ast
import json
import re
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from calibrate import collect_decisions

ROOT = Path(__file__).resolve().parents[1]


def source_function(filename, name, class_name=None, **namespace):
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
    body = tree.body
    if class_name:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == class_name).body
    node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace[name]


class ReviewTests(unittest.TestCase):
    def burst_function(self):
        sequence = source_function("app.py", "_filename_sequence_key", Path=Path, re=re)
        distance = source_function("analyzer.py", "hamming_distance")
        return source_function("app.py", "detect_burst_groups", _filename_sequence_key=sequence,
                               hamming_distance=distance, Path=Path, datetime=datetime, timezone=timezone)

    def test_batch_never_promotes_defects(self):
        adjust = source_function("analyzer.py", "batch_adjust_grades", "PhotoAnalyzer")
        rows = [dict(grade="D", category="blurred", ai_score=90, action="discard")]
        rows += [dict(grade="C", category="closed_eyes_review", ai_score=80, action="discard")]
        rows += [dict(grade="B", category="selected", ai_score=60-i, action="keep") for i in range(6)]
        adjust(None, rows)
        self.assertEqual([r["grade"] for r in rows[:2]], ["D", "C"])
        self.assertEqual(rows[0]["action"], "discard")

    def test_burst_prefers_usable_photo(self):
        burst = self.burst_function()
        rows = [dict(file="a1.jpg", phash="00", grade="D", category="blurred", ai_score=99,
                     faces=[dict(face_sharpness=999)], action="discard"),
                dict(file="a2.jpg", phash="00", grade="B", category="selected", ai_score=50,
                     faces=[], action="keep")]
        burst(rows)
        self.assertTrue(rows[1]["burst_group_best"])
        self.assertEqual(rows[0]["grade"], "D")

    def test_burst_winner_still_requires_review(self):
        burst = self.burst_function()
        rows = [dict(file=f"a{i}.jpg", phash="00", grade="C", category="closed_eyes_review",
                     ai_score=60-i, faces=[], action="discard") for i in range(2)]
        burst(rows)
        winner = next(r for r in rows if r["burst_group_best"])
        self.assertEqual(winner["grade"], "C")
        self.assertEqual(winner["action"], "discard")

    def test_burst_uses_comparable_subject_detail_before_global_scores(self):
        rows = [dict(file=f"a{i}.jpg", phash="00", grade="B", category="selected",
                     ai_score=100 - i * 25, faces=[dict(face_sharpness=350 - i * 100)],
                     action="keep", subject_focus=dict(source="face", detail_ratio=ratio,
                                                       regions=[dict(measured_on="eyes")]))
                for i, ratio in enumerate((1.9, 2.3))]
        self.burst_function()(rows)
        self.assertTrue(rows[1]["burst_group_best"])

    def test_bird_burst_prefers_clearer_eye_over_aesthetic_score_and_unknown_frame(self):
        rows = [dict(file=f"a{i}.jpg", phash="00", grade="B", category="selected",
                     ai_score=95-i*15, action="keep",
                     subject_focus=dict(source="bird", status="sharp", evidence="eye",
                                        detail_ratio=ratio, regions=[dict(measured_on="eye")]))
                for i, ratio in enumerate((1.9, 2.4))]
        rows += [dict(file="a3.jpg", phash="00", grade="C", category="focus_review",
                      ai_score=100, action="keep", subject_focus=dict(source="bird", status="unknown",
                                                                     evidence="none", detail_ratio=None))]
        self.burst_function()(rows, profile="bird")
        self.assertTrue(rows[1]["burst_group_best"])
        self.assertEqual(rows[2]["action"], "keep")

    def test_burst_does_not_discard_pending_focus_or_eye_review(self):
        for category in ("focus_review", "closed_eyes_review"):
            with self.subTest(category=category):
                rows = [dict(file="a1.jpg", phash="00", grade="B", category="selected", action="keep"),
                        dict(file="a2.jpg", phash="00", grade="C", category=category, action="keep")]
                self.burst_function()(rows)
                classify = source_function("analyzer.py", "classify_categories_batch", "PhotoAnalyzer")
                classify(None, rows)
                self.assertFalse(rows[1]["burst_group_best"])
                self.assertEqual((rows[1]["category"], rows[1]["action"]), (category, "keep"))

    def test_burst_does_not_chain_incompatible_frames(self):
        rows = [dict(file=f"a{i}.jpg", phash=f"{value:016x}", grade="B", category="selected",
                     action="keep") for i, value in enumerate((0, (1 << 12) - 1, (1 << 24) - 1), 1)]
        self.burst_function()(rows)
        self.assertEqual(rows[0]["burst_group_size"], 2)
        self.assertNotIn("burst_group_id", rows[2])

    def test_similar_across_time_is_only_a_review_group(self):
        rows = [dict(file=f"a{i}.jpg", phash="aabb", grade="B", category="selected", action="keep",
                     exif_datetime=f"2026-12-0{i}T00:00:00") for i in (1, 2)]
        self.burst_function()(rows)
        classify = source_function("analyzer.py", "classify_categories_batch", "PhotoAnalyzer")
        classify(None, rows)
        self.assertEqual([r["burst_group_kind"] for r in rows], ["similar", "similar"])
        self.assertEqual([r["action"] for r in rows], ["keep", "keep"])
        self.assertEqual([r["category"] for r in rows], ["selected", "selected"])

    def test_import_pairs_only_jpegs_in_the_same_folder(self):
        deduplicate = source_function("analyzer.py", "deduplicate_raw_jpg",
                                      Path=Path, RAW_EXTS={".arw"},
                                      SUPPORTED_EXTS={".arw", ".jpg", ".png"})
        paths = ["/one/A.JPG", "/two/A.JPG", "/one/A.PNG", "/one/a.ARW"]
        self.assertEqual(deduplicate(paths), (paths[1:], 1))

    def test_duplicate_preserves_defect_reason(self):
        classify = source_function("analyzer.py", "classify_categories_batch", "PhotoAnalyzer")
        row = dict(burst_group_id=1, burst_group_best=False, category="blurred")
        classify(None, [row])
        self.assertEqual(row["technical_category"], "blurred")

    def test_feedback_ignores_views_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            project = dict(results=[dict(file="/photos/a.jpg", filename="a.jpg", action="discard")],
                           reviewed_files=["a.jpg"], saved_at="2026-09-01")
            path = Path(folder) / "one.json"
            path.write_text(json.dumps(project))
            self.assertEqual(collect_decisions(folder), [])
            project["manual_overrides"] = {"a.jpg": dict(action="keep")}
            path.write_text(json.dumps(project))
            project["saved_at"] = "2026-09-02"
            (Path(folder) / "two.json").write_text(json.dumps(project))
            self.assertEqual(len(collect_decisions(folder)), 1)


if __name__ == "__main__":
    unittest.main()
