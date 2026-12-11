"""规则回归：直接提取实际方法，隔离不可用的本机模型运行库。"""
import ast
import csv
from collections import OrderedDict
import json
import math
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

from tools.benchmark import FIELDS, REQUIRED_FIELDS, condition_table, read_labels, tally
from tools.calibrate import collect_decisions, summarize_favorites
from photo_cull.photo_formats import deduplicate_raw_jpg
from photo_cull.photo_grouping import detect_burst_groups
from photo_cull.photo_thresholds import THRESHOLDS
from photo_cull.photo_workflow import photo_rating

SOURCE = Path(__file__).resolve().parents[1] / "photo_cull"


def source_function(filename, name, class_name=None, **namespace):
    tree = ast.parse((SOURCE / filename).read_text(encoding="utf-8"))
    body = tree.body
    if class_name:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == class_name).body
    node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace[name]


class ReviewTests(unittest.TestCase):
    def test_condition_report_keeps_labeled_failures_and_supports_old_csv(self):
        session = dict(session="birds", split="test", profile="bird", kind="controlled",
                       files=["a.jpg", "b.jpg", "c.jpg"],
                       predictions={"a.jpg": {"grade": "D", "action": "discard", "focus_source": "bird"}})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "labels.csv"
            def write(fields):
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fields, extrasaction="ignore")
                    writer.writeheader()
                    for file, subject, conditions in (
                        ("a.jpg", "bird", "flight;flight; small_subject"),
                        ("b.jpg", "bird", "small_subject"),
                        ("c.jpg", "", ""),
                    ):
                        writer.writerow(dict(session="birds", split="test", profile="bird", file=file,
                                             subject=subject, decision="keep" if subject else "", conditions=conditions))
            write(FIELDS)
            manifest = {"sessions": [session]}
            labels = read_labels(path, manifest)
            self.assertEqual(labels["birds", "a.jpg"]["conditions"], "flight;small_subject")
            result = condition_table([session], labels)
            self.assertIn("| controlled/bird | small_subject | 1/2 | 1/2 | N/A | N/A | 0/1 |", result)
            self.assertIn("| controlled/bird | flight | 1/1 | 0/1 | N/A | N/A | 0/1 |", result)
            write(REQUIRED_FIELDS)
            self.assertEqual(condition_table([session], read_labels(path, manifest)), [])

    def test_blank_label_rows_do_not_count_as_annotated_failures(self):
        session = {"session": "test", "split": "test", "profile": "bird", "files": ["blank.jpg", "labeled.jpg"],
                   "predictions": {}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "labels.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, FIELDS)
                writer.writeheader()
                for file, focus in (("blank.jpg", " "), ("labeled.jpg", "blurred")):
                    writer.writerow(dict(session="test", split="test", profile="bird", file=file, focus=focus))
            labels = read_labels(path, {"sessions": [session]})
            self.assertEqual(list(labels), [("test", "labeled.jpg")])
            self.assertEqual(tally(session, labels)["labeled_failed"], 1)

    def test_review_raw_cache_reuses_pair_and_invalidates_changed_files(self):
        from threading import Lock

        frames = OrderedDict()
        loaded = []

        def decode(path):
            loaded.append(path)
            return SimpleNamespace(nbytes=8, flags=SimpleNamespace(writeable=True))

        review = source_function("photo_previews.py", "_read_review_image", RAW_EXTS={".nef"},
                                 _review_raw_lock=Lock(), _review_raw_frames=frames,
                                 _REVIEW_RAW_FRAME_MAX=10, _REVIEW_RAW_BYTES_MAX=16,
                                 _read_image_full=decode)
        a, b, c = map(Path, ("a.nef", "b.nef", "c.nef"))
        stats = SimpleNamespace(st_mtime_ns=1, st_size=8, st_ino=1)
        first = review(a, stats)
        review(b, stats)
        self.assertIs(review(a, stats), first)
        self.assertFalse(first.flags.writeable)
        review(c, stats)
        stats.st_mtime_ns += 1
        self.assertIsNot(review(a, stats), first)
        self.assertEqual([path for path, *_ in frames], [c, a])
        self.assertEqual(loaded, list(map(str, (a, b, c, a))))

    def test_benchmark_counts_failed_labeled_images(self):
        session = {"session": "test", "files": ["good.jpg", "broken.jpg"],
                   "predictions": {"good.jpg": {"grade": "A", "action": "keep", "focus_source": "face"}}}
        labels = {("test", file): {"subject": "person", "decision": "keep", "focus": focus,
                                   "eyes": "open", "scene": "", "favorite": ""}
                  for file, focus in (("good.jpg", "sharp"), ("broken.jpg", "blurred"))}
        counts = tally(session, labels)
        self.assertEqual(counts["human_keep"], 2)
        self.assertEqual(counts["failed_keep"], 1)
        self.assertEqual(counts["identified_subject"], 2)
        self.assertEqual(counts["subject_unavailable"], 1)
        self.assertEqual(counts["focus"], 1)
        self.assertEqual(counts["focus_hit"], 0)

    def test_calibration_uses_latest_saved_favorite_per_group(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = [dict(file=f"{i}.jpg", burst_group_id=1, burst_group_size=2, burst_group_rank=i)
                    for i in (1, 2)]
            for i, choices in enumerate((["2.jpg"], ["1.jpg"], []), 1):
                project = dict(results=rows, group_favorites=choices, saved_at=f"2026-12-0{i}")
                (root / f"{i}.json").write_text(json.dumps(project), encoding="utf-8")
                self.assertEqual(summarize_favorites(root), {2: 1} if i == 1 else {1: 1} if i == 2 else {})

    def test_batch_never_promotes_defects(self):
        adjust = source_function("analyzer.py", "batch_adjust_grades", "PhotoAnalyzer",
                                 math=math, SCORING=THRESHOLDS["scoring"])
        rows = [dict(grade="D", category="blurred", ai_score=90, action="discard")]
        rows += [dict(grade="C", category="closed_eyes_review", ai_score=80, action="discard")]
        rows += [dict(grade="B", category="selected", ai_score=60-i, action="keep") for i in range(6)]
        adjust(None, rows)
        self.assertEqual([r["grade"] for r in rows[:2]], ["D", "C"])
        self.assertEqual(rows[0]["action"], "discard")

    def test_burst_prefers_usable_photo(self):
        rows = [dict(file="a1.jpg", phash="00", grade="D", category="blurred", ai_score=99,
                     faces=[dict(face_sharpness=999)], action="discard"),
                dict(file="a2.jpg", phash="00", grade="B", category="selected", ai_score=50,
                     faces=[], action="keep")]
        detect_burst_groups(rows)
        self.assertTrue(rows[1]["burst_group_best"])
        self.assertEqual(rows[0]["grade"], "D")

    def test_burst_winner_still_requires_review(self):
        rows = [dict(file=f"a{i}.jpg", phash="00", grade="C", category="closed_eyes_review",
                     ai_score=60-i, faces=[], action="discard") for i in range(2)]
        detect_burst_groups(rows)
        winner = next(r for r in rows if r["burst_group_best"])
        self.assertEqual(winner["grade"], "C")
        self.assertEqual(winner["action"], "discard")

    def test_burst_uses_comparable_subject_detail_before_global_scores(self):
        rows = [dict(file=f"a{i}.jpg", phash="00", grade="B", category="selected",
                     ai_score=100 - i * 25, faces=[dict(face_sharpness=350 - i * 100)],
                     action="keep", subject_focus=dict(source="face", detail_ratio=ratio,
                                                       regions=[dict(measured_on="eyes")]))
                for i, ratio in enumerate((1.9, 2.3))]
        detect_burst_groups(rows)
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
        detect_burst_groups(rows, profile="bird")
        self.assertTrue(rows[1]["burst_group_best"])
        self.assertEqual(rows[2]["action"], "keep")

    def test_burst_does_not_discard_pending_focus_or_eye_review(self):
        for category in ("focus_review", "closed_eyes_review"):
            with self.subTest(category=category):
                rows = [dict(file="a1.jpg", phash="00", grade="B", category="selected", action="keep"),
                        dict(file="a2.jpg", phash="00", grade="C", category=category, action="keep")]
                detect_burst_groups(rows)
                classify = source_function("analyzer.py", "classify_categories_batch", "PhotoAnalyzer",
                                           photo_rating=photo_rating)
                classify(None, rows)
                self.assertFalse(rows[1]["burst_group_best"])
                self.assertEqual((rows[1]["category"], rows[1]["action"]), (category, "keep"))

    def test_burst_does_not_chain_incompatible_frames(self):
        rows = [dict(file=f"a{i}.jpg", phash=f"{value:016x}", grade="B", category="selected",
                     action="keep") for i, value in enumerate((0, (1 << 12) - 1, (1 << 24) - 1), 1)]
        detect_burst_groups(rows)
        self.assertEqual(rows[0]["burst_group_size"], 2)
        self.assertNotIn("burst_group_id", rows[2])

    def test_similar_across_time_is_only_a_review_group(self):
        rows = [dict(file=f"a{i}.jpg", phash="aabb", grade="B", category="selected", action="keep",
                     exif_datetime=f"2026-12-0{i}T00:00:00") for i in (1, 2)]
        detect_burst_groups(rows)
        classify = source_function("analyzer.py", "classify_categories_batch", "PhotoAnalyzer")
        classify(None, rows)
        self.assertEqual([r["burst_group_kind"] for r in rows], ["similar", "similar"])
        self.assertEqual([r["action"] for r in rows], ["keep", "keep"])
        self.assertEqual([r["category"] for r in rows], ["selected", "selected"])

    def test_import_pairs_only_jpegs_in_the_same_folder(self):
        paths = ["/one/A.JPG", "/two/A.JPG", "/one/A.PNG", "/one/a.ARW"]
        self.assertEqual(deduplicate_raw_jpg(paths), (paths[1:], 1))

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
