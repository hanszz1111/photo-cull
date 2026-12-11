import tempfile
import unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from xml.etree import ElementTree as ET

from photo_cull.photo_workflow import export_photos, export_sidecars, iter_analysis_jobs, project_favorites, project_subject_choices, read_job, save_job
from test_review_regressions import source_function
from types import SimpleNamespace
import threading


class WorkflowTests(unittest.TestCase):
    def test_export_preflight_and_move_preserve_existing_and_ambiguous_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = {}
            for name in ("left/Same.jpg", "right/same.JPG", "left/old.jpg", "left/new.jpg", "精选/OLD.JPG"):
                path = folder / name
                path.parent.mkdir(exist_ok=True)
                path.write_text(name, encoding="utf-8")
                files[name] = path
            rows = [dict(file=str(path), action="keep") for name, path in files.items() if not name.startswith("精选")]
            plan = export_photos(rows, folder, "move", preview=True)
            self.assertEqual(plan["files"], [str(files["left/new.jpg"])])
            self.assertEqual(len(plan["skipped"]), 3)
            self.assertTrue(files["left/new.jpg"].exists())
            self.assertFalse((folder / "精选/new.jpg").exists())
            result = export_photos(rows, folder, "move")
            self.assertEqual(result["kept"], 1)
            self.assertEqual(len(result["skipped"]), 3)
            self.assertFalse(files["left/new.jpg"].exists())
            self.assertEqual((folder / "精选/new.jpg").read_text(encoding="utf-8"), "left/new.jpg")
            for name, path in files.items():
                if name != "left/new.jpg":
                    self.assertEqual(path.read_text(encoding="utf-8"), name)

    def test_project_favorites_keep_one_valid_member_per_group(self):
        rows = [{"file": f"{name}.jpg", "burst_group_id": group, "burst_group_size": 2 if group else 1}
                for name, group in (("a", 1), ("b", 1), ("c", 2), ("d", None))]
        favorites = ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "other.jpg"]
        self.assertEqual(project_favorites(favorites, rows), ["a.jpg", "c.jpg"])

    def test_saved_primary_face_must_belong_to_project_and_have_a_valid_box(self):
        choices = {"a.jpg": [.2, .3, .4, .4], "outside.jpg": [.1, .1, .2, .2],
                   "b.jpg": [.8, .1, .3, .2], "c.jpg": [0, 0, float("nan"), .2],
                   "d.jpg": [False, 0, .2, .2]}
        rows = [{"file": name} for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg")]
        self.assertEqual(project_subject_choices(choices, rows), {"a.jpg": choices["a.jpg"]})
        self.assertEqual(project_subject_choices(None, rows), {})

    def test_cancel_stops_submission_and_returns_inflight_results(self):
        cancelled = threading.Event()
        with ThreadPoolExecutor(max_workers=3) as executor:
            jobs = iter_analysis_jobs(executor, range(500), lambda path, _: path,
                                      None, 3, cancelled)
            first = next(jobs)
            cancelled.set()
            finished = [first, *jobs]
        self.assertEqual(sorted(f.result() for _, _, f in finished), [0, 1, 2])

    def test_xmp_skips_raw_files_sharing_a_stem(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ("same.arw", "same.nef")]
            for path in paths:
                path.touch()
            report = export_sidecars([{"file": str(paths[0])}], {".arw", ".nef"})
            self.assertEqual(report["written"], 0)
            self.assertEqual(len(report["skipped"]), 1)

    def test_failed_job_remains_resumable(self):
        def fail(*args):
            raise RuntimeError("inference failed")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "latest.json"
            progress = {"running": True}
            run = source_function("app.py", "_run_job", _run_analysis=fail,
                                  progress_state=progress, _analysis_cancel_event=threading.Event(),
                                  save_job=save_job, _JOB_PATH=path,
                                  app=SimpleNamespace(logger=SimpleNamespace(exception=lambda *args: None)))
            run([], "normal", "general", {}, {"files": [], "status": "running"})
            self.assertFalse(progress["running"])
            self.assertEqual(read_job(path)["status"], "failed")
            self.assertEqual(progress["error_count"], 1)

    def test_job_round_trip_preserves_file_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "jobs" / "latest.json"
            job = dict(files=["/one/a.arw", "/two/b.nef"], status="running",
                       strictness="strict", options={"detect_closed_eyes": False})
            save_job(path, job)
            self.assertEqual(read_job(path), job)
            job["status"] = "paused"
            save_job(path, job)
            self.assertEqual(read_job(path)["status"], "paused")

    def test_sidecars_do_not_overwrite_or_modify_raw(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "测试.arw"
            raw.write_bytes(b"original")
            rows = [dict(file=str(raw), grade="A", action="keep")]
            plan = export_sidecars(rows, {".arw"}, preview=True)
            self.assertEqual(plan["files"], [str(raw)])
            self.assertEqual(plan["counts"], {"5 星": 1})
            self.assertFalse(raw.with_suffix(".xmp").exists())
            report = export_sidecars(rows, {".arw"})
            self.assertEqual(report["written"], 1)
            sidecar = raw.with_suffix(".xmp")
            before = sidecar.read_bytes()
            desc = ET.fromstring(before).find(".//{http://www.w3.org/1999/02/22-rdf-syntax-ns#}Description")
            self.assertEqual(desc.get("{http://ns.adobe.com/xap/1.0/}Rating"), "5")
            rows[0]["action"] = "discard"
            self.assertEqual(len(export_sidecars(rows, {".arw"})["skipped"]), 1)
            self.assertEqual(sidecar.read_bytes(), before)
            self.assertEqual(raw.read_bytes(), b"original")

    def test_non_raw_is_skipped_and_reject_rating_is_negative(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("a.jpg", "b.nef"):
                (Path(folder) / name).write_bytes(b"source")
            rows = [dict(file=str(Path(folder) / name), action="discard") for name in ("a.jpg", "b.nef")]
            report = export_sidecars(rows, {".nef"})
            self.assertEqual(report["written"], 1)
            self.assertEqual(len(report["skipped"]), 1)
            self.assertIn(b'="-1"', (Path(folder) / "b.xmp").read_bytes())
