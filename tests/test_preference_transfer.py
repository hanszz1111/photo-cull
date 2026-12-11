import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from photo_cull import photo_preferences as pref
from tools import preference_transfer as transfer
from test_photo_preferences import burst


class TransferTests(unittest.TestCase):
    def setUp(self):
        path = TemporaryDirectory()
        self.addCleanup(path.cleanup)
        root = Path(path.name)
        self.original, self.destination = root / "from", root / "to"
        self.original.mkdir()
        self.destination.mkdir()
        self.archive = root / "backup.json"
        self.version = "test-v1"

    def fixture(self, count=1):
        original, moved = [], []
        for group in range(1, count + 1):
            for index, row in enumerate(burst(group)):
                filename = f"{group}_{index}.jpg"
                src = self.original / filename
                dest = self.destination / f"copy_{filename}"
                src.write_bytes(f"image:{group}:{index}".encode())
                shutil.copyfile(src, dest)
                row = {**row, "file": str(src), "size": src.stat().st_size, "phash": f"{group}{index}"}
                original.append(row)
                moved.append({**row, "file": str(dest)})
        self.save(self.original, original)
        self.save(self.destination, moved)
        return original, moved

    def save(self, folder, rows, version=None, name="project"):
        (folder / f"{name}.json").write_text(json.dumps(
            {"profile": "bird", "preference_version": version or self.version, "results": rows}))

    def test_relocated_archive_preview_idempotence_and_rank(self):
        original, moved = self.fixture(6)
        for group in range(5):
            first, second = original[group * 2:group * 2 + 2]
            pref.record_pair(self.original, "bird", first, second, [first, second], "right", version=self.version)
        pref.record_choice(self.original, "bird", original[0], original[:2], "decision", "keep",
                           version=self.version, source_version=self.version)
        totals = transfer.export(self.original, self.archive)
        self.assertEqual((totals["groups"], totals["decisions"]), (5, 1))
        backup = self.archive.read_text()
        self.assertNotIn(str(self.original), backup)
        self.assertNotIn("image:1:", backup)
        preview = transfer.restore(self.destination, self.archive, self.version)
        self.assertEqual(preview["new"], 6)
        self.assertFalse((self.destination / "review_preferences.sqlite3").exists())
        self.assertEqual(pref.settings(self.destination, version=self.version)["groups"], {})
        self.assertEqual(transfer.restore(self.destination, self.archive, self.version, apply=True)["new"], 6)
        self.assertEqual(pref.recommendations(self.destination, "bird", moved[-2:], version=self.version),
                         {moved[-2]["file"]: moved[-1]["file"]})
        again = transfer.restore(self.destination, self.archive, self.version, apply=True)
        self.assertEqual((again["new"], again["unchanged"], again["conflicts"]), (0, 6, 0))

    def test_keep_existing_choice_and_incompatible_labels_are_deferred(self):
        original, moved = self.fixture()
        pref.record_pair(self.original, "bird", *original, original, "right", version=self.version)
        transfer.export(self.original, self.archive)
        self.save(self.destination, moved, "other-version")
        incompatible = transfer.restore(self.destination, self.archive, "other-version", apply=True)
        self.assertEqual((incompatible["new"], incompatible["incompatible"]), (0, 1))
        self.save(self.destination, moved)
        pref.record_pair(self.destination, "bird", *moved, moved, "left", version=self.version)
        self.assertEqual(transfer.restore(self.destination, self.archive, self.version, apply=True)["conflicts"], 1)
        self.assertEqual(pref.settings(self.destination, version=self.version)["pairs"], 1)

    def test_identical_bytes_at_multiple_paths_are_ambiguous(self):
        original, moved = self.fixture()
        pref.record_pair(self.original, "bird", *original, original, "right", version=self.version)
        transfer.export(self.original, self.archive)
        clone = self.destination / "duplicate.jpg"
        shutil.copyfile(moved[0]["file"], clone)
        self.save(self.destination, [{**moved[0], "file": str(clone)}], name="ambiguous")
        result = transfer.restore(self.destination, self.archive, self.version, apply=True)
        self.assertEqual((result["new"], result["ambiguous"]), (0, 1))

    def test_overlapping_source_and_destination_groups_keep_active_target(self):
        original, moved = self.fixture(2)
        pref.record_pair(self.original, "bird", *original[:2], original[:2], "right", version=self.version)
        transfer.export(self.original, self.archive)
        regrouped = [{**row, "burst_group_id": "overlap"} for row in moved[1:3]]
        self.save(self.destination, regrouped, name="regrouped")
        pref.record_pair(self.destination, "bird", *regrouped, regrouped, "right", version=self.version)
        result = transfer.restore(self.destination, self.archive, self.version, apply=True)
        self.assertEqual((result["new"], result["overlapping_groups"]), (0, 1))
        self.assertEqual(pref.settings(self.destination, version=self.version)["groups"], {"bird": 1})

    def test_recency_window_and_explicit_decisions_rebuild_current_signals(self):
        original, moved = self.fixture(3)
        with patch.object(pref, "MAX_GROUPS", 2):
            for index in (2, 0, 1):
                group = original[index * 2:index * 2 + 2]
                for row, action in zip(group, ("discard", "keep")):
                    pref.record_choice(self.original, "bird", row, group, "decision", action,
                                       version=self.version, source_version=self.version)
            transfer.export(self.original, self.archive)
            transfer.restore(self.destination, self.archive, self.version, apply=True)
        with pref._database(self.destination) as db:
            active = [row[0] for row in db.execute("SELECT burst FROM training_samples ORDER BY updated DESC")]
        self.assertEqual(active, [pref.group_key(moved[2:4]), pref.group_key(moved[:2])])

    def test_invalid_archive_never_enters_destination(self):
        self.archive.write_text(json.dumps({"schema": 1, "groups": [], "decisions": [
            {"profile": "bird", "photo": "not-a-digest", "action": "discard"}]}))
        with self.assertRaisesRegex(ValueError, "偏好决定无效"):
            transfer.restore(self.destination, self.archive, self.version, apply=True)
        self.assertFalse((self.destination / "review_preferences.sqlite3").exists())


if __name__ == "__main__":
    unittest.main()
