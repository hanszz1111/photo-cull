import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import closing

from photo_cull import photo_preferences as preferences


def burst(number, *, kind="burst", candidate_focus=2.0):
    members = []
    for index, composition in enumerate((4, 16)):
        members.append({
            "file": f"/photos/IMG_{number}_{index}.jpg",
            "burst_group_id": number, "burst_group_kind": kind,
            "burst_group_rank": index + 1, "burst_group_best": index == 0,
            "burst_group_size": 2, "category": "selected" if index == 0 else "duplicates",
            "technical_category": "selected" if index else None,
            "grade": "B" if index == 0 else "C", "action": "keep" if index == 0 else "discard",
            "subject_focus": {"source": "bird", "status": "sharp", "evidence": "eye",
                              "detail_ratio": candidate_focus if index else 2.0},
            "ai_detail": {"composition_score_sub": composition, "weights_used": {"composition": 20}},
        })
    return members


class PreferenceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def train(self):
        for index in range(preferences.MIN_GROUPS):
            rows = burst(index + 1)
            preferences.record_choice(self.root, "bird", rows[1], rows, "favorite", True)

    def test_repeat_and_undo_do_not_inflate_training(self):
        self.train()
        rows = burst(1)
        for _ in range(3):
            info = preferences.record_choice(self.root, "bird", rows[1], rows, "favorite", True)
        self.assertEqual(info["groups"], {"bird": 5})
        self.assertEqual(info["favorites"], 5)
        self.assertEqual(preferences.recommendations(self.root, "bird", rows), {})
        test = burst(42)
        self.assertEqual(preferences.recommendations(self.root, "bird", test), {test[0]["file"]: test[1]["file"]})
        info = preferences.record_choice(self.root, "bird", rows[1], rows, "favorite", None)
        self.assertEqual(info["groups"], {"bird": 4})
        self.assertEqual(preferences.recommendations(self.root, "bird", test), {})

    def test_profile_and_technical_protection(self):
        self.train()
        good = burst(50)
        blurred = burst(51)
        blurred[1]["technical_category"] = "focus_review"
        rejected = burst(52)
        rejected[1]["grade"] = "D"
        data = good + burst(53, candidate_focus=1.5) + burst(54, kind="similar") + blurred + rejected
        before = repr(data)
        self.assertEqual(preferences.recommendations(self.root, "event", data), {})
        self.assertEqual(preferences.recommendations(self.root, "bird", data), {good[0]["file"]: good[1]["file"]})
        self.assertEqual(repr(data), before)

    def test_keep_discard_pair_pause_and_reset(self):
        rows = burst(1)
        result = preferences.record_choice(self.root, "bird", rows[1], rows, "decision", "keep")
        self.assertEqual(result["groups"], {})
        result = preferences.record_choice(self.root, "bird", rows[0], rows, "decision", "discard")
        self.assertEqual(result["groups"], {"bird": 1})
        preferences.settings(self.root, enabled=False)
        other = burst(2)
        result = preferences.record_choice(self.root, "bird", other[1], other, "favorite", True)
        self.assertFalse(result["enabled"])
        self.assertEqual(result["favorites"], 0)
        self.assertEqual(result["decisions"], 2)
        result = preferences.settings(self.root, reset=True)
        self.assertEqual((result["decisions"], result["groups"]), (0, {}))

    def test_similar_choice_is_recorded_without_training(self):
        rows = burst(1, kind="similar")
        result = preferences.record_choice(self.root, "bird", rows[1], rows, "favorite", True)
        self.assertEqual((result["favorites"], result["groups"]), (1, {}))

    def test_long_burst_favorite_does_not_label_uncompared_members(self):
        rows = burst(1) + burst(2)[:1]
        result = preferences.record_choice(self.root, "bird", rows[1], rows, "favorite", True)
        self.assertEqual((result["favorites"], result["groups"]), (1, {}))
        preferences.record_choice(self.root, "bird", rows[1], rows, "decision", "keep")
        result = preferences.record_choice(self.root, "bird", rows[0], rows, "decision", "discard")
        self.assertEqual(result["groups"], {"bird": 1})

    def test_near_ties_and_technical_rejections_stay_out_of_training(self):
        rows = burst(1)
        rows[1]["ai_detail"]["composition_score_sub"] = 4.09
        result = preferences.record_choice(self.root, "bird", rows[1], rows, "favorite", True)
        self.assertEqual((result["favorites"], result["groups"]), (1, {}))
        rows = burst(2)
        preferences.record_choice(self.root, "bird", rows[1], rows, "decision", "keep")
        result = preferences.record_choice(self.root, "bird", rows[0], rows, "decision", "technical_discard")
        self.assertEqual((result["decisions"], result["groups"]), (2, {}))

    def test_changed_group_cannot_train_or_predict_from_reused_members(self):
        self.train()
        rows = burst(42)
        rows[0]["file"] = burst(1)[0]["file"]
        self.assertEqual(preferences.recommendations(self.root, "bird", rows), {})
        result = preferences.record_choice(self.root, "bird", rows[1], rows, "favorite", True)
        self.assertEqual(result["groups"], {"bird": 5})
        result = preferences.record_choice(self.root, "bird", rows[0], [], "decision", None)
        self.assertEqual(result["groups"], {"bird": 4})

    def test_old_samples_and_old_snapshots_cannot_train_current_ranker(self):
        self.train()
        data = preferences.settings(self.root, version="next-version")
        self.assertEqual((data["favorites"], data["groups"]), (5, {}))
        rows = burst(8)
        data = preferences.record_choice(self.root, "bird", rows[1], rows, "favorite", True,
                                         version="next-version", source_version="old-version")
        self.assertEqual((data["favorites"], data["groups"]), (6, {}))
        self.assertEqual(preferences.recommendations(self.root, "bird", rows, version="next-version"), {})

    def test_explicit_pair_replaces_implicit_labels_and_undo_restores_them(self):
        rows = burst(1)
        preferences.record_choice(self.root, "bird", rows[1], rows, "favorite", True)
        tie = preferences.record_pair(self.root, "bird", rows[0], rows[1], rows, "tie")
        self.assertEqual((tie["status"]["pairs"], tie["status"]["groups"]), (1, {}))
        win = preferences.record_pair(self.root, "bird", rows[1], rows[0], rows, "left")
        self.assertEqual((win["status"]["pairs"], win["status"]["groups"]), (1, {"bird": 1}))
        stale = preferences.record_pair(self.root, "bird", rows[0], rows[1], rows, None, undo=tie["undo"])
        self.assertFalse(stale["recorded"])
        restore = preferences.record_pair(self.root, "bird", rows[1], rows[0], rows, None, undo=win["undo"])
        self.assertEqual((restore["status"]["pairs"], restore["status"]["groups"]), (1, {}))
        restore = preferences.record_pair(self.root, "bird", rows[0], rows[1], rows, None, undo=tie["undo"])
        self.assertEqual((restore["status"]["pairs"], restore["status"]["groups"]), (0, {"bird": 1}))

    def test_explicit_pair_can_train_long_group_and_reset_removes_tie(self):
        rows = burst(1) + burst(2)[:1]
        rows[2]["burst_group_id"] = 1
        win = preferences.record_pair(self.root, "bird", rows[0], rows[1], rows, "right")
        self.assertEqual(win["status"]["groups"], {"bird": 1})
        tie = preferences.record_pair(self.root, "bird", rows[0], rows[1], rows, "tie")
        self.assertEqual((tie["status"]["pairs"], tie["status"]["groups"]), (1, {}))
        self.assertEqual(preferences.settings(self.root, reset=True)["pairs"], 0)

    def test_pair_api_gates_snapshot_and_invalid_technical_pair(self):
        from photo_cull import app

        rows = burst(1)
        route = "/api/preferences/pair"
        data = {"left": rows[0]["file"], "right": rows[1]["file"], "value": "right"}
        with (patch.object(app, "_PROJECT_DIR", self.root),
              patch.object(app, "current_results", rows),
              patch.object(app, "_current_result_profile", "bird"),
              patch.object(app, "_current_result_preference_version", "old")):
            client = app.app.test_client()
            self.assertEqual(client.post(route, json=data).status_code, 409)
            app._current_result_preference_version = app._PREFERENCE_VERSION
            self.assertEqual(client.post(route, json={**data, "value": "skip"}).status_code, 400)
            self.assertEqual(client.post(route, json={**data, "right": "/absent.jpg"}).status_code, 404)
            rows[1]["subject_focus"]["detail_ratio"] = 1.5
            self.assertEqual(client.post(route, json=data).status_code, 422)
            rows[1]["subject_focus"]["detail_ratio"] = 2.0
            reply = client.post(route, json=data)
            self.assertEqual((reply.status_code, reply.json["status"]["pairs"]), (200, 1))
            reply = client.post(route, json={**data, "undo": reply.json["undo"]})
            self.assertEqual((reply.status_code, reply.json["status"]["pairs"]), (200, 0))

    def test_blind_position_and_skip_are_separate_from_training(self):
        import sqlite3

        rows = burst(1)
        outcome = preferences.record_pair(self.root, "bird", rows[1], rows[0], rows, "skip", blind=True)
        self.assertEqual((outcome["status"]["pairs"], outcome["status"]["groups"]), (0, {}))
        result = preferences.record_pair(self.root, "bird", rows[0], rows[1], rows, "right", blind=True)
        with closing(sqlite3.connect(self.root / "review_preferences.sqlite3")) as db:
            self.assertEqual(db.execute("SELECT shown_a, result FROM blind_feedback ORDER BY recorded_at").fetchall(),
                             [(preferences.photo_key(rows[1]), "skip"), (preferences.photo_key(rows[0]), "right")])
        preferences.record_pair(self.root, "bird", rows[0], rows[1], rows, None, undo=result["undo"], blind=True)
        with closing(sqlite3.connect(self.root / "review_preferences.sqlite3")) as db:
            self.assertEqual(db.execute("SELECT result FROM blind_feedback").fetchall(), [("skip",)])
        preferences.settings(self.root, reset=True)
        with closing(sqlite3.connect(self.root / "review_preferences.sqlite3")) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM blind_feedback").fetchone()[0], 0)

    def test_api_uses_current_rows_and_profile(self):
        from photo_cull import app

        rows = burst(1)
        with (patch.object(app, "_PROJECT_DIR", self.root),
              patch.object(app, "current_results", rows),
              patch.object(app, "_current_result_profile", "bird"),
              patch.object(app, "_current_result_preference_version", app._PREFERENCE_VERSION)):
            client = app.app.test_client()
            route = "/api/preferences/choice"
            data = {"file": rows[1]["file"], "kind": "favorite", "value": True}
            self.assertEqual(client.post(route, json={**data, "file": "/missing.jpg"}).status_code, 404)
            self.assertEqual(client.post(route, json=data).json["groups"], {"bird": 1})
            self.assertEqual(client.post(route, json={**data, "value": None}).json["groups"], {})


if __name__ == "__main__":
    unittest.main()
