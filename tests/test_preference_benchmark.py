import tempfile
import unittest
from pathlib import Path

from tools import benchmark
from tools import preference_benchmark as study
from test_photo_preferences import burst


class PreferenceBenchmarkTests(unittest.TestCase):
    def test_copied_photos_cannot_cross_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            files = [Path(folder) / name for name in ("a.jpg", "b.jpg")]
            for file in files:
                file.write_bytes(b"same image")
            sessions = [{"session": part, "split": part, "profile": "bird", "files": [str(file)],
                         "input_sha256": benchmark.dataset_fingerprint([file])}
                        for part, file in zip(("calibration", "test"), files)]
            with self.assertRaisesRegex(ValueError, "同内容"):
                study.validated_sessions({"sessions": sessions})

    def test_ties_shrink_coefficients_and_cannot_trigger_direction(self):
        delta = [0., .6, 0., 0., 0.]
        wins = [[(delta, 1.)]] * 5
        ties = [[(delta, .5)]] * 5
        self.assertGreater(study.fit_ranker(wins)[1], study.fit_ranker(wins + ties)[1])
        self.assertEqual(study.fit_ranker(ties), [0.] * 5)
        group = {"exact_burst": True, "rows": dict(zip(("p01", "p02"), burst(11)))}
        rankings, _ = study.predict(group, [], ties, study.fit_ranker(ties))
        self.assertEqual(rankings["bradley_terry"], {"choice": "p01", "reason": "insufficient_calibration_groups"})

    def test_fixed_study_scores_three_strategies_and_balances_timing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            blind = root / "blind"
            blind.mkdir()
            definitions, results = [], {}
            for index in range(5):
                split = "calibration" if index < 2 else "test"
                name = f"session-{index}"
                rows = [row for offset in range(4) for row in burst(index * 4 + offset + 1)]
                results[name] = rows
                definitions.append({"session": name, "split": split, "kind": "controlled",
                                    "profile": "bird", "files": [row["file"] for row in rows]})
            entries, labels, pairs, _ = study.assemble(definitions, results, 726)
            winner = {item["id"]: next(photo for photo, row in item["rows"].items()
                                       if not row["burst_group_best"]) for item in entries}
            study.write_json(root / "study.json", {"schema": 1, "feature_version": "test", "groups": entries})
            study.write_csv(root / "pair-template.csv", study.PAIR_FIELDS, pairs)
            study.write_csv(blind / "pairs.csv", study.PAIR_FIELDS,
                            [{**row, "choice": "left" if row["left"] == winner[row["group"]] else "right"}
                             for row in pairs])
            study.write_csv(blind / "groups.csv", study.GROUP_FIELDS,
                            [{**row, "decision": "judged", "accepted": winner[row["group"]],
                              "critical": winner[row["group"]]} for row in labels])
            scores = root / "scores.json"
            outcome = study.score(root, scores)
            self.assertEqual([outcome["metrics"][mode]["hits"] for mode in study.MODES], [0, 12, 12])
            self.assertEqual(outcome["metrics"]["bradley_terry"]["delta_interval"], [1., 1.])
            self.assertEqual(outcome["training_groups"]["bird"], {"mean": 8, "bradley_terry": 8})
            trial = root / "trial"
            study.trial(root, scores, trial, "bradley_terry", seed=726)
            allocation = study.read_json(trial / "allocation.json")
            for index in range(0, len(allocation["plan"]), 4):
                a, b, c, d = allocation["plan"][index:index + 4]
                self.assertEqual((a["mode"], b["mode"]), (d["mode"], c["mode"]))
                self.assertEqual(len({row["group"] for row in (a, b, c, d)}), 4)
            study.write_csv(trial / "synthetic.csv", study.TIMING_FIELDS,
                            [{"block": row["block"], "group": row["group"], "confirmed": "yes",
                              "seconds": 20 if row["mode"] == "baseline" else 15, "switches": 3, "zooms": 2}
                             for row in allocation["plan"]])
            study.timing(trial / "allocation.json", trial / "synthetic.csv", trial / "result.json")
            timing = study.read_json(trial / "result.json")
            self.assertEqual(timing["complete_blocks"], 6)
            self.assertEqual(timing["median_time_reduction"], .25)
            self.assertEqual(timing["median_time_reduction_interval"], [.25, .25])
            report = root / "report.md"
            study.report(scores, report, trial / "result.json")
            self.assertIn("25.0%", report.read_text(encoding="utf-8"))

    def test_critical_denominator_distinguishes_regression_from_both_missed(self):
        records = [
            {"group": name, "session": "s", "ranking": {
                "baseline": {"choice": base, "reason": "technical_first"},
                "mean": {"choice": "p02", "reason": "recommended"},
                "bradley_terry": {"choice": base, "reason": "below_margin"}}}
            for name, base in (("g1", "p01"), ("g2", "p03"))]
        labels = {name: ({"p01", "p02"}, {"p01"}) for name in ("g1", "g2")}
        mean = study.summarize(records, labels)["mean"]
        self.assertEqual((mean["critical_groups"], mean["critical_losses"],
                          mean["critical_hits"], mean["critical_both_missed"]), (2, 1, 0, 1))

    def test_missing_preview_never_becomes_a_trial_recommendation(self):
        rows = dict(zip(("p01", "p02"), burst(11)))
        group = {"exact_burst": True, "rows": rows}
        ranking, candidates = study.predict(group, [], [], [0.] * 5, {"p02"})
        self.assertEqual(candidates["p02"]["reason"], "preview_unavailable")
        self.assertEqual(ranking["mean"]["choice"], "p01")
        ranking, _ = study.predict(group, [], [], [0.] * 5, {"p01"})
        self.assertEqual(ranking["baseline"], {"choice": None, "reason": "baseline_preview_unavailable"})

    def test_annotation_agreement_reports_skips_kappa_and_keyframe_conflict(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            groups = [{"id": f"g{i}", "split": "calibration", "rows": {"p01": {}, "p02": {}}}
                      for i in range(4)]
            study.write_json(root / "study.json", {"groups": groups})
            pairs = [{"group": group["id"], "left": "p01", "right": "p02"} for group in groups]
            study.write_csv(root / "pair-template.csv", study.PAIR_FIELDS, pairs)
            for label, choices in (("a", ("left", "right", "tie", "skip")),
                                   ("b", ("left", "right", "tie", "left"))):
                study.write_csv(root / f"{label}.csv", study.PAIR_FIELDS,
                                [{**pair, "choice": choice} for pair, choice in zip(pairs, choices)])
                study.write_csv(root / f"{label}-groups.csv", study.GROUP_FIELDS,
                                [{"group": "g0", "decision": "judged", "accepted": "p01 p02",
                                  "critical": "p01" if label == "a" else "p02"}])
            out = root / "agreement.json"
            study.annotation_agreement(root, out, root / "a-groups.csv", root / "b-groups.csv",
                                       root / "a.csv", root / "b.csv")
            result = study.read_json(out)
            self.assertEqual((result["paired_answers"], result["first_skips"], result["cohen_kappa"]), (3, 1, 1.0))
            self.assertEqual(result["first_skip_rate"], 0.25)
            self.assertEqual(result["mean_accepted_jaccard"], 1.0)
            self.assertEqual(result["critical_conflicts"][0]["group"], "g0")

    def test_timing_stratifies_fallback_and_preserves_missing_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = [{"block": f"b{i // 2}", "group": f"g{i}", "session": "s", "profile": "bird",
                     "mode": "baseline" if i % 2 == 0 else "mean", "recommendation_group": i < 2}
                    for i in range(6)]
            study.write_json(root / "allocation.json", {"candidate": "mean", "study_sha256": "x",
                             "scores_sha256": "y", "eligible": 7, "plan": rows})
            study.write_csv(root / "timing.csv", study.TIMING_FIELDS, [
                {"block": row["block"], "group": row["group"], "confirmed": "skip" if i == 4 else "yes",
                 "seconds": 10, "switches": 4 if i == 0 else 2, "zooms": 1}
                for i, row in enumerate(rows[:5])])
            study.timing(root / "allocation.json", root / "timing.csv", root / "report.json")
            result = study.read_json(root / "report.json")
            self.assertEqual((result["complete_blocks"], result["mean_operation_delta"]), (2, -1))
            self.assertEqual(result["recommendation_stratum"]["mean_operation_delta"], -2)
            self.assertEqual((result["skipped_groups"], result["unrecorded_groups"],
                              result["unassigned_groups"]), (1, 1, 1))

    def test_manual_split_and_test_labels_are_not_training_pairs(self):
        rows = burst(1) + burst(2)
        sessions = [{"session": "t", "split": "test", "profile": "bird", "files": [row["file"] for row in rows]}]
        entries, _, pairs, _ = study.assemble(sessions, {"t": rows}, 726,
                                               {"t": [[rows[0]["file"], rows[2]["file"]]]})
        self.assertEqual(pairs, [])
        ranking, _ = study.predict(entries[0], [], [], [0.] * 5)
        self.assertEqual(ranking["baseline"]["reason"], "no_exact_burst")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pairs.csv"
            row = {"group": entries[0]["id"], "left": "p01", "right": "p02", "choice": "left"}
            study.write_csv(path, study.PAIR_FIELDS, [row])
            with self.assertRaisesRegex(ValueError, "校准配对"):
                study.read_pairs(path, path, {entries[0]["id"]: entries[0]})


if __name__ == "__main__":
    unittest.main()
