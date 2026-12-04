"""Contract tests using synthetic values only; no human-difficulty validation."""
from __future__ import annotations

import csv
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))
import scoring
import calibrate
import classify


def feature(track=1, **changes):
    value = {"track_id": str(track), "tempo_bpm": 100., "pulse_clarity": .5,
             "onbeat_support_deficit": .2, "status": "ok", "grid_status": "ok",
             "feature_protocol": scoring.PROTOCOL, "extractor_version": scoring.EXTRACTOR_VERSION,
             "duration_seconds": 30., "n_beats": 60, "n_intervals": 59,
             "regular_fraction": 1., "abnormal_gap_fraction": 0.,
             "config_sha256": scoring.sha256_bytes(scoring.DEFAULT_CONFIG.read_bytes()),
             "reason": "", "grid_reason": ""}
    value.update(changes)
    return value


def reference(cutoff=50.):
    return scoring.FrozenReference(tempo_bpm=(80., 100., 120.), pulse_clarity=(.2, .5, .8),
                                   onbeat_support_deficit=(.1, .2, .3),
                                   beginner_upper=cutoff, sha256="a" * 64)


def config():
    return {"protocol": scoring.PROTOCOL, "extractor_version": scoring.EXTRACTOR_VERSION,
            "min_seconds": 25, "max_seconds": 30, "min_beat_marks": 17,
            "regular_fraction_min": .85, "abnormal_gap_fraction_max": .04,
            "rule_version": scoring.RULE_VERSION, "label_version": scoring.LABEL_VERSION,
            "calibration_version": scoring.CALIBRATION_VERSION, "quantile": 1 / 3,
            "stage1_threshold": .5, "feature_columns": list(scoring.FEATURE_COLUMNS)}


def frozen_fixture(root):
    reference_rows = [{"track_id": str(i + 1), "tempo_bpm": tempo,
                       "pulse_clarity": pulse, "onbeat_support_deficit": deficit}
                      for i, (tempo, pulse, deficit) in enumerate(zip((80., 100., 120.),
                                                                    (.2, .5, .8), (.1, .2, .3)))]
    reference_raw = scoring.csv_bytes(reference_rows, ("track_id", *scoring.FEATURE_COLUMNS))
    config_raw = json.dumps(config()).encode()
    metadata = {"feature_protocol": scoring.PROTOCOL, "extractor_version": scoring.EXTRACTOR_VERSION,
                "rule_version": scoring.RULE_VERSION, "label_version": scoring.LABEL_VERSION,
                "calibration_version": scoring.CALIBRATION_VERSION, "fit_split": "train",
                "splits_sha256": scoring.SPLITS_SHA256, "quantile": 1 / 3,
                "config_sha256": scoring.sha256_bytes(config_raw), "reference_rows": 3,
                "reference_sha256": scoring.sha256_bytes(reference_raw), "beginner_upper": 50.}
    calibration_raw = json.dumps(metadata).encode()
    paths = {name: root / f"{name}.json" for name in ("config", "calibration")}
    paths["reference"] = root / "reference.csv"
    paths["config"].write_bytes(config_raw)
    paths["calibration"].write_bytes(calibration_raw)
    paths["reference"].write_bytes(reference_raw)
    hashes = {"CONFIG_SHA256": scoring.sha256_bytes(config_raw),
              "CALIBRATION_SHA256": scoring.sha256_bytes(calibration_raw)}
    return paths, hashes


class ScoringContractTests(unittest.TestCase):
    def setUp(self):
        # Unit fixtures pin the actual config bytes without requiring the final
        # production calibration file, which is created after feature extraction.
        digest = scoring.sha256_bytes(scoring.DEFAULT_CONFIG.read_bytes())
        guard = patch.object(scoring, "_frozen_hash", side_effect=lambda name:
                             digest if name == "CONFIG_SHA256" else "a" * 64)
        guard.start()
        self.addCleanup(guard.stop)

    def test_inclusive_ecdf_ties(self):
        self.assertEqual(scoring.ecdf_percentile((1., 2., 2., 3.), 2.), 75.)

    def test_original_operation_order(self):
        actual = scoring.score_features(feature(), reference())
        p = 100 * 2 / 3
        self.assertEqual(actual["difficulty_score"], (p + 100 - p + p) / 3)

    def test_unrounded_boundary_is_inclusive(self):
        score = scoring.score_features(feature(), reference())["difficulty_score"]
        self.assertEqual(scoring.score_features(feature(), reference(score))["beginner_binary"], 1)
        self.assertEqual(scoring.score_features(feature(), reference(math.nextafter(score, -math.inf)))["beginner_binary"], 0)

    def test_stage1_equal_half_is_not_selected(self):
        row = scoring.classify_track(feature(), {"track_id": "1", "pred_RandomForest": "0.5000",
            "pred_XGBoost": "0.9", "top_both": "False"}, reference())
        self.assertEqual(row["decision_status"], "not_selected")
        self.assertIsNone(row["beginner_binary"])

    def test_both_predictions_must_pass(self):
        row = scoring.classify_track(feature(), {"track_id": "1", "pred_RandomForest": ".9",
                                                "pred_XGBoost": ".49"}, reference())
        self.assertEqual(row["decision_status"], "not_selected")

    def test_conflicting_top_both_is_hold(self):
        row = scoring.classify_track(feature(), {"track_id": "1", "pred_RandomForest": ".9",
                                                "pred_XGBoost": ".9", "top_both": "false"}, reference())
        self.assertEqual(row["decision_reason"], "conflicting_stage1_flag")
        self.assertIsNone(row["beginner_binary"])

    def test_missing_prediction_is_hold(self):
        row = scoring.classify_track(feature(), {"track_id": "1", "pred_RandomForest": "NaN",
                                                "pred_XGBoost": ".9"}, reference())
        self.assertEqual(row["decision_status"], "hold")
        self.assertIsNone(row["beginner_binary"])

    def test_independent_mode_needs_no_model_prediction(self):
        row = scoring.classify_track(feature(), {"track_id": "1"}, reference(), features_only=True)
        self.assertEqual(row["decision_status"], "labeled")
        self.assertEqual(row["selection_policy"], "none")
        self.assertIsNone(row["s_stage1_selected"])

    def test_no_legacy_protocol_substitution(self):
        self.assertEqual(scoring.feature_quality_reason(feature(feature_protocol="legacy_full_audio")),
                         "missing_or_incompatible_feature_protocol")

    def test_duration_and_minimum_beat_checks(self):
        for row in (feature(duration_seconds=24.99), feature(duration_seconds=30.01),
                    feature(n_beats=16), feature(n_beats=17.5)):
            self.assertIsNotNone(scoring.feature_quality_reason(row))
        self.assertIsNone(scoring.feature_quality_reason(feature(duration_seconds=25., n_beats=17, n_intervals=16)))

    def test_extraction_config_hash_mismatch_is_hold(self):
        row = scoring.classify_track(feature(config_sha256="b" * 64), {"track_id": "1"},
                                     reference(), features_only=True)
        self.assertEqual(row["decision_reason"], "missing_or_incompatible_extraction_config")
        self.assertIsNone(row["beginner_binary"])

    def test_forged_grid_ok_does_not_bypass_metrics(self):
        for changes in ({"regular_fraction": .84}, {"abnormal_gap_fraction": .041}):
            row = scoring.classify_track(feature(**changes), {"track_id": "1"},
                                         reference(), features_only=True)
            self.assertEqual(row["decision_reason"], "grid_quality_metrics_fail_thresholds")
            self.assertIsNone(row["beginner_binary"])

    def test_invalid_grid_metrics_and_interval_count_are_hold(self):
        for changes in ({"regular_fraction": "nan"}, {"regular_fraction": 1.01},
                        {"abnormal_gap_fraction": -0.1}):
            self.assertEqual(scoring.feature_quality_reason(feature(**changes)),
                             "missing_or_invalid_grid_quality_metrics")
        for changes in ({"n_intervals": 58}, {"n_intervals": ""}, {"n_intervals": 59.5}):
            self.assertEqual(scoring.feature_quality_reason(feature(**changes)),
                             "invalid_or_inconsistent_interval_count")

    def test_quality_hold_never_becomes_x(self):
        row = scoring.classify_track(feature(grid_status="hold"), {"track_id": "1"},
                                     reference(), features_only=True)
        self.assertEqual(row["decision_status"], "hold")
        self.assertIsNone(row["binary_beginner"])

    def test_nonfinite_feature_rejected(self):
        self.assertEqual(scoring.feature_quality_reason(feature(pulse_clarity="nan")),
                         "missing_or_nonfinite_feature")

    def test_invalid_ranges_rejected(self):
        self.assertEqual(scoring.feature_quality_reason(feature(onbeat_support_deficit=1.1)),
                         "feature_outside_defined_range")

    def test_collision_rejected(self):
        with self.assertRaises(scoring.RuleInputError):
            scoring.classify_track(feature(), {"track_id": "1", "difficulty_score": 0}, reference())

    def test_linear_quantile_known_values(self):
        self.assertAlmostEqual(calibrate.linear_quantile([0., 30., 60., 90.], 1 / 3), 30.)
        self.assertAlmostEqual(calibrate.linear_quantile([0., 30., 60.], 1 / 3), 20.)

    def test_calibration_ignores_validation_and_test_values(self):
        train = [feature(3, tempo_bpm=120.), feature(1, tempo_bpm=80.), feature(2, tempo_bpm=100.)]
        splits = [{"track_id": str(i), "split": "train" if i < 4 else "validation" if i == 4 else "test"}
                  for i in range(1, 6)]
        a = calibrate.build_reference(train + [feature(4, tempo_bpm=40.), feature(5)], splits)
        b = calibrate.build_reference(train + [feature(4, tempo_bpm=float("nan")), feature(5, tempo_bpm=1000.)], splits)
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1], b[1])
        self.assertEqual(a[2]["validation_rows_used"], 0)
        self.assertEqual(a[2]["test_rows_used"], 0)

    def test_calibration_excludes_held_train(self):
        rows = [feature(i, tempo_bpm=60. + 10 * i) for i in range(1, 5)]
        rows[-1]["grid_status"] = "hold"
        _, _, audit = calibrate.build_reference(rows, [{"track_id": str(i), "split": "train"} for i in range(1, 5)])
        self.assertEqual(audit["train_reference_rows"], 3)
        self.assertEqual(audit["train_rejected_by_reason"], {"grid_status_not_ok": 1})

    def test_duplicate_normalized_ids_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.csv"
            path.write_text("track_id,tempo_bpm\n1,100\n001.0,100\n")
            with self.assertRaises(scoring.RuleInputError):
                scoring.read_table(path, ("track_id",))

    def test_frozen_loader_validates_three_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            paths, hashes = frozen_fixture(Path(temp))
            with patch.object(scoring, "_frozen_hash", side_effect=hashes.__getitem__):
                loaded = scoring.load_reference(paths["reference"], paths["calibration"], paths["config"])
                self.assertEqual(loaded.rows, 3)
                for name in ("reference", "calibration", "config"):
                    original = paths[name].read_bytes()
                    paths[name].write_bytes(original + b" ")
                    with self.assertRaises(scoring.RuleInputError):
                        scoring.load_reference(paths["reference"], paths["calibration"], paths["config"])
                    paths[name].write_bytes(original)

    def test_csv_bom_and_prediction_order_values_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths, hashes = frozen_fixture(root)
            features_path, predictions_path = root / "features.csv", root / "predictions.csv"
            feature_rows = [feature(i, config_sha256=hashes["CONFIG_SHA256"]) for i in (1, 2)]
            features_path.write_bytes(scoring.csv_bytes(feature_rows, tuple(feature())))
            original = [{"track_id": "002", "pred_RandomForest": "0.60000", "pred_XGBoost": "0.7", "top_both": "True", "memo": "한글,값"},
                        {"track_id": "001", "pred_RandomForest": "0.50", "pred_XGBoost": "0.9", "top_both": "False", "memo": "001"}]
            predictions_path.write_bytes(scoring.csv_bytes(original, tuple(original[0])))
            output, audit = root / "output.csv", root / "audit.json"
            with patch.object(scoring, "_frozen_hash", side_effect=hashes.__getitem__):
                code = classify.run(features_path, paths["reference"], output, audit,
                                    predictions=predictions_path, config=paths["config"], calibration=paths["calibration"])
            self.assertEqual(code, 0)
            self.assertTrue(output.read_bytes().startswith(b"\xef\xbb\xbf"))
            rows = list(csv.DictReader(io.StringIO(output.read_text(encoding="utf-8-sig"))))
            self.assertEqual([{key: row[key] for key in original[0]} for row in rows], original)
            self.assertEqual(rows[1]["beginner_binary"], "")
            report = json.loads(audit.read_text())
            self.assertEqual(report["counts"]["selected_by_numeric_threshold"], 1)
            self.assertEqual(report["counts"]["labeled_among_selected"], 1)

    def test_write_pair_does_not_overwrite_existing_second_file(self):
        with tempfile.TemporaryDirectory() as temp:
            first, second = Path(temp) / "new.csv", Path(temp) / "existing.json"
            second.write_bytes(b"original")
            with self.assertRaises(FileExistsError):
                scoring.write_new_pair(first, b"new", second, b"new")
            self.assertFalse(first.exists())
            self.assertEqual(second.read_bytes(), b"original")

    def test_calibration_cli_rejects_changed_split_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths, hashes = frozen_fixture(root)
            split = root / "splits.csv"
            split.write_text("track_id,split\n1,train\n")
            features_path = root / "features.csv"
            features_path.write_bytes(scoring.csv_bytes([feature()], tuple(feature())))
            with patch.object(scoring, "_frozen_hash", side_effect=hashes.__getitem__):
                with self.assertRaises(scoring.RuleInputError):
                    calibrate.run(features_path, split, root / "ref.csv", root / "cal.json", paths["config"])
            self.assertFalse((root / "ref.csv").exists())


if __name__ == "__main__":
    unittest.main()
