"""Contract tests using synthetic values only; no real reference is published."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

RULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RULE_DIR))
import classify_difficulty as cli
import difficulty_scoring as scoring


def synthetic_reference():
    # Only an in-memory unit-test fixture. Production CSV loading still enforces
    # the frozen hash, and neither the CLI nor its configuration has an override.
    values = tuple(float(i) for i in range(801))
    return scoring.FrozenReference(values, values, values)


def feature_row(track="1", **changes):
    row = {"track_id": track, "tempo_bpm": "0", "pulse_clarity": "800",
           "onbeat_support_deficit": "0", "status": "ok", "grid_status": "ok",
           "feature_protocol": "legacy_full_audio"}
    row.update(changes)
    return row


def prediction_row(track="1", **changes):
    row = {"track_id": track, "pred_RandomForest": "0.6", "pred_XGBoost": "0.7"}
    row.update(changes)
    return row


def write_csv(path, columns, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class NumericRuleTests(unittest.TestCase):
    def setUp(self):
        self.reference = synthetic_reference()

    def test_cutoff_is_inclusive_and_unrounded(self):
        threshold = scoring.BEGINNER_UPPER
        self.assertEqual(scoring.classify_score(threshold), ("초급", "O", 1))
        self.assertEqual(scoring.classify_score(math.nextafter(threshold, -math.inf))[1], "O")
        just_above = math.nextafter(threshold, math.inf)
        self.assertEqual(round(threshold, 4), round(just_above, 4))
        self.assertEqual(scoring.classify_score(just_above), ("초급X", "X", 0))

    def test_ecdf_counts_all_ties_and_both_extremes(self):
        tied = tuple([2.0] * 400 + [3.0] * 401)
        self.assertEqual(scoring.ecdf_percentile(tied, 1), 0)
        self.assertEqual(scoring.ecdf_percentile(tied, 2), 100 * 400 / 801)
        self.assertEqual(scoring.ecdf_percentile(tied, 3), 100)
        self.assertEqual(scoring.ecdf_percentile(tied, 4), 100)

    def test_score_uses_fixed_reference_and_original_order(self):
        row = feature_row(tempo_bpm="19", pulse_clarity="127", onbeat_support_deficit="300")
        p_tempo, p_pulse, p_deficit = (100 * n / 801 for n in (20, 128, 301))
        expected = (p_tempo + 100 - p_pulse + p_deficit) / 3
        score = scoring.score_features(row, self.reference)
        self.assertEqual(score["difficulty_score"].hex(), expected.hex())
        before = scoring.classify_track(row, prediction_row(), self.reference)
        scoring.classify_track(feature_row(tempo_bpm="9999"), prediction_row(), self.reference)
        after = scoring.classify_track(row, prediction_row(), self.reference)
        self.assertEqual(before, after)

    def test_stage1_is_strict_and_precedes_feature_quality(self):
        for rf, xgb in [("0.5", "0.9"), ("0.9", "0.5"), ("-0.1", "0.9")]:
            with self.subTest(rf=rf, xgb=xgb):
                result = scoring.classify_track(None, prediction_row(
                    pred_RandomForest=rf, pred_XGBoost=xgb), self.reference)
                self.assertEqual(result["decision_status"], "not_selected")
                self.assertIsNone(result["difficulty_grade"])
        # Existing finite-value contract: no newly introduced [0,1] clipping.
        result = scoring.classify_track(feature_row(), prediction_row(
            pred_RandomForest="1.1", pred_XGBoost="1.2"), self.reference)
        self.assertEqual(result["decision_status"], "labeled")

    def test_missing_features_and_nonfinite_predictions_hold(self):
        result = scoring.classify_track(None, prediction_row(), self.reference)
        self.assertEqual(result["decision_reason"], "missing_feature_row")
        for value in ("", "nan", "inf", "-inf", "not-a-number", None):
            with self.subTest(value=value):
                result = scoring.classify_track(feature_row(), prediction_row(
                    pred_RandomForest=value), self.reference)
                self.assertEqual(result["decision_status"], "hold")
                self.assertIsNone(result["binary_beginner"])

    def test_quality_protocol_and_missing_features_hold(self):
        invalid = [dict(status="hold"), dict(grid_status="hold"), dict(grid_status=None),
                   dict(feature_protocol="30_second"), dict(feature_protocol=None)]
        invalid.extend({name: "nan"} for name in scoring.FEATURE_COLUMNS)
        for changes in invalid:
            with self.subTest(changes=changes):
                result = scoring.classify_track(feature_row(**changes), prediction_row(), self.reference)
                self.assertEqual(result["decision_status"], "hold")
                for name in ("difficulty_score", "difficulty_grade", "binary_beginner", "beginner_binary"):
                    self.assertIsNone(result[name])

    def test_top_both_is_explicitly_parsed_and_checked(self):
        for flag in ("True", "true", "1"):
            self.assertEqual(scoring.classify_track(feature_row(), prediction_row(
                top_both=flag), self.reference)["decision_status"], "labeled")
        for flag in ("False", "false", "0"):
            result = scoring.classify_track(feature_row(), prediction_row(
                top_both=flag, pred_RandomForest="0.4"), self.reference)
            self.assertEqual(result["decision_status"], "not_selected")
        conflict = scoring.classify_track(feature_row(), prediction_row(top_both="False"), self.reference)
        self.assertEqual(conflict["decision_reason"], "conflicting_stage1_flag")
        invalid = scoring.classify_track(feature_row(), prediction_row(top_both="yes"), self.reference)
        self.assertEqual(invalid["decision_reason"], "invalid_stage1_flag")

    def test_original_prediction_cells_are_preserved(self):
        prediction = prediction_row("001", artist_id="0007", split="test",
                                    tempo_bpm="123.4500", pred_XGBoost="0.7000000")
        result = scoring.classify_track(feature_row("1"), prediction, self.reference)
        self.assertEqual({k: result[k] for k in prediction}, prediction)
        self.assertEqual(result["s_tempo_bpm"], "0")
        self.assertEqual(result["binary_beginner"], "O")
        self.assertEqual(result["beginner_binary"], 1)


class CsvAndCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.features = self.root / "features.csv"
        self.predictions = self.root / "predictions.csv"
        self.reference = self.root / "reference.csv"
        self.config = self.root / "config.json"
        self.output = self.root / "labels.csv"
        self.audit = self.root / "audit.json"
        self.reference.write_text("synthetic unit test placeholder\n")
        self.config.write_text("{}\n")
        write_csv(self.features, tuple(feature_row()), [feature_row()])
        write_csv(self.predictions, tuple(prediction_row()), [prediction_row()])

    def run_synthetic(self, features=None, predictions=None):
        # Fixture injection is limited to this test process, not a CLI option.
        with mock.patch.object(cli, "load_rule_config", return_value={}), \
             mock.patch.object(cli, "load_reference", return_value=synthetic_reference()), \
             contextlib.redirect_stdout(io.StringIO()):
            return cli.run(features or self.features, predictions or self.predictions,
                           self.reference, self.output, self.audit, self.config)

    def test_loader_rejects_modified_reference_and_config(self):
        with self.assertRaisesRegex(scoring.RuleInputError, "reference_sha256_mismatch"):
            scoring.load_reference(self.reference)
        with self.assertRaisesRegex(scoring.RuleInputError, "config_sha256_mismatch"):
            scoring.load_rule_config(self.config)

    def test_duplicate_normalized_ids_are_rejected(self):
        write_csv(self.features, tuple(feature_row()), [feature_row("001"), feature_row("1.0")])
        with self.assertRaisesRegex(scoring.RuleInputError, "duplicate_normalized_track_id"):
            scoring.read_table(self.features, ("track_id", *scoring.FEATURE_COLUMNS))
        write_csv(self.predictions, tuple(prediction_row()), [prediction_row("+1"), prediction_row("1")])
        with self.assertRaisesRegex(scoring.RuleInputError, "duplicate_normalized_track_id"):
            self.run_synthetic()
        self.assertFalse(self.output.exists())

    def test_malformed_structure_and_headers_are_rejected(self):
        for text in ("track_id,track_id\n1,1\n", "track_id,x\n1,2,3\n", "track_id,x\n1\n"):
            self.features.write_text(text)
            with self.assertRaises(scoring.RuleInputError):
                scoring.read_table(self.features, ("track_id",))

    def test_predictions_left_join_keeps_order_values_and_missing_rows(self):
        predictions = [prediction_row("003", top_both="True", split="validation"),
                       prediction_row("001", top_both="True", split="train"),
                       prediction_row("002", top_both="False", split="test", pred_XGBoost="0.5000")]
        write_csv(self.predictions, tuple(predictions[0]), predictions)
        write_csv(self.features, tuple(feature_row()), [feature_row("1.0"), feature_row("999")])
        original_features = self.features.read_bytes()
        original_predictions = self.predictions.read_bytes()
        self.assertEqual(self.run_synthetic(), 2)
        with self.output.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            output = list(reader)
            self.assertEqual(reader.fieldnames[:len(predictions[0])], list(predictions[0]))
        self.assertEqual([r["track_id"] for r in output], ["003", "001", "002"])
        self.assertEqual([r["decision_status"] for r in output], ["hold", "labeled", "not_selected"])
        for original, result in zip(predictions, output):
            self.assertEqual({k: result[k] for k in original}, original)
        self.assertEqual(output[0]["binary_beginner"], "")
        self.assertEqual(output[2]["binary_beginner"], "")
        self.assertEqual(self.features.read_bytes(), original_features)
        self.assertEqual(self.predictions.read_bytes(), original_predictions)
        report = json.loads(self.audit.read_text())
        self.assertEqual(report["join"]["missing_feature_rows"], 2)
        self.assertEqual(report["join"]["unused_feature_rows"], 1)
        self.assertFalse(report["operations"]["model_inference"])

    def test_existing_outputs_are_never_overwritten(self):
        self.output.write_bytes(b"keep this output")
        with self.assertRaisesRegex(scoring.RuleInputError, "already_exists"):
            self.run_synthetic()
        self.assertEqual(self.output.read_bytes(), b"keep this output")
        self.assertFalse(self.audit.exists())

    def test_output_input_collision_is_rejected(self):
        with self.assertRaisesRegex(scoring.RuleInputError, "output_conflicts"):
            cli.run(self.features, self.predictions, self.reference,
                    self.features, self.audit, self.config)

    def test_existing_label_columns_are_rejected(self):
        rows = [prediction_row(difficulty_grade="old")]
        write_csv(self.predictions, tuple(rows[0]), rows)
        with self.assertRaisesRegex(scoring.RuleInputError, "columns_conflict"):
            self.run_synthetic()
        self.assertFalse(self.output.exists())

    def test_same_merged_input_can_be_given_to_both_options(self):
        merged = {**feature_row(), **prediction_row()}
        write_csv(self.features, tuple(merged), [merged])
        self.assertEqual(self.run_synthetic(features=self.features, predictions=self.features), 0)
        with self.output.open(encoding="utf-8-sig", newline="") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["binary_beginner"], "O")

    def test_header_only_feature_table_preserves_all_prediction_rows_as_hold(self):
        write_csv(self.features, tuple(feature_row()), [])
        self.assertEqual(self.run_synthetic(), 2)
        with self.output.open(encoding="utf-8-sig", newline="") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["decision_reason"], "missing_feature_row")

    def test_cli_help_from_another_directory_has_no_optional_dependencies(self):
        result = subprocess.run([sys.executable, str(RULE_DIR / "classify_difficulty.py"), "--help"],
                                cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--predictions", result.stdout)


if __name__ == "__main__":
    unittest.main()
