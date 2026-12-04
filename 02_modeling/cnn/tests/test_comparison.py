"""Synthetic software tests only; no real external-cohort evaluation."""

import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


MODULE_PATH = Path(__file__).resolve().parents[1] / "compare_models.py"
SPEC = importlib.util.spec_from_file_location("cnn_compare_models", MODULE_PATH)
comparison = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(comparison)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.sha = "a" * 64
        self.evaluation = [
            {"track_id": str(i), "collection_label": label, "label_source": "synthetic_fixture",
             "used_in_rule_development": "true" if i == 1 else "false", "source_sha256": self.sha}
            for i, label in enumerate([0, 0, 1, 1], 1)
        ]
        self.cnn = [
            {"track_id": str(i), "p_beginner": p, "predicted_beginner": label,
             "decision_status": "predicted", "source_sha256": self.sha}
            for i, (p, label) in enumerate([(0.1, 0), (0.6, 1), (0.7, 1), (0.8, 1)], 1)
        ]
        self.integrated = [
            {"track_id": str(i), "beginner_binary": label, "decision_status": "labeled", "source_sha256": self.sha}
            for i, label in enumerate([0, 0, 0, 1], 1)
        ]

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, name, rows):
        path = self.root / name
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def inputs(self):
        return (self.write("evaluation.csv", self.evaluation), self.write("cnn.csv", self.cnn), self.write("integrated.csv", self.integrated))

    def test_metrics_and_tied_probability_auc(self):
        metrics = comparison.classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.6, 0.7, 0.8])
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 0.75)
        self.assertAlmostEqual(metrics["macro_f1"], (2 / 3 + 0.8) / 2)
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(comparison.rank_auc([0, 1], [0.5, 0.5]), 0.5)
        self.assertEqual(metrics["class_recall"], {"0_beginner_x": 0.5, "1_beginner_o": 1.0})

    def test_missing_and_hold_rows_preserved_without_negative_imputation(self):
        self.cnn.pop()
        self.integrated[0]["decision_status"] = "hold"
        self.integrated[0]["beginner_binary"] = 0  # Deliberate exported default: ignored.
        paths = self.inputs()
        report = comparison.run_comparison(*paths, self.root / "out", make_plots=False)
        self.assertEqual(report["intended_n"], 4)
        self.assertEqual(report["paired_common_n"], 2)
        self.assertEqual(report["models"]["cnn"]["status_counts"]["missing"], 1)
        self.assertEqual(report["models"]["integrated"]["abstention_values_ignored_n"], 1)
        with (self.root / "out" / "matched_local.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row["track_id"] for row in rows], ["1", "2", "3", "4"])
        self.assertEqual(rows[0]["integrated_predicted_beginner"], "")
        self.assertEqual(rows[3]["cnn_predicted_beginner"], "")

    def test_extra_and_duplicate_ids_are_rejected_before_output_creation(self):
        self.cnn.append(dict(self.cnn[0]))
        with self.assertRaisesRegex(comparison.ComparisonError, "duplicate track_id"):
            comparison.run_comparison(*self.inputs(), self.root / "out", make_plots=False)
        self.cnn[-1]["track_id"] = "extra"
        with self.assertRaisesRegex(comparison.ComparisonError, "outside"):
            comparison.run_comparison(*self.inputs(), self.root / "out", make_plots=False)
        self.assertFalse((self.root / "out").exists())

    def test_source_version_mismatch_rejected_and_missing_version_disclosed(self):
        self.integrated[0]["source_sha256"] = "b" * 64
        with self.assertRaisesRegex(comparison.ComparisonError, "mismatch"):
            comparison.run_comparison(*self.inputs(), self.root / "mismatch", make_plots=False)
        self.integrated[0]["source_sha256"] = ""
        report = comparison.run_comparison(*self.inputs(), self.root / "unknown", make_plots=False)
        self.assertEqual(report["paired_without_three_way_source_verification_n"], 1)
        self.assertEqual(report["source_version_status_counts"]["partially_verified"], 1)
        with self.assertRaisesRegex(comparison.ComparisonError, "required"):
            comparison.run_comparison(*self.inputs(), self.root / "strict", require_source_hashes=True, make_plots=False)

    def test_strict_label_source_boolean_and_probability_validation(self):
        self.assertEqual(comparison.binary_value(0, "label"), 0)
        self.assertEqual(comparison.binary_value("0", "label"), 0)
        self.assertEqual(comparison.probability_value(0, "probability"), 0.0)
        self.assertEqual(comparison.probability_value("0", "probability"), 0.0)
        self.assertIsNone(comparison.probability_value(None, "probability"))
        self.cnn[0]["p_beginner"] = 0
        self.assertEqual(comparison.load_predictions(self.write("cnn_zero.csv", self.cnn), "cnn")["1"]["p_beginner"], 0.0)
        for invalid in ("O", "2", "nan"):
            self.evaluation[0]["collection_label"] = invalid
            with self.assertRaises(comparison.ComparisonError):
                comparison.load_evaluation(self.write("eval_bad.csv", self.evaluation))
        self.evaluation[0]["collection_label"] = 0
        self.evaluation[0]["used_in_rule_development"] = ""
        with self.assertRaisesRegex(comparison.ComparisonError, "true/false"):
            comparison.load_evaluation(self.write("eval_bad.csv", self.evaluation))
        self.evaluation[0]["used_in_rule_development"] = "false"
        self.evaluation[0]["label_source"] = ""
        with self.assertRaisesRegex(comparison.ComparisonError, "documented"):
            comparison.load_evaluation(self.write("eval_bad.csv", self.evaluation))
        self.cnn[0]["p_beginner"] = "nan"
        with self.assertRaisesRegex(comparison.ComparisonError, "finite"):
            comparison.load_predictions(self.write("cnn_bad.csv", self.cnn), "cnn")

    def test_no_common_predictions_produces_null_metrics_not_perfect_score(self):
        with self.assertRaisesRegex(comparison.ComparisonError, "empty"):
            comparison.compare([], {}, {})
        for row in self.integrated:
            row["decision_status"] = "not_selected"
            row["beginner_binary"] = ""
        report = comparison.run_comparison(*self.inputs(), self.root / "out", make_plots=False)
        self.assertEqual(report["paired_common_n"], 0)
        self.assertIsNone(report["models"]["cnn"]["paired_common_cohort"]["accuracy"])
        self.assertIsNone(report["mcnemar"])
        self.assertEqual(report["models"]["integrated"]["coverage"], 0.0)

    def test_complete_outputs_audit_provenance_and_refuse_overwrite(self):
        paths = self.inputs()
        report = comparison.run_comparison(*paths, self.root / "out", require_source_hashes=True, make_plots=False)
        self.assertEqual(report["used_in_rule_development_n"], 1)
        self.assertEqual(report["target"], "collection_label")
        self.assertFalse(report["automatic_model_selection"])
        self.assertEqual(report["paired_common_n"], 4)
        self.assertEqual(report["mcnemar"]["cnn_correct_only"], 1)
        self.assertEqual(report["mcnemar"]["integrated_correct_only"], 1)
        self.assertEqual(report["mcnemar"]["two_sided_exact_p"], 1.0)
        self.assertIsNone(report["models"]["integrated"]["paired_common_cohort"]["roc_auc"])
        saved = json.loads((self.root / "out" / "comparison_summary.json").read_text())
        self.assertEqual(saved["input_sha256"]["evaluation"], comparison.file_sha256(paths[0]))
        before = (self.root / "out" / "comparison_summary.json").read_bytes()
        with self.assertRaisesRegex(comparison.ComparisonError, "non-existing"):
            comparison.run_comparison(*paths, self.root / "out", make_plots=False)
        self.assertEqual((self.root / "out" / "comparison_summary.json").read_bytes(), before)

    def test_one_class_metrics_and_exact_mcnemar(self):
        metrics = comparison.classification_metrics([1, 1], [1, 1], [0.9, 0.8])
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertIsNone(metrics["balanced_accuracy"])
        self.assertIsNone(metrics["macro_f1"])
        self.assertIsNone(metrics["roc_auc"])
        self.assertEqual(comparison.exact_mcnemar(0, 5)["two_sided_exact_p"], 0.0625)


if __name__ == "__main__":
    unittest.main()
