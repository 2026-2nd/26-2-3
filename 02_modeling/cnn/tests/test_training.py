"""Software tests use generated numbers, never claimed as music research results."""

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training_utils import (REQUIRED_INDEX_COLUMNS, binary_metrics, canonical_hash,
                            fit_normalisation, load_array, load_config, read_index,
                            require_frozen_test_index, reserve_output_dir,
                            select_training_rows, sha256_file)


class TrainingContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = {"spectrogram": {"sample_rate": 22050, "n_fft": 2048, "hop_length": 512,
                       "n_mels": 128, "seconds": 30, "minimum_seconds": 25, "center": False},
                       "training": {"epochs": 1}}
        self.preprocessing = canonical_hash(self.config["spectrogram"])

    def tearDown(self):
        self.temp.cleanup()

    def row(self, track, split="train", label="0", values=None):
        values = np.full((8, 16), float(track), dtype=np.float32) if values is None else values
        path = self.root / f"{track}.npy"
        np.save(path, values, allow_pickle=False)
        digest = lambda text: hashlib.sha256(text.encode()).hexdigest()
        return {"track_id": str(track), "artist_id": f"artist-{track}", "split": split,
                "beginner_binary": label, "decision_status": "labeled",
                "spectrogram_path": path.name, "spectrogram_sha256": sha256_file(path),
                "preprocessing_sha256": self.preprocessing, "source_sha256": digest(f"source{track}"),
                "pcm_sha256": digest(f"pcm{track}"), "rule_version": "test-rule", "label_version": "test-label",
                "reference_sha256": digest("test-reference")}

    def index(self, rows):
        path = self.root / "index.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted(REQUIRED_INDEX_COLUMNS))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_normalisation_uses_train_only(self):
        train = self.row(1, values=np.full((8, 16), 2, dtype=np.float32))
        validation = self.row(2, "validation", values=np.full((8, 16), 1000, dtype=np.float32))
        mean, std = fit_normalisation([train], self.root, (8, 16))
        np.testing.assert_array_equal(mean, np.full((8, 1), 2, dtype=np.float32))
        np.testing.assert_array_equal(std, np.ones((8, 1), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "only"):
            fit_normalisation([train, validation], self.root, (8, 16))

    def test_hold_is_not_a_negative_label(self):
        rows = [self.row(1), self.row(2, label="1"), self.row(3, "validation"), self.row(4, "validation", "1")]
        rows[0]["decision_status"] = "hold"
        with self.assertRaisesRegex(ValueError, "Non-labelled"):
            read_index(self.index(rows), self.preprocessing)

    def test_missing_label_is_rejected(self):
        row = self.row(1, label="")
        with self.assertRaisesRegex(ValueError, "Non-labelled"):
            read_index(self.index([row]))

    def test_artist_overlap_rejected(self):
        rows = [self.row(1), self.row(2, "test")]
        rows[1]["artist_id"] = rows[0]["artist_id"]
        with self.assertRaisesRegex(ValueError, "Artist"):
            read_index(self.index(rows))

    def test_audio_overlap_rejected(self):
        rows = [self.row(1), self.row(2, "validation")]
        rows[1]["pcm_sha256"] = rows[0]["pcm_sha256"]
        with self.assertRaisesRegex(ValueError, "audio crosses"):
            read_index(self.index(rows))

    def test_numeric_id_alias_duplicate_rejected(self):
        rows = [self.row(1), self.row(2)]
        rows[1]["track_id"] = "0001"
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_index(self.index(rows))

    def test_preprocessing_hash_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "Preprocessing"):
            read_index(self.index([self.row(1)]), "0" * 64)

    def test_mixed_label_versions_rejected(self):
        rows = [self.row(1), self.row(2)]
        rows[1]["label_version"] = "different-rule"
        with self.assertRaisesRegex(ValueError, "Mixed label"):
            read_index(self.index(rows))

    def test_test_arrays_not_opened_by_metadata_or_train_selection(self):
        rows = [self.row(1), self.row(2, label="1"), self.row(3, "validation"), self.row(4, "validation", "1"), self.row(5, "test")]
        (self.root / "5.npy").unlink()
        validated = read_index(self.index(rows))
        train, validation = select_training_rows(validated)
        fit_normalisation(train, self.root, (8, 16))
        self.assertEqual([row["track_id"] for row in validation], ["3", "4"])

    def test_modified_array_detected(self):
        row = self.row(1)
        np.save(self.root / "1.npy", np.zeros((8, 16), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load_array(row, self.root, (8, 16))

    def test_nonfinite_array_rejected(self):
        row = self.row(1, values=np.full((8, 16), np.nan, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            load_array(row, self.root, (8, 16))

    def test_wrong_shape_or_dtype_rejected(self):
        row = self.row(1, values=np.ones((8, 16), dtype=np.float64))
        with self.assertRaisesRegex(ValueError, "Expected float32"):
            load_array(row, self.root, (8, 16))

    def test_output_directory_not_reused(self):
        destination = self.root / "run"
        reserve_output_dir(destination)
        with self.assertRaises(FileExistsError):
            reserve_output_dir(destination)

    def test_binary_metrics_orientation_and_threshold(self):
        result = binary_metrics([0, 0, 1, 1], [0.1, 0.7, 0.5, 0.8])
        self.assertEqual(result["confusion_matrix_true_rows_X_O_predicted_columns_X_O"], [[1, 1], [0, 2]])
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["recall_O"], 1.0)

    def test_both_training_classes_required(self):
        with self.assertRaisesRegex(ValueError, "Both classes"):
            select_training_rows([self.row(1), self.row(2, "validation", "1")])

    def test_test_label_changes_break_frozen_index(self):
        rows = [self.row(1, "test", "0")]
        path = self.index(rows)
        expected = sha256_file(path)
        require_frozen_test_index(path, expected)
        rows[0]["beginner_binary"] = "1"
        self.index(rows)
        with self.assertRaisesRegex(ValueError, "Test index changed"):
            require_frozen_test_index(path, expected)

    def test_fractional_metric_labels_are_not_silently_rounded(self):
        with self.assertRaisesRegex(ValueError, "Invalid binary"):
            binary_metrics([0, 0.8], [0.1, 0.9])

    def test_config_fixed_shape_seed_and_threshold(self):
        path = self.root / "config.json"
        path.write_text(json.dumps(self.config))
        loaded = load_config(path)
        self.assertEqual(loaded["training"]["seed"], 42)
        self.config["training"]["threshold"] = 0.7
        path.write_text(json.dumps(self.config))
        with self.assertRaisesRegex(ValueError, "threshold"):
            load_config(path)

    def test_stride_two_cnn_full_input_forward_and_backward(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Install PyTorch to run the CNN generated-tensor check")
        from model import ARCHITECTURE_ID, BeginnerCNN
        torch.set_num_threads(2)
        torch.manual_seed(42)
        model = BeginnerCNN()
        shapes = []
        handles = [model.features[index].register_forward_hook(
            lambda module, inputs, output: shapes.append(tuple(output.shape[1:])))
            for index in (2, 5, 8)]
        try:
            logits = model(torch.randn(2, 1, 128, 1288))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(ARCHITECTURE_ID, "BeginnerCNN_16_32_64_s2")
        self.assertEqual(tuple(logits.shape), (2,))
        self.assertEqual(shapes, [(16, 32, 322), (32, 16, 161), (64, 8, 80)])
        self.assertEqual(sum(p.numel() for p in model.parameters()), 23361)
        loss = torch.nn.BCEWithLogitsLoss()(logits, torch.tensor([0.0, 1.0]))
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all())
                            for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
