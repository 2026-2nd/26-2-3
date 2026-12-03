"""Synthetic PCM/FFmpeg extraction tests; not a music-model experiment."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import spectrograms
import extract_spectrograms
import training_utils


class SpectrogramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = {"spectrogram": dict(spectrograms.DEFAULT_SPECTROGRAM)}
        cls.sr = cls.config["spectrogram"]["sample_rate"]
        cls.time = np.arange(30 * cls.sr, dtype=np.float64) / cls.sr
        cls.tone = (0.1 * np.sin(2 * np.pi * 1000 * cls.time)).astype(np.float32)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def wav(self, name, seconds=26, frequency=440, amplitude=0.25):
        time = np.arange(round(seconds * self.sr), dtype=np.float64) / self.sr
        values = amplitude * np.sin(2 * np.pi * frequency * time)
        pcm16 = np.rint(np.clip(values, -1, 1) * 32767).astype("<i2")
        path = self.root / name
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(self.sr)
            handle.writeframes(pcm16.tobytes())
        return path

    def manifest_row(self, path, track_id="001"):
        return {"track_id": track_id, "artist_id": "artist_a", "split": "train", "beginner_binary": "0",
                "decision_status": "labeled", "audio_path": path.name, "source_kind": "fma_clip",
                "expected_source_sha256": spectrograms.sha256_file(path), "expected_pcm_sha256": "",
                "rule_version": "synthetic_rule", "label_version": "synthetic_labels", "reference_sha256": "a" * 64,
                "feature_protocol": "clip30_three_features_v1"}

    def write_inputs(self, rows):
        manifest = self.root / "manifest.csv"
        with manifest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps(self.config), encoding="utf-8")
        return manifest, config_path

    def test_fixed_shape_dtype_finiteness_and_frequency_content(self):
        import librosa
        tensor = spectrograms.compute_log_mel(self.tone, self.config)
        self.assertEqual(tensor.shape, (128, 1288))
        self.assertEqual(tensor.dtype, np.dtype("float32"))
        self.assertTrue(np.isfinite(tensor).all())
        peak_bin = int(np.argmax(tensor.mean(axis=1)))
        centers = librosa.mel_frequencies(n_mels=130, fmin=0, fmax=11025, htk=False)[1:-1]
        self.assertLess(abs(centers[peak_bin] - 1000), 60)
        self.assertLessEqual(float(tensor.max() - tensor.min()), 80.001)

    def test_short_silent_nonfinite_rejection_and_right_padding(self):
        short = self.tone[:24 * self.sr]
        with self.assertRaisesRegex(spectrograms.AudioQualityError, "shorter"):
            spectrograms.compute_log_mel(short, self.config)
        with self.assertRaisesRegex(spectrograms.AudioQualityError, "power"):
            spectrograms.compute_log_mel(np.zeros_like(self.tone), self.config)
        bad = self.tone.copy()
        bad[4] = np.nan
        with self.assertRaisesRegex(spectrograms.AudioQualityError, "Non-finite"):
            spectrograms.compute_log_mel(bad, self.config)
        with self.assertRaisesRegex(spectrograms.AudioQualityError, "exceeds"):
            spectrograms.compute_log_mel(np.append(self.tone, np.float32(0)), self.config)
        tensor = spectrograms.compute_log_mel(self.tone[:25 * self.sr], self.config)
        self.assertEqual(tensor.shape, (128, 1288))
        self.assertTrue(np.allclose(tensor[:, -20:], tensor.max() - 80, atol=1e-4))

    def test_absolute_db_retains_amplitude_instead_of_peak_normalizing(self):
        quieter = spectrograms.compute_log_mel(self.tone, self.config)
        louder = spectrograms.compute_log_mel(self.tone * 2, self.config)
        np.testing.assert_allclose(louder - quieter, 20 * np.log10(2), atol=1e-3)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for real decoding test")
    def test_pcm_hash_matches_independent_ffmpeg_and_original_amplitude(self):
        path = self.wav("tone.wav")
        y, metadata = spectrograms.decode_audio(path, "fma_clip", self.config)
        self.assertEqual(len(y), 26 * self.sr)
        self.assertEqual(metadata["padded_samples"], 4 * self.sr)
        self.assertEqual(metadata["offset_seconds"], 0)
        self.assertLess(abs(float(np.max(np.abs(y))) - 0.25), 1e-3)
        command = [shutil.which("ffmpeg"), "-v", "error", "-nostdin", "-i", str(path), "-t", "30",
                   "-ac", "1", "-ar", "22050", "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]
        expected = subprocess.run(command, check=True, capture_output=True).stdout
        self.assertEqual(metadata["pcm_sha256"], hashlib.sha256(expected).hexdigest())
        self.assertEqual(metadata["pcm_sha256"], spectrograms.pcm_sha256(y))
        self.assertNotEqual(metadata["pcm_sha256"], spectrograms.pcm_sha256(np.pad(y, (0, metadata["padded_samples"]))))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/ffprobe required")
    def test_full_track_uses_central_segment_and_unknown_source_kind_rejected(self):
        path = self.wav("full.wav", seconds=40)
        y, metadata = spectrograms.decode_audio(path, "full_track", self.config)
        self.assertAlmostEqual(metadata["source_duration_seconds"], 40)
        self.assertEqual(metadata["offset_seconds"], 5)
        self.assertEqual(len(y), 30 * self.sr)
        self.assertEqual(metadata["padded_samples"], 0)
        with self.assertRaisesRegex(ValueError, "source_kind"):
            spectrograms.decode_audio(path, "guess", self.config)

    def test_frozen_config_and_canonical_hash(self):
        self.assertEqual(spectrograms.preprocessing_hash(self.config), training_utils.canonical_hash(self.config["spectrogram"]))
        changed = {"spectrogram": dict(self.config["spectrogram"], center=True)}
        with self.assertRaisesRegex(ValueError, "center"):
            spectrograms.validate_spec(changed)
        with self.assertRaisesRegex(ValueError, "object"):
            spectrograms.validate_spec([])
        with self.assertRaisesRegex(ValueError, "Missing"):
            spectrograms.validate_spec({"sample_rate": 22050})

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_complete_manifest_compatible_index_preserves_zero_label_and_hashes(self):
        path = self.wav("input.wav")
        row = self.manifest_row(path)
        manifest, config = self.write_inputs([row])
        result = extract_spectrograms.extract_manifest(manifest, config, self.root / "complete", preview_limit=0)
        self.assertEqual(result["status"], "complete")
        self.assertTrue(result["ready_for_training"])
        index_path = self.root / "complete" / "index.csv"
        rows = training_utils.read_index(index_path, spectrograms.preprocessing_hash(self.config))
        self.assertEqual(rows[0]["track_id"], "1")
        self.assertEqual(rows[0]["beginner_binary"], "0")
        self.assertEqual(rows[0]["source_sha256"], spectrograms.sha256_file(path))
        array = training_utils.load_array(rows[0], index_path.parent, (128, 1288))
        self.assertEqual(array.dtype, np.dtype("float32"))
        with self.assertRaisesRegex(FileExistsError, "non-existing"):
            extract_spectrograms.extract_manifest(manifest, config, self.root / "complete", preview_limit=0)
        row["expected_source_sha256"] = "b" * 64
        manifest, config = self.write_inputs([row])
        bad = extract_spectrograms.extract_manifest(manifest, config, self.root / "wrong_hash", preview_limit=0)
        self.assertEqual(bad["status"], "fatal_provenance_error")
        self.assertFalse((self.root / "wrong_hash" / "index.csv").exists())
        self.assertIsNone(bad["index_file"])

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_partial_manifest_is_explicit_and_duplicate_or_invalid_kind_rejected(self):
        valid = self.wav("valid.wav")
        short = self.wav("short.wav", seconds=24)
        rows = [self.manifest_row(valid, "1"), self.manifest_row(short, "2")]
        manifest, config = self.write_inputs(rows)
        report = extract_spectrograms.extract_manifest(manifest, config, self.root / "partial", preview_limit=0)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["extracted_n"], 1)
        self.assertEqual(report["excluded_n"], 1)
        self.assertEqual(report["index_file"], "index.partial.csv")
        self.assertFalse((self.root / "partial" / "index.csv").exists())
        self.assertFalse(report["ready_for_training"])
        rows[1]["track_id"] = "001"
        manifest, _ = self.write_inputs(rows)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            extract_spectrograms.read_manifest(manifest)
        rows[1]["track_id"] = "2"
        rows[1]["source_kind"] = "guess"
        manifest, _ = self.write_inputs(rows)
        with self.assertRaisesRegex(ValueError, "source_kind"):
            extract_spectrograms.read_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
