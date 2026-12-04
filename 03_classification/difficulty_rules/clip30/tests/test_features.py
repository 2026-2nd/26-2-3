"""Functional checks for the 30-second measurement protocol, not model accuracy."""
from __future__ import annotations

import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

MODULE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE))
import features


def regular_audio(seconds: float = 30.) -> np.ndarray:
    """Deterministic synthetic 120-BPM tone bursts, never actual research music."""
    sr = features.SR
    signal = np.zeros(round(seconds * sr), dtype=np.float32)
    t = np.arange(round(.08 * sr), dtype=np.float64) / sr
    burst = (.4 * np.exp(-35 * t) * (np.sin(2 * np.pi * 180 * t)
                                    + .4 * np.sin(2 * np.pi * 720 * t))).astype(np.float32)
    for when in np.arange(.15, seconds, .5):
        start = round(float(when) * sr)
        end = min(start + len(burst), len(signal))
        signal[start:end] += burst[:end - start]
    return signal


def pcm_hash(values: np.ndarray) -> str:
    return hashlib.sha256(values.astype("<f4", copy=False).tobytes()).hexdigest()


class GridQualityTests(unittest.TestCase):
    def test_sixteen_marks_remain_on_hold(self):
        row = features.grid_quality(np.arange(16) * 22)
        self.assertEqual(row["grid_status"], "hold")
        self.assertEqual(row["grid_reason"], "fewer_than_17_beat_marks")
        self.assertEqual(row["n_intervals"], 15)

    def test_seventeen_regular_marks_pass_new_sample_size_gate(self):
        row = features.grid_quality(np.arange(17) * 22)
        self.assertEqual(row["grid_status"], "ok")
        self.assertEqual(row["n_intervals"], 16)
        self.assertEqual(row["regular_fraction"], 1.)
        self.assertEqual(row["abnormal_gap_fraction"], 0.)
        self.assertEqual(row["legacy_grid_status_same_clip"], "hold")
        self.assertEqual(row["legacy_grid_reason_same_clip"], "fewer_than_97_beat_marks")

    def test_old_ninety_seven_mark_gate_is_reported_separately(self):
        row = features.grid_quality(np.arange(97) * 22)
        self.assertEqual(row["grid_status"], "ok")
        self.assertEqual(row["legacy_grid_status_same_clip"], "ok")

    def test_irregular_intervals_are_not_rescued_by_short_clip_mode(self):
        gaps = np.array([22] * 12 + [44] * 4)
        row = features.grid_quality(np.r_[0, np.cumsum(gaps)])
        self.assertEqual(row["grid_status"], "hold")
        self.assertEqual(row["grid_reason"], "irregular_detected_grid")
        self.assertLess(row["regular_fraction"], .85)
        self.assertGreater(row["abnormal_gap_fraction"], .04)

    def test_single_gross_slip_among_sixteen_intervals_remains_hold(self):
        gaps = np.array([22] * 15 + [44])
        row = features.grid_quality(np.r_[0, np.cumsum(gaps)])
        self.assertEqual(row["regular_fraction"], 15 / 16)
        self.assertEqual(row["abnormal_gap_fraction"], 1 / 16)
        self.assertEqual(row["grid_status"], "hold")

    def test_empty_grid_cannot_be_eligible(self):
        row = features.grid_quality(np.array([], dtype=int))
        self.assertEqual(row["grid_status"], "hold")
        self.assertEqual(row["n_beats"], 0)

    def test_nonincreasing_grid_cannot_be_eligible(self):
        beats = np.arange(17) * 22
        beats[10] = beats[9]
        self.assertEqual(features.grid_quality(beats)["grid_status"], "hold")


class InputScopeTests(unittest.TestCase):
    def test_short_clip_is_held_without_padding(self):
        values = regular_audio(24.999)
        row = features.extract_array(values)
        self.assertEqual(row["status"], "hold")
        self.assertEqual(row["reason"], "short_audio")
        self.assertEqual(row["duration_seconds"], len(values) / features.SR)
        self.assertEqual(row["pcm_sha256"], pcm_hash(values))
        self.assertIsNone(row["tempo_bpm"])

    def test_silent_clip_is_held(self):
        row = features.extract_array(np.zeros(30 * features.SR, dtype=np.float32))
        self.assertEqual(row["status"], "hold")
        self.assertEqual(row["reason"], "silent_or_nearly_silent")

    def test_nonfinite_pcm_is_held(self):
        values = np.zeros(30 * features.SR, dtype=np.float32)
        values[100] = np.nan
        row = features.extract_array(values)
        self.assertEqual(row["status"], "hold")
        self.assertEqual(row["reason"], "nonfinite_pcm")

    def test_long_source_requires_explicit_full_scope(self):
        row = features.extract_array(np.zeros(32 * features.SR, dtype=np.float32))
        self.assertEqual(row["status"], "hold")
        self.assertEqual(row["reason"], "clip_source_too_long_use_explicit_full_scope")

    def test_invalid_sample_rate_and_channels_rejected(self):
        for rate in (True, 44100):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                features.extract_array(np.zeros(10, dtype=np.float32), sample_rate=rate)
        with self.assertRaises(ValueError):
            features.extract_array(np.zeros((20, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            features.extract_array(np.zeros(20, dtype=np.complex64))
        with self.assertRaises(ValueError):
            features.extract_array(np.zeros(20, dtype=np.float32), audio_scope="guess")

    def test_source_missing_is_error_with_track_id_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            row = features.extract_file(Path(directory) / "missing.wav", "000002")
        self.assertEqual(row["track_id"], "000002")
        self.assertEqual(row["status"], "error")
        self.assertEqual(row["reason"], "audio_not_found")

    def test_extractor_rejects_config_that_disagrees_with_implementation(self):
        cfg = json.loads(features.CONFIG_PATH.read_text())
        cfg["min_beat_marks"] = 5
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "altered_config.json"
            file.write_text(json.dumps(cfg))
            with patch.object(features, "CONFIG_PATH", file), self.assertRaises(ValueError):
                features.check_config()


class FormulaPreservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audio = regular_audio()
        cls.librosa = features.legacy._librosa()
        cls.functions = {
            name: getattr(cls.librosa.beat, name)
            for name in ("__beat_track_dp", "__last_beat", "__dp_backtrack", "__trim_beats")
        }
        cls.old = features.legacy.extract_array(cls.audio)
        cls.new = features.extract_array(cls.audio)

    def test_all_three_formulas_match_original_bit_for_bit_on_same_pcm(self):
        self.assertEqual(self.old["status"], "ok")
        self.assertEqual(self.new["status"], "ok")
        for column in features.FEATURE_COLUMNS:
            with self.subTest(column=column):
                self.assertIsNotNone(self.old[column])
                self.assertEqual(struct.pack("!d", self.old[column]),
                                 struct.pack("!d", self.new[column]))
        self.assertEqual(self.old["detected_bpm"], self.new["detected_bpm"])
        self.assertEqual(self.old["n_beats"], self.new["n_beats"])
        self.assertEqual(self.old["pcm_sha256"], self.new["pcm_sha256"])

    def test_regular_thirty_second_signal_changes_only_protocol_and_quality_gate(self):
        self.assertGreaterEqual(self.new["n_beats"], 17)
        self.assertLess(self.new["n_beats"], 97)
        self.assertEqual(self.old["grid_status"], "hold")
        self.assertEqual(self.new["grid_status"], "ok")
        self.assertTrue(features.eligible(self.new))
        self.assertEqual(self.old["feature_protocol"], "legacy_full_audio")
        self.assertEqual(self.new["feature_protocol"], "clip30_three_features_v1")

    def test_librosa_internal_functions_restored_after_extraction(self):
        for name, original in self.functions.items():
            with self.subTest(name=name):
                self.assertIs(getattr(self.librosa.beat, name), original)

    def test_librosa_internal_functions_restored_after_tracking_failure(self):
        with patch.object(self.librosa.beat, "beat_track", side_effect=RuntimeError("synthetic_failure")):
            with self.assertRaisesRegex(RuntimeError, "synthetic_failure"):
                features._grid_and_deficit(self.audio, self.librosa)
        for name, original in self.functions.items():
            self.assertIs(getattr(self.librosa.beat, name), original)

    def test_valid_shorter_clip_is_not_zero_padded(self):
        values = self.audio[:round(25.5 * features.SR)]
        row = features.extract_array(values)
        self.assertEqual(row["duration_seconds"], 25.5)
        self.assertEqual(row["pcm_sha256"], pcm_hash(values))
        padded = np.pad(values, (0, 30 * features.SR - len(values)))
        self.assertNotEqual(row["pcm_sha256"], pcm_hash(padded))

    def test_codec_duration_tolerance_uses_first_thirty_seconds(self):
        values = np.r_[self.audio, np.ones(round(.01 * features.SR), dtype=np.float32)]
        row = features.extract_array(values)
        self.assertEqual(row["duration_seconds"], 30.)
        self.assertEqual(row["segment_start_seconds"], 0)
        self.assertEqual(row["pcm_sha256"], pcm_hash(self.audio))
        self.assertEqual(row["source_pcm_sha256"], pcm_hash(values))
        for column in features.FEATURE_COLUMNS:
            self.assertEqual(row[column], self.new[column])

    def test_full_scope_uses_documented_central_window(self):
        values = regular_audio(62.9)
        start = 16  # floor(62.9 / 2) - 15, fixed independently from implementation.
        selected = values[start * features.SR:(start + 30) * features.SR]
        row = features.extract_array(values, audio_scope="full")
        expected = features.extract_array(selected)
        self.assertEqual(row["segment_start_seconds"], start)
        self.assertEqual(row["duration_seconds"], 30.)
        self.assertEqual(row["pcm_sha256"], pcm_hash(selected))
        self.assertEqual(row["source_pcm_sha256"], pcm_hash(values))
        for column in features.FEATURE_COLUMNS:
            self.assertEqual(row[column], expected[column])


if __name__ == "__main__":
    unittest.main()
