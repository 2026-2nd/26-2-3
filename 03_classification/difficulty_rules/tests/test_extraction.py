"""Synthetic-PCM regression and input-preservation tests for the legacy protocol.

The golden values below were computed by independently importing the archived
``support/previous_extract.py``, ``extract_rhythm.py`` and
``fma_support/extract.py`` under Python 3.12, NumPy 2.3.5, SciPy 1.17.0,
and librosa 0.11.0. Only the archived FFmpeg read was replaced with the same
known PCM bytes. No real audio, fitted model or private source is bundled here.
These checks establish implementation consistency, not human difficulty validity.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import librosa
import numpy as np
from scipy.io import wavfile


MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))
BEAT_FUNCTION_NAMES = (
    "beat_track", "__beat_track_dp", "__last_beat", "__dp_backtrack", "__trim_beats"
)


def beat_functions():
    return {name: getattr(librosa.beat, name) for name in BEAT_FUNCTION_NAMES}


BEFORE_IMPORT = beat_functions()
import feature_extraction as extractor  # noqa: E402
AFTER_IMPORT = beat_functions()

SR = 22050
GOLDEN = {
    "pulse120_30s": {
        "tempo_bpm": 119.69504000701824,
        "pulse_clarity": 0.9306991616883327,
        "onbeat_support_deficit": 0.0,
        "grid_status": "hold",
        "grid_reason": "fewer_than_97_beat_marks",
        "detected_bpm": 117.45383522727273,
        "n_beats": 58,
        "duration_seconds": 30.0,
    },
    "pulse120_100s": {
        "tempo_bpm": 119.6980723845579,
        "pulse_clarity": 0.9586519955263888,
        "onbeat_support_deficit": 0.0,
        "grid_status": "ok",
        "grid_reason": "",
        "detected_bpm": 117.45383522727273,
        "n_beats": 199,
        "duration_seconds": 100.0,
    },
    "noise30s": {
        "tempo_bpm": None,
        "pulse_clarity": 0.07550674685667615,
        "onbeat_support_deficit": 0.06528597529311886,
        "grid_status": "hold",
        "grid_reason": "fewer_than_97_beat_marks",
        "detected_bpm": 123.046875,
        "n_beats": 63,
        "duration_seconds": 30.0,
    },
}


def pulse_pcm(seconds: int) -> np.ndarray:
    """120 BPM clicks; every eighth click has three times the amplitude."""
    y = np.zeros(seconds * SR, dtype=np.float32)
    click = 0.2 * np.sin(np.arange(220) * 0.7) * np.hanning(220)
    for index, start in enumerate(np.arange(0.5, seconds - 0.01, 0.5)):
        pos = round(start * SR)
        y[pos:pos + 220] = click * (3.0 if index % 8 == 0 else 1.0)
    return y


class ExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pcm = {
            "pulse120_30s": pulse_pcm(30),
            "pulse120_100s": pulse_pcm(100),
            "noise30s": np.random.default_rng(20261203).normal(
                0.0, 0.08, 30 * SR
            ).astype(np.float32),
        }
        cls.rows = {}
        cls.functions_after_calls = []
        for name, y in cls.pcm.items():
            cls.rows[name] = extractor.extract_array(y, sample_rate=SR)
            cls.functions_after_calls.append(beat_functions())

    def test_three_features_match_archived_extraction(self):
        for name, expected in GOLDEN.items():
            with self.subTest(signal=name):
                row = self.rows[name]
                self.assertEqual(row["status"], "ok")
                self.assertTrue(row["feature_protocol"])
                self.assertTrue(row["extractor_version"])
                for field in ["tempo_bpm", "pulse_clarity", "onbeat_support_deficit"]:
                    if expected[field] is None:
                        self.assertIsNone(row[field])
                    else:
                        np.testing.assert_allclose(
                            row[field], expected[field], rtol=1e-7, atol=1e-7,
                            err_msg=f"{name}: {field} differs from archived code",
                        )

    def test_original_grid_hold_and_ok_conditions(self):
        for name, expected in GOLDEN.items():
            with self.subTest(signal=name):
                row = self.rows[name]
                for field in ["grid_status", "grid_reason", "n_beats", "duration_seconds"]:
                    self.assertEqual(row[field], expected[field])
                self.assertAlmostEqual(row["detected_bpm"], expected["detected_bpm"], places=7)
        self.assertLess(self.rows["pulse120_30s"]["n_beats"], 97)
        self.assertGreaterEqual(self.rows["pulse120_100s"]["n_beats"], 97)

    def test_missing_tempo_is_not_replaced_with_detected_tempo(self):
        row = self.rows["noise30s"]
        self.assertIsNone(row["tempo_bpm"])
        self.assertTrue(np.isfinite(row["detected_bpm"]))
        self.assertEqual(row["reason"], "missing_tempo_bpm")
        self.assertGreater(row["onbeat_support_deficit"], 0.01)

    def test_no_global_librosa_monkeypatch_leaks(self):
        for snapshot in [AFTER_IMPORT, *self.functions_after_calls, beat_functions()]:
            for name, function in BEFORE_IMPORT.items():
                self.assertIs(snapshot[name], function, name)

    def test_silence_short_audio_and_nonfinite_values_abstain(self):
        cases = [
            (np.zeros(SR, dtype=np.float32), "short_audio"),
            (np.zeros(30 * SR, dtype=np.float32), "silent_or_nearly_silent"),
            (np.full(30 * SR, np.nan, dtype=np.float32), "nonfinite_pcm"),
        ]
        for y, reason in cases:
            with self.subTest(reason=reason):
                row = extractor.extract_array(y, sample_rate=SR)
                self.assertEqual(row["status"], "hold")
                self.assertEqual(row["grid_status"], "not_evaluated")
                self.assertEqual(row["reason"], reason)
                for field in ["tempo_bpm", "pulse_clarity", "onbeat_support_deficit"]:
                    self.assertIsNone(row[field])

    def test_array_contract_rejects_wrong_rate_stereo_and_complex(self):
        cases = [
            (np.zeros(SR, dtype=np.float32), 44100),
            (np.zeros((SR, 2), dtype=np.float32), SR),
            (np.zeros(SR, dtype=np.complex64), SR),
        ]
        for y, sample_rate in cases:
            with self.subTest(shape=y.shape, dtype=str(y.dtype), sample_rate=sample_rate):
                with self.assertRaises(ValueError):
                    extractor.extract_array(y, sample_rate=sample_rate)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for decoding tests")
    def test_decode_and_file_api_keep_the_whole_100_seconds(self):
        y = self.pcm["pulse120_100s"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "full_signal.wav"
            wavfile.write(path, SR, y)
            decoded, digest = extractor.decode_audio(path)
            self.assertEqual(len(decoded), 100 * SR)
            np.testing.assert_array_equal(decoded, y)
            self.assertEqual(digest, hashlib.sha256(y.astype("<f4").tobytes()).hexdigest())
            row = extractor.extract_file(path, track_id=91)
            self.assertEqual(row["track_id"], 91)
            self.assertEqual(row["duration_seconds"], 100.0)
            self.assertEqual(row["grid_status"], "ok")
            self.assertAlmostEqual(row["pulse_clarity"], GOLDEN["pulse120_100s"]["pulse_clarity"], places=7)
            self.assertNotAlmostEqual(row["pulse_clarity"], GOLDEN["pulse120_30s"]["pulse_clarity"], places=3)


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for CLI tests")
class ManifestCliTests(unittest.TestCase):
    def run_cli(self, manifest: Path, output: Path, audit: Path, cwd: Path):
        return subprocess.run(
            [sys.executable, str(MODULE_DIR / "extract_features.py"),
             "--manifest", str(manifest), "--output", str(output), "--audit", str(audit)],
            cwd=cwd, capture_output=True, text=True, timeout=120,
        )

    def write_manifest(self, path: Path, rows):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["track_id", "audio_path"])
            writer.writerows(rows)

    def test_relative_audio_path_is_resolved_from_manifest_not_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "inputs"
            inputs.mkdir()
            wavfile.write(inputs / "signal.wav", SR, pulse_pcm(100))
            manifest = inputs / "manifest.csv"
            self.write_manifest(manifest, [(17, "signal.wav")])
            output, audit = root / "features.csv", root / "audit.json"
            completed = self.run_cli(manifest, output, audit, cwd=root)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            with output.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["track_id"], "17")
            self.assertEqual(float(rows[0]["duration_seconds"]), 100.0)
            self.assertEqual(rows[0]["grid_status"], "ok")
            self.assertIsInstance(json.loads(audit.read_text(encoding="utf-8")), dict)

    def test_duplicate_ids_are_rejected_without_partial_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.csv"
            self.write_manifest(manifest, [(1, "missing_a.wav"), (1, "missing_b.wav")])
            output, audit = root / "features.csv", root / "audit.json"
            completed = self.run_cli(manifest, output, audit, cwd=root)
            self.assertNotEqual(completed.returncode, 0)
            self.assertFalse(output.exists())
            self.assertFalse(audit.exists())

    def test_hold_and_error_rows_are_preserved_with_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wavfile.write(root / "pulse30.wav", SR, pulse_pcm(30))
            wavfile.write(root / "short.wav", SR, np.zeros(SR, dtype=np.float32))
            manifest = root / "manifest.csv"
            self.write_manifest(manifest, [
                (1, "pulse30.wav"), (2, "short.wav"), (3, "not_present.wav")
            ])
            output, audit = root / "features.csv", root / "audit.json"
            completed = self.run_cli(manifest, output, audit, cwd=root)
            self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
            with output.open(encoding="utf-8-sig", newline="") as handle:
                rows = {row["track_id"]: row for row in csv.DictReader(handle)}
            self.assertEqual(set(rows), {"1", "2", "3"})
            self.assertEqual(rows["1"]["status"], "ok")
            self.assertEqual(rows["1"]["grid_status"], "hold")
            self.assertEqual(rows["1"]["grid_reason"], "fewer_than_97_beat_marks")
            self.assertEqual(rows["2"]["status"], "hold")
            self.assertEqual(rows["2"]["reason"], "short_audio")
            self.assertEqual(rows["3"]["status"], "error")
            for track_id in ["2", "3"]:
                for field in ["tempo_bpm", "pulse_clarity", "onbeat_support_deficit"]:
                    self.assertEqual(rows[track_id][field], "")
            self.assertIsInstance(json.loads(audit.read_text(encoding="utf-8")), dict)

    def test_existing_output_audit_and_input_paths_are_never_overwritten(self):
        for collision in ["output_exists", "audit_exists", "output_is_manifest"]:
            with self.subTest(collision=collision), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                manifest = root / "manifest.csv"
                self.write_manifest(manifest, [(1, "missing.wav")])
                original_manifest = manifest.read_bytes()
                output, audit = root / "features.csv", root / "audit.json"
                if collision == "output_exists":
                    output.write_bytes(b"preserve previous features\n")
                elif collision == "audit_exists":
                    audit.write_bytes(b"preserve previous audit\n")
                else:
                    output = manifest
                before = {p: p.read_bytes() for p in [manifest, output, audit] if p.exists()}
                completed = self.run_cli(manifest, output, audit, cwd=root)
                self.assertNotEqual(completed.returncode, 0)
                self.assertEqual(manifest.read_bytes(), original_manifest)
                for path, contents in before.items():
                    self.assertEqual(path.read_bytes(), contents)
                for path in [output, audit]:
                    if path not in before:
                        self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
