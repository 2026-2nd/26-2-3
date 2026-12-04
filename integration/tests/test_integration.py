"""Public synthetic/software contract tests; no private model or reference bytes."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predict as p


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        # Deliberately artificial reference values, not used in production.
        self.reference = p.scorer.FrozenReference((100.0,) * 801, (0.5,) * 801, (0.5,) * 801)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.audio = Path(self.tmp.name) / "dummy.wav"
        self.audio.write_bytes(b"synthetic stub")
        self.y = np.zeros(80 * 22050, dtype=np.float32)
        self.features = dict.fromkeys(p.FEATURES, 0.0)
        self.info = {"stage1_clip_start_seconds": 25, "stage1_clip_duration_seconds": 30}
        self.ok = dict(tempo_bpm=90, pulse_clarity=0.8, onbeat_support_deficit=0.1,
                       status="ok", grid_status="ok", feature_protocol="legacy_full_audio", n_beats=160)

    def execute(self, rf, xgb, rules, *, throws=False):
        with patch.object(p.legacy, "decode_audio", return_value=(self.y, "pcm")), \
             patch.object(p, "stage1_features", return_value=(self.features, self.info)), \
             patch.object(p, "predict_features", return_value={"pred_RandomForest": rf, "pred_XGBoost": xgb}), \
             patch.object(p.legacy, "extract_array", return_value=rules, side_effect=RuntimeError("synthetic failure") if throws else None) as ex:
            row, detail = p.analyze_track("example", self.audio, {}, self.reference)
            self.assertEqual(set(row), set(p.ROW_COLUMNS))
            return row, detail, ex.call_count

    def test_beginner(self):
        row, _, n = self.execute(.6, .7, self.ok)
        self.assertEqual((row["decision_status"], row["binary_beginner"], n), ("labeled", "O", 1))
        self.assertEqual(row["difficulty_score"], 0.0)

    def test_not_beginner(self):
        row, _, n = self.execute(.6, .7, dict(self.ok, tempo_bpm=130, pulse_clarity=.2, onbeat_support_deficit=.9))
        self.assertEqual((row["decision_status"], row["binary_beginner"], n), ("labeled", "X", 1))
        self.assertEqual(row["difficulty_score"], 100.0)

    def test_gate_is_strict_and(self):
        for rf, xgb in [(.50, .9), (.9, .50), (.49, .9), (.9, .49)]:
            row, _, n = self.execute(rf, xgb, self.ok)
            self.assertEqual((row["decision_status"], row["binary_beginner"], n), ("not_selected", None, 0))

    def test_quality_hold(self):
        row, _, n = self.execute(.6, .7, dict(self.ok, grid_status="hold", n_beats=96))
        self.assertEqual((row["decision_status"], row["binary_beginner"], n), ("hold", None, 1))

    def test_stage2_failure(self):
        row, detail, _ = self.execute(.6, .7, self.ok, throws=True)
        self.assertEqual(row["decision_status"], "hold")
        self.assertEqual(row["stage1_status"], "selected")
        self.assertIn("stage2_error", detail)

    def test_center_window(self):
        clip, start = p.center_clip(self.y)
        self.assertEqual((len(clip), start), (30 * 22050, 25))
        self.assertEqual(p.center_clip(self.y[:28 * 22050])[1], 0)
        with self.assertRaises(ValueError):
            p.center_clip(self.y[:24 * 22050])

    def test_missing_audio(self):
        row, _ = p.analyze_track("missing", self.audio.with_name("absent.wav"), {}, self.reference)
        self.assertEqual((row["decision_status"], row["decision_reason"], row["binary_beginner"]), ("hold", "audio_not_found", None))

    def test_manifest_no_truth_or_duplicate_ids(self):
        m = self.audio.with_suffix(".csv")
        m.write_text("track_id,audio_path,truth\n1,a.wav,O\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            p.read_manifest(m)
        m.write_text("track_id,audio_path\n001,a.wav\n1,b.wav\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            p.read_manifest(m)

    def test_s_boundary(self):
        s = p.scorer.BEGINNER_UPPER
        self.assertEqual(p.scorer.classify_score(s)[1], "O")
        self.assertEqual(p.scorer.classify_score(np.nextafter(s, np.inf))[1], "X")


if __name__ == "__main__":
    unittest.main()
