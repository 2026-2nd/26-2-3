"""Contract tests; no external evaluation tracks or human labels."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predict_clip30 as p


class Clip30IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.audio = Path(self.tmp.name) / "mock.wav"
        self.audio.write_bytes(b"mock")
        self.y = np.ones(80 * 22050, dtype=np.float32)
        self.reference = p.scorer30.FrozenReference(
            tempo_bpm=(100., 110., 120.), pulse_clarity=(.3, .4, .5),
            onbeat_support_deficit=(.2, .3, .4), beginner_upper=39.89769820971866,
            sha256="mock", config_sha256=p.STAGE2["config_sha256"])
        self.info = dict(stage1_clip_start_seconds=25, stage1_clip_duration_seconds=30., stage1_pcm_sha256="matched")
        self.ok = dict(tempo_bpm=90., pulse_clarity=.8, onbeat_support_deficit=.1,
                       duration_seconds=30., segment_start_seconds=25, pcm_sha256="matched",
                       status="ok", grid_status="ok", n_beats=17, n_intervals=16,
                       regular_fraction=1., abnormal_gap_fraction=0.,
                       feature_protocol=p.STAGE2["feature_protocol"],
                       extractor_version=p.STAGE2["extractor_version"],
                       config_sha256=p.STAGE2["config_sha256"])

    def execute(self, rf=.7, xgb=.7, features=None, *, scope="full", y=None, raises=None):
        values = dict.fromkeys(p.previous.FEATURES, 0.)
        with patch.object(p.previous.legacy, "decode_audio", return_value=(self.y if y is None else y, "full")), \
             patch.object(p.previous, "stage1_features", return_value=(values, self.info)), \
             patch.object(p.previous, "predict_features", return_value={"pred_RandomForest": rf, "pred_XGBoost": xgb}), \
             patch.object(p.features30, "extract_array", return_value=self.ok if features is None else features, side_effect=raises) as ex:
            row, detail = p.analyze_track("test", self.audio, {}, self.reference, audio_scope=scope)
            self.assertEqual(set(row), set(p.ROW_COLUMNS))
            return row, detail, ex.call_count

    def test_beginner_and_pcm(self):
        row, _, count = self.execute()
        self.assertEqual((row["binary_beginner"], row["decision_status"], row["s_same_pcm"], count), ("O", "labeled", True, 1))
        self.assertEqual(row["difficulty_score"], 0.)
        self.assertEqual(row["label_version"], "beginner_binary_clip30_v1")

    def test_not_beginner(self):
        row, _, _ = self.execute(features=dict(self.ok, tempo_bpm=130., pulse_clarity=.1, onbeat_support_deficit=.7))
        self.assertEqual((row["binary_beginner"], row["difficulty_score"]), ("X", 100.))

    def test_gate_strict_and(self):
        for rf, xgb in ((.5, .9), (.9, .5), (.49, .9), (.9, .49)):
            row, _, n = self.execute(rf, xgb)
            self.assertEqual((row["decision_status"], row["binary_beginner"], n), ("not_selected", None, 0))

    def test_insufficient_beat_marks(self):
        row, _, _ = self.execute(features=dict(self.ok, n_beats=16, n_intervals=15))
        self.assertEqual((row["decision_status"], row["binary_beginner"]), ("hold", None))

    def test_bad_quality(self):
        row, _, _ = self.execute(features=dict(self.ok, regular_fraction=.84))
        self.assertEqual((row["decision_status"], row["binary_beginner"]), ("hold", None))

    def test_wrong_protocol(self):
        row, _, _ = self.execute(features=dict(self.ok, feature_protocol="legacy_full_audio"))
        self.assertEqual((row["decision_status"], row["binary_beginner"]), ("hold", None))

    def test_mismatched_pcm_or_window(self):
        for change in ({"pcm_sha256": "wrong"}, {"segment_start_seconds": 24}, {"duration_seconds": 29.}):
            row, _, _ = self.execute(features=dict(self.ok, **change))
            self.assertEqual((row["decision_status"], row["decision_reason"], row["binary_beginner"], row["s_same_pcm"]),
                             ("hold", "stage_window_mismatch", None, False))

    def test_stage2_error_keeps_selection(self):
        row, detail, _ = self.execute(raises=RuntimeError("synthetic"))
        self.assertEqual((row["decision_status"], row["stage1_status"], row["binary_beginner"]), ("hold", "selected", None))
        self.assertIn("stage2_error", detail)

    def test_long_audio_rejected_in_clip_mode(self):
        row, _, n = self.execute(scope="clip")
        self.assertEqual((row["decision_status"], row["decision_reason"], n), ("hold", "clip_source_too_long_use_explicit_full_scope", 0))

    def test_missing_audio(self):
        row, _ = p.analyze_track("missing", self.audio.with_name("absent.wav"), {}, self.reference, audio_scope="full")
        self.assertEqual((row["decision_status"], row["decision_reason"]), ("hold", "audio_not_found"))

    def test_source_contract_and_schema(self):
        p.verify_sources()
        p.previous.verify_sources()
        self.assertEqual(len(p.ROW_COLUMNS), len(set(p.ROW_COLUMNS)))
        self.assertEqual(p.previous.CONTRACT["stage1"]["threshold"], .5)

    def test_manifest_rejects_truth_and_normalized_duplicates(self):
        manifest = self.audio.with_suffix(".csv")
        for content in ("track_id,audio_path,truth\n1,a.wav,O\n", "track_id,audio_path\n001,a.wav\n1,b.wav\n"):
            manifest.write_text(content, encoding="utf-8")
            with self.assertRaises(ValueError):
                p.previous.read_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
