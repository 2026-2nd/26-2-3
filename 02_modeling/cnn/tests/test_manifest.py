"""Synthetic CSV/file fixtures for join, provenance and fixed-split safeguards."""
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

SCRIPT = Path(__file__).resolve().parents[1] / "prepare_manifest.py"
SPEC = importlib.util.spec_from_file_location("cnn_prepare_manifest_tested", SCRIPT)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="cnn-manifest-fixture-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "audio").mkdir()
        self.tables = {"audio": [], "labels": [], "splits": [], "metadata": []}
        self.fields = {
            "audio": ["track_id", "audio_path", "source_kind", "source_sha256", "pcm_sha256", "source_url", "license"],
            "labels": ["track_id", "decision_status", "beginner_binary", "s_feature_protocol", "rule_version",
                       "label_version", "reference_sha256", "decision_reason"],
            "splits": ["track_id", "split"], "metadata": ["track_id", "artist_id", "pcm_sha256"],
        }
        for i in range(1, 7):
            (self.root / "audio" / f"{i}.wav").write_bytes(f"synthetic fixture {i}".encode())
            self.tables["audio"].append({"track_id": str(i), "audio_path": f"audio/{i}.wav", "source_kind": "fma_clip",
                "source_sha256": "", "pcm_sha256": "", "source_url": "https://example.invalid/audio", "license": "fixture-only"})
            self.tables["labels"].append({"track_id": str(i), "decision_status": "labeled", "beginner_binary": str(i % 2),
                "s_feature_protocol": module.FEATURE_PROTOCOL, "rule_version": module.RULE_VERSION,
                "label_version": module.LABEL_VERSION, "reference_sha256": module.REFERENCE_SHA256,
                "decision_reason": ""})
            self.tables["splits"].append({"track_id": str(i), "split": ["train", "val", "test"][(i - 1) // 2]})
            self.tables["metadata"].append({"track_id": str(i), "artist_id": str(100 + i),
                "pcm_sha256": hashlib.sha256(f"fixture PCM {i}".encode()).hexdigest()})
        self.save()

    def save(self):
        for name, rows in self.tables.items():
            with (self.root / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=self.fields[name], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)

    def prepare(self, dirname="out"):
        return module.prepare_manifest(*(self.root / (name + ".csv") for name in ("audio", "labels", "splits", "metadata")),
                                       self.root / dirname)

    def rows(self, name):
        with (self.root / "out" / name).open(encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def test_normalized_join_preserves_split_order_relative_paths_and_input_hashes(self):
        self.tables["audio"][0]["track_id"] = "0001"
        self.tables["labels"][0]["track_id"] = "1.0"
        self.tables["metadata"][0]["artist_id"] = "00101.00"
        self.tables["audio"][0]["source_kind"] = "full_track"
        self.save()
        before = {name: hashlib.sha256((self.root / (name + ".csv")).read_bytes()).hexdigest() for name in self.tables}
        result = self.prepare()
        rows = self.rows("manifest.csv")
        self.assertEqual([r["track_id"] for r in rows], list(map(str, range(1, 7))))
        self.assertEqual([r["split"] for r in rows], ["train", "train", "validation", "validation", "test", "test"])
        self.assertEqual(rows[0]["artist_id"], "101")
        self.assertEqual(rows[0]["audio_path"], str(self.root / "audio/1.wav"))
        self.assertEqual(rows[0]["expected_pcm_sha256"], "")
        self.assertEqual(rows[1]["expected_pcm_sha256"], self.tables["metadata"][1]["pcm_sha256"])
        self.assertEqual(result["n_eligible"], 6)
        self.assertEqual(result["n_excluded"], 0)
        self.assertEqual(result["split_name_normalisation"], {"val->validation": 2})
        self.assertFalse(result["split_regenerated"])
        self.assertFalse(result["labels_generated_or_imputed"])
        for role, name in [("audio_manifest", "audio"), ("labels", "labels"), ("splits", "splits"), ("metadata", "metadata")]:
            self.assertEqual(result["inputs"][role]["sha256"], before[name])
            self.assertEqual(hashlib.sha256((self.root / (name + ".csv")).read_bytes()).hexdigest(), before[name])

    def test_missing_hold_unselected_and_audio_failures_are_excluded_not_negative(self):
        self.tables["labels"] = self.tables["labels"][1:]
        self.tables["labels"][0].update(decision_status="hold", beginner_binary="", decision_reason="quality_hold")
        self.tables["labels"][1].update(decision_status="not_selected", beginner_binary="")
        self.tables["audio"] = [r for r in self.tables["audio"] if r["track_id"] != "4"]
        (self.root / "audio/5.wav").unlink()
        self.save()
        result = self.prepare()
        self.assertEqual(result["n_eligible"], 1)
        self.assertEqual(result["n_excluded"], 5)
        self.assertEqual(result["excluded_reasons"], {"missing_label": 1, "hold": 1, "not_selected": 1,
            "missing_audio_record": 1, "audio_file_missing": 1})
        self.assertEqual([r["track_id"] for r in self.rows("manifest.csv")], ["6"])
        self.assertEqual(self.rows("excluded.csv")[1]["detail"], "quality_hold")

    def test_duplicate_normalized_and_unknown_ids_rejected_before_output(self):
        for name in self.tables:
            for kind in ("duplicate", "unknown"):
                with self.subTest(table=name, kind=kind):
                    extra = dict(self.tables[name][0])
                    extra["track_id"] = "0001.0" if kind == "duplicate" else "999"
                    self.tables[name].append(extra)
                    self.save()
                    with self.assertRaises(module.ManifestError):
                        self.prepare()
                    self.assertFalse((self.root / "out").exists())
                    self.tables[name].pop()

    def test_frozen_label_contract_and_unlabeled_blank_values_enforced(self):
        row = self.tables["labels"][0]
        for key, bad in [("beginner_binary", "0.0"), ("s_feature_protocol", "30sec"),
                         ("rule_version", "new_rule"), ("label_version", "other"),
                         ("reference_sha256", "0" * 64), ("decision_status", "unknown")]:
            with self.subTest(field=key):
                original = row[key]
                row[key] = bad
                self.save()
                with self.assertRaises(module.ManifestError):
                    self.prepare()
                row[key] = original
        row["decision_status"] = "hold"
        self.save()
        with self.assertRaises(module.ManifestError):
            self.prepare()
        self.assertFalse((self.root / "out").exists())

    def test_artist_and_known_audio_overlap_rejected_across_fixed_splits(self):
        original = self.tables["metadata"][2]["artist_id"]
        self.tables["metadata"][2]["artist_id"] = self.tables["metadata"][0]["artist_id"]
        self.tables["labels"][2].update(decision_status="hold", beginner_binary="")
        self.save()
        with self.assertRaises(module.ManifestError):
            self.prepare()
        self.tables["metadata"][2]["artist_id"] = original
        for index in (0, 2):
            self.tables["audio"][index]["source_sha256"] = "a" * 64
        self.save()
        with self.assertRaises(module.ManifestError):
            self.prepare()
        self.assertFalse((self.root / "out").exists())

    def test_source_kind_hash_validation_and_pcm_conflict_enforced(self):
        row = self.tables["audio"][0]
        for key, bad in [("source_kind", ""), ("source_kind", "unknown"), ("audio_path", ""),
                         ("source_sha256", "not-a-hash"), ("pcm_sha256", "b" * 64)]:
            with self.subTest(field=key, bad=bad):
                original = row[key]
                row[key] = bad
                self.save()
                with self.assertRaises(module.ManifestError):
                    self.prepare()
                row[key] = original

    def test_schema_missing_metadata_invalid_split_and_overwrite_are_rejected(self):
        original = (self.root / "audio.csv").read_bytes()
        (self.root / "audio.csv").write_bytes(b"track_id,audio_path\n1,audio/1.wav\n")
        with self.assertRaises(module.ManifestError):
            self.prepare()
        (self.root / "audio.csv").write_bytes(original)
        removed = self.tables["metadata"].pop()
        self.save()
        with self.assertRaises(module.ManifestError):
            self.prepare()
        self.tables["metadata"].append(removed)
        self.tables["splits"][0]["split"] = "external"
        self.save()
        with self.assertRaises(module.ManifestError):
            self.prepare()
        self.tables["splits"][0]["split"] = "train"
        self.save()
        self.prepare()
        manifest = (self.root / "out/manifest.csv").read_bytes()
        with self.assertRaises(module.ManifestError):
            self.prepare()
        self.assertEqual((self.root / "out/manifest.csv").read_bytes(), manifest)

    def test_no_labels_writes_exclusion_audit_and_returns_nonzero_without_fabricating_targets(self):
        self.tables["labels"] = []
        self.save()
        arguments = []
        for flag, name in [("audio-manifest", "audio"), ("labels", "labels"), ("splits", "splits"), ("metadata", "metadata")]:
            arguments.extend(["--" + flag, str(self.root / (name + ".csv"))])
        arguments.extend(["--output-dir", str(self.root / "out")])
        with redirect_stdout(io.StringIO()):
            self.assertEqual(module.main(arguments), 2)
        result = json.loads((self.root / "out/audit.json").read_text())
        self.assertEqual(result["status"], "no_eligible_rows")
        self.assertEqual(result["excluded_reasons"], {"missing_label": 6})
        self.assertEqual(self.rows("manifest.csv"), [])

    def test_independent_label_provenance_is_preserved_and_mixed_policies_rejected(self):
        for key in ("selection_policy", "label_origin", "target"):
            self.fields["labels"].append(key)
        for row in self.tables["labels"]:
            row.update(selection_policy="none", label_origin="frozen_s_rule_without_model_predictions",
                       target="s_rule_beginner_binary")
        self.save()
        result = self.prepare()
        self.assertEqual(result["label_provenance_policy"]["selection_policy"], "none")
        self.assertTrue(all(r["label_origin"] == "frozen_s_rule_without_model_predictions" for r in self.rows("manifest.csv")))
        self.tables["labels"][0].update(selection_policy="rf_xgb_both_gt_050", label_origin="integrated_gate")
        self.save()
        with self.assertRaises(module.ManifestError):
            self.prepare("mixed_out")
        self.assertFalse((self.root / "mixed_out").exists())


if __name__ == "__main__":
    unittest.main()
