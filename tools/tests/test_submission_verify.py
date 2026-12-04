import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_submission as v


class PublicVerificationTests(unittest.TestCase):
    def test_git_blob_known_empty(self):
        self.assertEqual(v.git_blob(b""), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")

    def test_frozen_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"docs/submission").mkdir(parents=True)
            (root/"a.txt").write_bytes(b"original")
            (root/v.MANIFEST).write_text(json.dumps({"base_commit":"fixture",
                "protected_files":{"a.txt":v.git_blob(b"original")}}), encoding="utf-8")
            self.assertEqual(v.frozen_files(root)["protected_files_verified"],1)
            (root/"a.txt").write_bytes(b"altered")
            with self.assertRaises(ValueError):
                v.frozen_files(root)

    def test_mcnemar(self):
        self.assertEqual(v.exact_mcnemar(7,1), .0703125)
        self.assertEqual(v.exact_mcnemar(0,0), 1)

    def test_confusion(self):
        cm={"X":{"X":6,"O":4},"O":{"X":5,"O":8}}
        m=v.cm_metrics(cm)
        self.assertEqual(m["n"],23)
        self.assertEqual(m["correct"],14)
        self.assertAlmostEqual(m["macro_f1"], .6057142857142856)

    def test_require_is_not_python_assert(self):
        with self.assertRaises(ValueError):
            v.require(False, "invalid")

    def test_regression_stored_aggregates(self):
        self.assertEqual(v.regression(v.ROOT)["oof_candidates"],2270)

    def test_clip30_stored_aggregates(self):
        self.assertEqual(v.clip30(v.ROOT)["eligible"],899)

    def test_paired_stored_aggregates(self):
        self.assertEqual(v.paired(v.ROOT)["exact_mcnemar_p"],.0703125)

    def test_general_stored_aggregates(self):
        self.assertEqual(v.general61(v.ROOT)["a_O"],17)

    def test_remix_stored_aggregates(self):
        self.assertEqual(v.remix(v.ROOT)["candidates"]["A"]["success"],48)


if __name__ == "__main__":
    unittest.main()
