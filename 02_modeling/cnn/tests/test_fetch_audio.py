"""Offline acquisition-contract tests; fixtures are not musical research data."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch_cnn_audio as fetch


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.labels = self.directory / "labels.csv"
        self.metadata = self.directory / "metadata.csv"
        self.write(self.labels, ["track_id", "decision_status", "beginner_binary"],
                   [{"track_id": "1", "decision_status": "labeled", "beginner_binary": "0"},
                    {"track_id": "2", "decision_status": "hold", "beginner_binary": ""}])
        self.write(self.metadata, ["track_id", "archive_member", "license", "pcm_sha256"],
                   [{"track_id": "1", "archive_member": "fma_medium/000/000001.mp3", "license": "fixture", "pcm_sha256": "a" * 64},
                    {"track_id": "2", "archive_member": "fma_medium/000/000002.mp3", "license": "fixture", "pcm_sha256": ""}])

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def write(path, fields, rows):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def acquirer(self, present=True, oversized=False, crc_error=False):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            if present:
                archive.writestr("fma_medium/000/000001.mp3", b"synthetic software fixture bytes")
        def open_archive(name, suffix):
            archive = zipfile.ZipFile(io.BytesIO(buffer.getvalue()))
            if oversized:
                archive.infolist()[0].file_size = fetch.MAX_FILE_BYTES + 1
            return archive
        def entry_bytes(archive, info):
            if crc_error:
                raise zipfile.BadZipFile("CRC fixture mismatch")
            return archive.read(info)
        return SimpleNamespace(archive=open_archive, entry_bytes=entry_bytes)

    def test_zero_label_is_downloaded_hold_skipped_hashes_preserved(self):
        result = fetch.acquire_audio(self.labels, self.metadata, self.directory / "out", acquirer=self.acquirer())
        self.assertEqual((result["status"], result["acquired_tracks"], result["skipped_nonlabeled_tracks"]), ("complete", 1, 1))
        with (self.directory / "out/audio_manifest.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["track_id"] for r in rows], ["1"])
        self.assertEqual(rows[0]["source_kind"], "fma_clip")
        self.assertEqual(rows[0]["pcm_sha256"], "a" * 64)
        self.assertEqual(rows[0]["source_sha256"], hashlib.sha256(b"synthetic software fixture bytes").hexdigest())
        self.assertFalse(result["pcm_decoded_or_verified_here"])
        self.assertTrue((self.directory / "out/audio/000001.mp3").is_file())

    def test_missing_member_is_explicit_partial_failure(self):
        result = fetch.acquire_audio(self.labels, self.metadata, self.directory / "out", acquirer=self.acquirer(present=False))
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["failure_reasons"], {"missing_archive_member": 1})
        self.assertTrue((self.directory / "out/audio_manifest.partial.csv").is_file())
        self.assertFalse((self.directory / "out/audio_manifest.csv").exists())

    def test_size_bound_and_crc_errors_cannot_produce_success(self):
        for kind, reason in [("oversized", "member_size_out_of_bounds"), ("crc_error", "member_acquisition_failed")]:
            with self.subTest(kind=kind):
                result = fetch.acquire_audio(self.labels, self.metadata, self.directory / kind,
                                             acquirer=self.acquirer(**{kind: True}))
                self.assertEqual(result["failed_tracks"], 1)
                self.assertEqual(result["failure_reasons"], {reason: 1})
                self.assertFalse(any((self.directory / kind / "audio").iterdir()))

    def test_output_directory_must_be_new(self):
        out = self.directory / "out"
        out.mkdir()
        with self.assertRaises(fetch.ManifestError):
            fetch.acquire_audio(self.labels, self.metadata, out, acquirer=self.acquirer())

    def test_invalid_member_or_hold_label_fails_before_directory_creation(self):
        self.write(self.labels, ["track_id", "decision_status", "beginner_binary"],
                   [{"track_id": "1", "decision_status": "hold", "beginner_binary": "0"}])
        with self.assertRaises(fetch.ManifestError):
            fetch.acquire_audio(self.labels, self.metadata, self.directory / "out", acquirer=self.acquirer())
        self.assertFalse((self.directory / "out").exists())
        self.write(self.labels, ["track_id", "decision_status", "beginner_binary"],
                   [{"track_id": "1", "decision_status": "labeled", "beginner_binary": "1"}])
        self.write(self.metadata, ["track_id", "archive_member", "license"],
                   [{"track_id": "1", "archive_member": "fma_full/000/000001.mp3", "license": "fixture"}])
        with self.assertRaises(fetch.ManifestError):
            fetch.acquire_audio(self.labels, self.metadata, self.directory / "out", acquirer=self.acquirer())

    def test_workers_bounded_before_network(self):
        for workers in (0, 9, True):
            with self.subTest(workers=workers), self.assertRaises(fetch.ManifestError):
                fetch.acquire_audio(self.labels, self.metadata, self.directory / "out", workers, self.acquirer())

    def test_request_requires_exact_range_and_records_success(self):
        records = []
        request = fetch.bounded_request(self.directory / "requests.jsonl", records, threading.Lock())
        def curl(command, **kwargs):
            Path(command[command.index("--dump-header") + 1]).write_bytes(b"HTTP/2 206\r\nContent-Range: bytes 10-12/100\r\n\r\n")
            self.assertEqual(command[command.index("--max-time") + 1], "25")
            return SimpleNamespace(returncode=0, stdout=b"abc", stderr=b"")
        with patch.object(fetch.subprocess, "run", side_effect=curl) as mocked:
            self.assertEqual(request(fetch.ARCHIVE_URL, "10-12"), (10, 100, b"abc"))
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(records[0]["status"], "ok")
        self.assertEqual(json.loads((self.directory / "requests.jsonl").read_text())["bytes"], 3)
        with self.assertRaises(ValueError):
            request("https://example.org/audio.zip", "10-12")

    def test_wrong_range_fails_after_exactly_two_attempts(self):
        records = []
        request = fetch.bounded_request(self.directory / "requests.jsonl", records, threading.Lock())
        def curl(command, **kwargs):
            Path(command[command.index("--dump-header") + 1]).write_bytes(b"HTTP/2 206\r\nContent-Range: bytes 0-2/100\r\n\r\n")
            return SimpleNamespace(returncode=0, stdout=b"abc", stderr=b"")
        with patch.object(fetch.subprocess, "run", side_effect=curl) as mocked:
            with self.assertRaises(OSError):
                request(fetch.ARCHIVE_URL, "10-12", attempts=99)
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(len(records), 2)
        self.assertTrue(all(r["status"] == "error" for r in records))


if __name__ == "__main__":
    unittest.main()
