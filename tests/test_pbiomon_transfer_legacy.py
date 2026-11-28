"""Check the legacy media resume boundary when the preferred address returns."""

from errno import EADDRNOTAVAIL, ETIMEDOUT
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pbiomon_stage_legacy import image_path, pack, receive
import pbiomon_transfer_legacy as transfer


class PreferredLinkRecoveryTests(unittest.TestCase):
    def make_inputs(self, root):
        source = root / "source"
        source.mkdir()
        entries = {}
        for index in range(3):
            body = f"Synthetic verified media {index}".encode()
            filename = Path(f"photo-{index}.jpg")
            (source / filename).write_bytes(body)
            entries[hashlib.sha256(body).hexdigest()] = filename
        return source, entries

    def test_preferred_link_resumes_after_a_verified_fallback_file(self):
        for error, expected_recoveries in ((EADDRNOTAVAIL, 1), (ETIMEDOUT, 0)):
            with self.subTest(error=error), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                source, entries = self.make_inputs(root)
                cache = root / "cache"
                status = root / "transfer.json"
                routes = [{"interface": "preferred", "batch": 3}, {"interface": "fallback", "batch": 3}]
                job = {
                    "target_status": str(status), "cache": str(cache), "routes": routes,
                    "partition_receipt_sha256": "test", "server_cert": "disposable",
                }
                calls = []

                def fetch(route, ctx, wanted, all_entries, cache, receipt_sha, *, stop_after_file=None):
                    calls.append((route["interface"], wanted.copy()))
                    if len(calls) == 1:
                        raise OSError(error, "simulated preferred route failure")
                    chosen = {sha: all_entries[sha] for sha in wanted}
                    stream = io.BytesIO()
                    pack(chosen, source, stream)
                    stream.seek(0)
                    receive(chosen, cache, stream, stop_after_file=stop_after_file)

                with (
                    mock.patch.object(transfer, "snapshot", return_value=entries),
                    mock.patch.object(transfer.ssl, "create_default_context"),
                    mock.patch.object(transfer, "fetch", side_effect=fetch),
                    mock.patch.object(transfer, "local_address_available", return_value=True),
                ):
                    transfer.transfer(job)

                expected_calls = [("preferred", list(entries)), ("fallback", list(entries))]
                if expected_recoveries:
                    expected_calls.append(("preferred", list(entries)[1:]))
                self.assertEqual(calls, expected_calls)
                receipt = json.loads(status.read_bytes())
                self.assertEqual(receipt["status"], "complete")
                self.assertEqual(receipt["present_images"], 3)
                self.assertEqual(receipt["preferred_address_recoveries"], expected_recoveries)
                self.assertEqual(receipt["new_bytes"], sum((source / p).stat().st_size for p in entries.values()))
                for sha, relative in entries.items():
                    self.assertEqual(image_path(cache, sha).read_bytes(), (source / relative).read_bytes())

    def test_ordinary_receive_still_rejects_a_missing_requested_photo(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source, entries = self.make_inputs(root)
            first = next(iter(entries))
            stream = io.BytesIO()
            pack({first: entries[first]}, source, stream)
            stream.seek(0)
            with self.assertRaisesRegex(ValueError, "2 selected photos missing"):
                receive(entries, root / "cache", stream)
            self.assertEqual(image_path(root / "cache", first).read_bytes(), (source / entries[first]).read_bytes())
