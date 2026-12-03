"""Check the legacy media resume boundary when the preferred address returns."""

from errno import EADDRNOTAVAIL, ETIMEDOUT
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pbiomon_stage_legacy import image_path, link_cached_image, load_verified_cache, pack, receive, verify_cached_images
from pbiomon_train import checksum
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

    def test_verified_inode_skips_rehash_but_changed_bytes_are_rechecked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source, entries = self.make_inputs(root)
            cache = root / "cache"
            stream = io.BytesIO()
            pack(entries, source, stream)
            stream.seek(0)
            receive(entries, cache, stream)
            output = root / "verified"
            verify_cached_images(entries, cache, output, "partition-receipt-sha", 2)
            receipt, manifest = output / "receipt.json", output / "verified-legacy-media.jsonl.gz"
            verified = load_verified_cache(cache, receipt, manifest, "partition-receipt-sha", checksum(manifest))
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_verified_cache(cache, receipt, manifest, "different-partition-receipt-sha", checksum(manifest))

            unchanged, changed = list(entries)[:2]
            unchanged_path = image_path(cache, unchanged)
            with mock.patch("pbiomon_stage_legacy.checksum", side_effect=AssertionError("Unexpected image read")):
                self.assertEqual(link_cached_image(unchanged_path, root / "frozen.jpg", unchanged, verified), unchanged)
            self.assertEqual(unchanged_path.stat().st_ino, (root / "frozen.jpg").stat().st_ino)

            changed_path = image_path(cache, changed)
            original = changed_path.stat()
            new_bytes = b"x" * original.st_size
            changed_path.chmod(0o600)
            changed_path.write_bytes(new_bytes)
            os.utime(changed_path, ns=(original.st_atime_ns, original.st_mtime_ns))
            changed_path.chmod(0o400)
            actual = link_cached_image(changed_path, root / "changed.jpg", changed, verified)
            self.assertEqual(actual, hashlib.sha256(new_bytes).hexdigest())
            self.assertNotEqual(actual, changed)
