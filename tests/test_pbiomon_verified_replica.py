import gzip
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from pbiomon_legacy_partitions import emit
from pbiomon_serial_train import SerialTraining
from pbiomon_stage_legacy import fingerprint, link_cached_image_with_fingerprint
from pbiomon_train import checksum, write_json
from pbiomon_verify_replica_legacy import frozen_legacy_catalog, verify_images


@unittest.skipUnless(sys.platform.startswith("linux"), "Replica verification uses the Linux boot identity")
class VerifiedReplicaTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        nodes = {"leader": {}, "worker": {}}
        self.leader, self.worker = [
            self.controller(root, node, nodes) for node in nodes
        ]
        self.frozen = self.leader.root / "frozen"
        incoming = self.worker.root / ".frozen-replica"
        rows = []
        for split in ("train", "test"):
            contents = f"historical {split} photo".encode()
            sha = hashlib.sha256(contents).hexdigest()
            name = f"legacy_{sha}.jpg"
            rel = Path("images") / split / name
            cached = root / name
            cached.write_bytes(contents)
            cached.chmod(0o400)
            original = self.frozen / rel
            original.parent.mkdir(parents=True, exist_ok=True)
            checked, stamp = link_cached_image_with_fingerprint(cached, original, sha, {})
            self.assertEqual(checked, sha)
            saved = incoming / rel
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, saved)
            rows.append({"origin": "legacy", "image": str(rel), "split": split,
                         "image_sha256": sha, "legacy_image_fingerprint": stamp})
        self.relative = Path(rows[0]["image"])
        manifest = self.frozen / "manifest.jsonl.gz"
        with gzip.open(manifest, "wt", encoding="utf-8") as out:
            for row in rows:
                emit(out, row)
        yaml = self.frozen / "data.yaml"
        write_json(yaml, {"train": "train.txt", "val": "test.txt", "test": "test.txt"})
        receipt = self.frozen / "receipt.json"
        sizes = {"train": 1, "test": 1}
        write_json(receipt, {"status": "frozen", "purpose": "launch-check", "split_sizes": sizes,
                             "files": {p.name: checksum(p) for p in (yaml, manifest)}})
        spec = {"receipt": str(receipt), "sha256": checksum(receipt)}
        catalog = frozen_legacy_catalog(self.frozen, spec["sha256"])
        evidence = self.worker.work / "legacy-byte-proof"
        evidence.mkdir()
        catalog_path = evidence / "catalog.json"
        write_json(catalog_path, {"status": "legacy_replica_catalog", "splits": catalog})
        verify_images(incoming, catalog_path, evidence / "scan", 1)
        self.payload = {"dataset": spec, "purpose": "launch-check", "legacy_catalog": catalog,
                        "loader": {"split_sizes": sizes, "verified_label_caches": {}}}

    @staticmethod
    def controller(root, node, nodes):
        config = root / f"{node}.json"
        write_json(config, {"root": str(root / node), "node": node, "nodes": nodes,
                            "training": {"gpus": 2, "local_gpus": 1}})
        return SerialTraining(config)

    def run_replica(self, change_during_transfer):
        calls = []
        incoming = self.worker.root / ".frozen-replica"
        self.leader.rpc = lambda name, verb, payload: self.worker.serve(verb, payload)

        def copy(name, source, target, fabric, *, checksum_files=False, exclude_verified_legacy=False):
            calls.append(exclude_verified_legacy)
            self.assertTrue(checksum_files)
            for path in source.rglob("*"):
                if not path.is_file() or (exclude_verified_legacy and path.name.startswith("legacy_")):
                    continue
                output = incoming / path.relative_to(source)
                output.parent.mkdir(parents=True, exist_ok=True)
                if output.exists():
                    output.unlink()
                shutil.copy2(path, output)
            if change_during_transfer and exclude_verified_legacy:
                path = incoming / self.relative
                path.chmod(0o600)
                path.write_bytes(b"replica contents changed")
                path.chmod(0o400)

        self.leader.copy = copy
        result = self.leader.sync_replica("worker", self.payload, "fast")
        return result, calls

    def test_current_proof_skips_verified_historical_files(self):
        result, calls = self.run_replica(False)
        self.assertEqual(calls, [True])
        self.assertTrue(result["reused_legacy"])

    def test_changed_replica_is_repaired_with_full_copy(self):
        result, calls = self.run_replica(True)
        self.assertEqual(calls, [True, False])
        self.assertFalse(result["reused_legacy"])
        self.assertEqual(checksum(self.frozen / self.relative),
                         checksum(self.worker.root / "frozen" / self.relative))

    def test_changed_source_fails_when_hash_differs(self):
        original = self.frozen / self.relative
        before = fingerprint(original.lstat())
        original.chmod(0o600)
        old = original.read_bytes()
        original.write_bytes(b"x" + old[1:])
        original.chmod(0o400)
        os.utime(original, ns=(before[3], before[3]))
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            frozen_legacy_catalog(self.frozen, self.payload["dataset"]["sha256"])


if __name__ == "__main__":
    unittest.main()
