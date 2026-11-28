"""Behavior checks use disposable files and synthetic source records only."""
import concurrent.futures
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

MODULE = Path(__file__).resolve().parents[1] / 'tools/pbiomon_sync.py'
SPEC = importlib.util.spec_from_file_location('pbiomon_sync', MODULE)
sync = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sync)


def record(rid='A', species='s1', kind='PHOTO', url=None):
    return {
        'resourceId': rid, 'resourceType': kind, 'monitorUnitId': 'unit1',
        'monitorUnitName': 'test', 'fileName': 'same-name.jpg',
        'capturedAt': '2020-01-01 00:00:00', 'resourcePath': None,
        'downloadUrl': url or 'https://resource.pbiomon.cn/test.jpg?token=do-not-log',
        'speciesId': species, 'speciesName': 'species-' + species,
        'finalIdentification': {
            'id': 'final-' + species, 'identifiedAt': '2026-11-01 12:00:00',
            'identifierId': None, 'identifierName': None, 'remarks': [],
            'attributes': [{key: None for key in ('gender', 'age', 'postureBehavior',
                           'generalBehavior', 'breedingBehavior', 'groupingBehavior', 'photoQuality')}],
            'boxCount': 1, 'boxesComplete': False,
            'boxes': [{'left': 10, 'top': 20, 'width': 30, 'height': 40,
                       'isAI': None, 'frameId': None if kind == 'PHOTO' else 1,
                       'tsMs': None if kind == 'PHOTO' else 40,
                       'coordinateUnit': 'UNKNOWN', 'referenceWidth': None,
                       'referenceHeight': None, 'complete': False}],
        },
        'ai': {'hasResult': False, 'comparisonStatus': 'NO_RESULT', 'species': [], 'isConsistent': None},
    }


def page(records, cursor=None):
    return {'code': 0, 'msg': '成功', 'data': {'records': records, 'count': len(records),
            'pageSize': 200, 'hasMore': cursor is not None, 'nextCursor': cursor}}


class CredentialTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path = self.root / 'state/api-credentials.json'
        self.path.parent.mkdir(mode=0o700)
        self.args = SimpleNamespace(root=str(self.root), credentials_file=None)

    def tearDown(self):
        self.temp.cleanup()

    def write_secret(self, value='synthetic-file-secret'):
        self.path.write_text(json.dumps({'app_secret': value}))
        self.path.chmod(0o600)

    def test_default_restricted_file_avoids_prompt(self):
        self.write_secret()
        with mock.patch.dict(sync.os.environ, {}, clear=True), mock.patch.object(sync.getpass, 'getpass') as prompt:
            self.assertEqual(sync.load_api_secret(self.args), 'synthetic-file-secret')
            prompt.assert_not_called()

    def test_environment_overrides_default_file_and_is_removed(self):
        self.write_secret()
        with mock.patch.dict(sync.os.environ, {'API_APP_SECRET': 'synthetic-environment-secret'}):
            self.assertEqual(sync.load_api_secret(self.args), 'synthetic-environment-secret')
            self.assertNotIn('API_APP_SECRET', sync.os.environ)

    def test_explicit_file_overrides_environment_and_environment_is_removed(self):
        self.write_secret()
        self.args.credentials_file = str(self.path)
        with mock.patch.dict(sync.os.environ, {'API_APP_SECRET': 'synthetic-environment-secret'}):
            self.assertEqual(sync.load_api_secret(self.args), 'synthetic-file-secret')
            self.assertNotIn('API_APP_SECRET', sync.os.environ)

    def test_missing_default_file_preserves_hidden_prompt_without_saving(self):
        with mock.patch.dict(sync.os.environ, {}, clear=True), mock.patch.object(sync.getpass, 'getpass', return_value='synthetic-prompt-secret') as prompt:
            self.assertEqual(sync.load_api_secret(self.args), 'synthetic-prompt-secret')
            prompt.assert_called_once()
            self.assertFalse(self.path.exists())

    def test_group_or_other_permissions_are_rejected(self):
        self.write_secret()
        for mode in (0o640, 0o604, 0o666):
            with self.subTest(mode=oct(mode)):
                self.path.chmod(mode)
                with self.assertRaisesRegex(RuntimeError, '^credential_file_requires_owner_only_permissions$'):
                    sync.read_credential_file(self.path)

    def test_symbolic_links_and_directories_are_rejected(self):
        self.write_secret()
        link = self.path.with_name('linked.json')
        link.symlink_to(self.path)
        with self.assertRaisesRegex(RuntimeError, '^credential_file_unreadable$'):
            sync.read_credential_file(link)
        with self.assertRaisesRegex(RuntimeError, '^credential_file_requires_owner_only_permissions$'):
            sync.read_credential_file(self.path.parent)

    def test_wrong_owner_is_rejected(self):
        self.write_secret()
        info = SimpleNamespace(st_mode=self.path.stat().st_mode, st_uid=os.getuid() + 1)
        with mock.patch.object(sync.os, 'fstat', return_value=info), self.assertRaisesRegex(RuntimeError, '^credential_file_requires_owner_only_permissions$'):
            sync.read_credential_file(self.path)

    def test_invalid_payloads_return_safe_errors_without_values(self):
        for payload in ('invalid-json-synthetic-secret', '[]', '{}', '{"app_secret": null}', '{"app_secret": 5}', '{"app_secret": " "}'):
            with self.subTest(payload=payload):
                self.path.write_text(payload)
                self.path.chmod(0o600)
                with self.assertRaises(RuntimeError) as error:
                    sync.read_credential_file(self.path)
                self.assertIn(str(error.exception), ('invalid_credential_file', 'credential_file_missing_app_secret'))

    def test_oversized_file_and_missing_explicit_file_do_not_fall_back(self):
        self.write_secret('x' * 16385)
        with self.assertRaisesRegex(RuntimeError, '^credential_file_too_large$'):
            sync.read_credential_file(self.path)
        self.args.credentials_file = str(self.root / 'missing.json')
        with mock.patch.dict(sync.os.environ, {'API_APP_SECRET': 'synthetic-environment-secret'}), self.assertRaisesRegex(RuntimeError, '^credential_file_unreadable$'):
            sync.load_api_secret(self.args)


class StateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = sync.Store(self.root)
        self.run, _ = self.store.create_or_resume_run('2026-11-02', '2026-11-01', {})
        self.task = self.store.next_task(self.run)

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def ingest(self, records, cursor=None, task=None):
        task = task or self.store.task(self.task['task_id'])
        payload = page(records, cursor)
        raw = sync.save_page(self.root, task, payload)
        self.store.ingest_page(task, payload, raw)
        return task, payload, raw

    def resource(self, rid='A', kind='PHOTO'):
        return dict(self.store.db.execute('SELECT * FROM resources WHERE resource_id=? AND resource_type=?', (rid, kind)).fetchone())

    def receipt(self, row, body=b'complete synthetic binary'):
        path = self.root / 'raw/objects/test.bin'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        return {'resource_type': row['resource_type'], 'resource_id': row['resource_id'],
                'file_path': str(path.relative_to(self.root)), 'sha256': sync.sha256_file(path),
                'byte_size': path.stat().st_size, 'file_mtime_ns': path.stat().st_mtime_ns,
                'content_type': 'image/jpeg', 'width': 100, 'height': 80, 'media': {}, 'completed_at': sync.now()}

    def jpeg_bytes(self):
        from PIL import Image

        with io.BytesIO() as buffer:
            Image.new('RGB', (100, 80), (21, 67, 127)).save(buffer, 'JPEG')
            return buffer.getvalue()

    def test_cross_page_species_merge_does_not_create_second_download(self):
        self.ingest([record(species='s1')], 'cursor-2')
        claimed = self.store.claim(('PHOTO',), 'worker-1')
        self.assertIsNotNone(claimed)
        self.ingest([record(species='s2')])
        self.assertIsNone(self.store.claim(('PHOTO',), 'worker-2'))
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM resources').fetchone()[0], 1)
        self.store.export_annotations()
        row = self.resource()
        merged = json.loads((self.root / row['annotation_path']).read_text())
        self.assertEqual({a['speciesId'] for a in merged['annotations']}, {'s1', 's2'})
        self.assertFalse(merged['collection']['trainingExported'])

    def test_identical_page_replay_is_idempotent_including_checkpoint(self):
        task, payload, raw = self.ingest([record()], 'cursor-2')
        self.assertEqual(self.store.ingest_page(task, payload, raw), 0)
        saved = self.store.task(task['task_id'])
        self.assertEqual(saved['page_number'], 1)
        self.assertEqual(saved['records_seen'], 1)
        self.assertEqual(saved['cursor'], 'cursor-2')

    def test_done_file_survives_new_species_and_changed_download_url(self):
        self.ingest([record()], 'c2')
        row = self.store.claim(('PHOTO',), 'worker')
        self.store.completed(row, self.receipt(row))
        self.ingest([record(species='s2', url='https://resource.pbiomon.cn/test.jpg?token=new')])
        self.assertEqual(self.resource()['status'], 'done')
        self.assertIsNone(self.store.claim(('PHOTO',), 'another'))
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM annotations').fetchone()[0], 2)

    def test_concurrent_claims_have_single_winner(self):
        self.ingest([record()])
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            claims = list(pool.map(lambda n: self.store.claim(('PHOTO',), str(n)), range(24)))
        self.assertEqual(sum(x is not None for x in claims), 1)
        self.assertEqual(self.resource()['attempts'], 1)

    def test_bad_record_rolls_back_all_rows_and_cursor(self):
        invalid = record('B')
        invalid['finalIdentification']['boxCount'] = 99
        with self.assertRaises(RuntimeError):
            self.ingest([record(), invalid], 'must-not-commit')
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM resources').fetchone()[0], 0)
        saved = self.store.task(self.task['task_id'])
        self.assertIsNone(saved['cursor'])
        self.assertEqual(saved['page_number'], 0)

    def test_out_of_range_server_date_does_not_advance_checkpoint(self):
        data = record()
        data['finalIdentification']['identifiedAt'] = '2024-01-01 00:00:00'
        with self.assertRaises(RuntimeError):
            self.ingest([data])
        self.assertEqual(self.store.task(self.task['task_id'])['page_number'], 0)

    def test_annotation_change_retains_observed_versions(self):
        self.ingest([record()], 'c2')
        self.store.export_annotations()
        original = record()
        original['finalIdentification']['boxes'][0]['left'] = 11
        self.ingest([original])
        self.store.export_annotations()
        current = self.root / self.resource()['annotation_path']
        versions = [x for x in current.parent.glob('*.json') if x.name != 'current.json']
        self.assertEqual(len(versions), 2)
        self.assertEqual(json.loads(current.read_text())['annotations'][0]['finalIdentification']['boxes'][0]['left'], 11)

    def test_default_download_keeps_all_annotation_attributes_and_unknown_fields(self):
        records = [record(kind=kind) for kind in ('PHOTO', 'VIDEO')]
        for value in records:
            populated = dict(value['finalIdentification']['attributes'][0], gender='雌性', age='成体', generalBehavior='觅食')
            value['finalIdentification']['attributes'] = [populated, populated.copy(), value['finalIdentification']['attributes'][0]]
            value['finalIdentification']['futureField'] = {'nested': [None, 'unchanged']}
            value['ai']['futureField'] = True
        self.ingest(records)
        self.store.export_annotations()
        for value in records:
            with self.subTest(kind=value['resourceType']):
                row = self.resource(kind=value['resourceType'])
                self.assertEqual(row['status'], 'pending')
                saved = json.loads((self.root / row['annotation_path']).read_text())['annotations'][0]
                self.assertEqual(saved['finalIdentification'], value['finalIdentification'])
                self.assertEqual(saved['ai'], value['ai'])

    def test_legacy_done_media_gets_new_attributes_without_file_or_receipt_changes(self):
        legacy = [record(kind=kind) for kind in ('PHOTO', 'VIDEO')]
        for value in legacy:
            del value['finalIdentification']['attributes']
        self.ingest(legacy, 'next-page')
        for kind in ('PHOTO', 'VIDEO'):
            row = self.store.claim((kind,), 'seed')
            receipt = self.receipt(row)
            self.store.completed(row, receipt)
            sync.atomic_json(self.root / 'raw/receipts' / (kind + '.json'), receipt)
        self.store.export_annotations()
        before = {kind: self.resource(kind=kind) for kind in ('PHOTO', 'VIDEO')}
        original_files = {str(path): (path.read_bytes(), path.stat().st_mtime_ns)
                          for base in ('raw/objects', 'raw/receipts') for path in (self.root / base).rglob('*') if path.is_file()}
        self.store.close()
        self.store = sync.Store(self.root, annotations_only=True)
        updated = [record(kind=kind) for kind in ('PHOTO', 'VIDEO')]
        for value in updated:
            value['finalIdentification']['attributes'][0].update(gender='雄性', age='幼体')
            value['downloadUrl'] = 'https://resource.pbiomon.cn/new-link'
        self.ingest(updated)
        self.store.export_annotations()
        for value in updated:
            kind = value['resourceType']
            after = self.resource(kind=kind)
            for field in ('status', 'file_path', 'sha256', 'byte_size', 'file_mtime_ns', 'completed_at'):
                self.assertEqual(after[field], before[kind][field])
            current = self.root / after['annotation_path']
            self.assertEqual(json.loads(current.read_text())['annotations'][0]['finalIdentification'], value['finalIdentification'])
            versions = [path for path in current.parent.glob('*.json') if path.name != 'current.json']
            self.assertTrue(any('attributes' not in json.loads(path.read_text())['annotations'][0]['finalIdentification'] for path in versions))
        for name, (content, mtime) in original_files.items():
            self.assertEqual(Path(name).read_bytes(), content)
            self.assertEqual(Path(name).stat().st_mtime_ns, mtime)

    def test_full_download_and_backfill_produce_the_same_bundles_and_paths(self):
        records = [record(species='s1'), record(species='s2'), record(kind='VIDEO')]
        for index, value in enumerate(records):
            populated = dict(value['finalIdentification']['attributes'][0],
                             gender='雌性' if index != 1 else '雄性', age='成体')
            value['finalIdentification']['attributes'] = [populated, populated.copy(),
                                                         value['finalIdentification']['attributes'][0]]
        identities = {(value['resourceType'], value['resourceId']) for value in records}
        snapshots = {}
        for mode in ('full', 'backfill'):
            root = self.root / mode
            store = sync.Store(root)
            try:
                run_id, _ = store.create_or_resume_run('2026-11-02', '2026-11-01', {})
                task = store.next_task(run_id)
                initial = copy.deepcopy(records)
                if mode == 'backfill':
                    for value in initial:
                        del value['finalIdentification']['attributes']
                payload = page(initial)
                store.ingest_page(task, payload, sync.save_page(root, task, payload))
                for kind, _ in sorted(identities):
                    row = store.claim((kind,), 'synthetic-download')
                    content = (kind + ' synthetic media').encode()
                    sha = sync.hashlib.sha256(content).hexdigest()
                    path = Path('raw/objects') / sha[:2] / (sha + '.bin')
                    sync.atomic_bytes(root / path, content)
                    store.completed(row, {'file_path': str(path), 'sha256': sha,
                                          'byte_size': len(content), 'content_type': 'application/octet-stream',
                                          'width': 100, 'height': 80, 'media': {},
                                          'file_mtime_ns': (root / path).stat().st_mtime_ns,
                                          'completed_at': sync.now()})
                store.export_annotations()
                if mode == 'backfill':
                    with store.transaction() as db:
                        db.execute("UPDATE runs SET status='complete' WHERE run_id=?", (run_id,))
                    store.close()
                    store = sync.Store(root, annotations_only=True)
                    run_id, _ = store.create_or_resume_run('2026-11-02', '2026-11-01', {'annotations_only': True}, new_scan=True)
                    task = store.next_task(run_id)
                    payload = page(records)
                    store.ingest_page(task, payload, sync.save_page(root, task, payload))
                    store.export_annotations()
                snapshots[mode] = {}
                for kind, rid in identities:
                    row = store.db.execute('SELECT annotation_path FROM resources WHERE resource_type=? AND resource_id=?', (kind, rid)).fetchone()
                    bundle = json.loads((root / row['annotation_path']).read_text())
                    self.assertEqual(bundle['file']['status'], 'done')
                    provenance = bundle.pop('provenance')
                    for source in provenance:
                        self.assertTrue((root / source['sourcePage']).is_file())
                    snapshots[mode][(kind, rid)] = {
                        'annotation_path': row['annotation_path'],
                        'bundle': bundle,
                        'annotation_hashes': [(source['speciesId'], source['annotationHash']) for source in provenance],
                        'provenance_keys': [sorted(source) for source in provenance],
                    }
            finally:
                store.close()
        self.assertEqual(snapshots['full'], snapshots['backfill'])

    def test_annotations_only_preserves_every_media_state_even_when_url_changes(self):
        states = ['done', 'pending', 'retry', 'downloading', 'failed', 'unavailable',
                  'refresh_required', 'no_url', 'not_requested', 'blocked_url', 'blocked_transport']
        self.ingest([record(rid=state) for state in states], 'next-page')
        with self.store.transaction() as db:
            for state in states:
                db.execute('UPDATE resources SET status=?,attempts=3,retry_after=123,owner=?,last_error=? WHERE resource_id=?',
                           (state, 'prior-owner', 'prior-error', state))
        fields = ('status', 'attempts', 'retry_after', 'owner', 'last_error')
        before = {state: tuple(self.resource(rid=state)[key] for key in fields) for state in states}
        self.store.close()
        self.store = sync.Store(self.root, annotations_only=True)
        self.ingest([record(rid=state, url='https://resource.pbiomon.cn/refreshed') for state in states] + [record(rid='new')])
        for state in states:
            self.assertEqual(tuple(self.resource(rid=state)[key] for key in fields), before[state])
        self.assertEqual(self.resource(rid='new')['status'], 'not_requested')
        self.assertIsNone(self.store.claim(('PHOTO', 'VIDEO'), 'must-not-download'))

    def test_resume_cannot_silently_switch_between_media_and_annotation_only(self):
        with self.assertRaisesRegex(RuntimeError, 'unfinished_run_has_different_media_mode'):
            self.store.create_or_resume_run('2026-11-02', '2026-11-01', {'annotations_only': True})
        with self.store.transaction() as db:
            db.execute('UPDATE runs SET config_json=? WHERE run_id=?', (sync.canonical({'annotations_only': True}), self.run))
        with self.assertRaisesRegex(RuntimeError, 'unfinished_run_has_different_media_mode'):
            self.store.create_or_resume_run('2026-11-02', '2026-11-01', {})
        run_id, resumed = self.store.create_or_resume_run('2026-11-02', '2026-11-01', {'annotations_only': True})
        self.assertTrue(resumed)
        self.assertEqual(run_id, self.run)

    def test_crash_after_receipt_recovers_without_network(self):
        self.ingest([record()])
        row = self.store.claim(('PHOTO',), 'old-worker')
        downloader = sync.Downloader(self.store, '10.249.0.110', 1, threading.Event(), lambda *a, **k: None)
        receipt = self.receipt(row, self.jpeg_bytes())
        sync.atomic_json(downloader.receipt_path(row), receipt)
        self.assertEqual(self.store.recover_claims(), 1)
        claimed = self.store.claim(('PHOTO',), 'new-worker')
        recovered, reused = downloader.download(claimed)
        self.assertTrue(reused)
        self.assertEqual(recovered['sha256'], receipt['sha256'])
        self.assertEqual(self.resource()['status'], 'done')

    def test_truncated_legacy_photo_receipt_is_rejected_during_recovery(self):
        self.ingest([record()])
        row = self.store.claim(('PHOTO',), 'worker')
        downloader = sync.Downloader(self.store, '10.249.0.110', 1, threading.Event(), lambda *a, **k: None)
        receipt = self.receipt(row, self.jpeg_bytes()[:-20])
        receipt_path = downloader.receipt_path(row)
        sync.atomic_json(receipt_path, receipt)
        with mock.patch.object(sync.subprocess, 'Popen') as network, self.assertRaises(sync.DownloadError) as caught:
            downloader.download(row)
        network.assert_not_called()
        self.assertEqual(caught.exception.code, 'invalid_image')
        self.assertTrue(caught.exception.permanent)
        self.assertEqual(self.resource()['status'], 'downloading')
        self.assertEqual(json.loads(receipt_path.read_text()), receipt)

    def test_deleted_local_file_is_requeued_on_restart(self):
        self.ingest([record()])
        row = self.store.claim(('PHOTO',), 'worker')
        receipt = self.receipt(row)
        self.store.completed(row, receipt)
        (self.root / receipt['file_path']).unlink()
        self.assertEqual(self.store.reconcile_completed(), 1)
        self.assertEqual(self.resource()['status'], 'retry')

    def test_same_size_file_with_changed_mtime_is_rehashed(self):
        self.ingest([record()])
        row = self.store.claim(('PHOTO',), 'worker')
        receipt = self.receipt(row)
        self.store.completed(row, receipt)
        target = self.root / receipt['file_path']
        target.write_bytes(b'x' * receipt['byte_size'])
        # Linux may coalesce two immediate writes into the same timestamp tick.
        # Exercise the documented mtime-triggered restart check deterministically.
        os.utime(target, ns=(receipt['file_mtime_ns'], receipt['file_mtime_ns'] + 1_000_000_000))
        self.assertEqual(self.store.reconcile_completed(), 1)

    def test_video_has_independent_identity_and_keeps_frame_fields(self):
        self.ingest([record(kind='PHOTO'), record(kind='VIDEO')])
        self.assertIsNotNone(self.store.claim(('PHOTO',), 'image-worker'))
        video = self.store.claim(('VIDEO',), 'video-worker')
        self.assertIsNotNone(video)
        self.store.export_annotations()
        data = json.loads((self.root / self.resource(kind='VIDEO')['annotation_path']).read_text())
        box = data['annotations'][0]['finalIdentification']['boxes'][0]
        self.assertEqual((box['frameId'], box['tsMs']), (1, 40))

    def test_curl_is_private_only_and_url_never_in_argv(self):
        self.ingest([record()])
        row = self.resource()
        downloader = sync.Downloader(self.store, '10.249.0.110', 1, threading.Event(), lambda *a, **k: None)
        command, config = downloader.command(row, self.root / 'temp')
        self.assertIn('resource.pbiomon.cn:443:10.249.0.110', command)
        self.assertEqual(command[command.index('--noproxy') + 1], '*')
        self.assertNotIn('--location', command)
        self.assertNotIn('--insecure', command)
        self.assertNotIn('-k', command)
        self.assertIn('--globoff', command)
        self.assertIn('--path-as-is', command)
        self.assertNotIn('do-not-log', ' '.join(command))
        self.assertIn('do-not-log', config)

    def test_other_download_domains_are_blocked_not_public_fallback(self):
        self.ingest([record(url='https://other.example.invalid/image.jpg')])
        downloader = sync.Downloader(self.store, '10.249.0.110', 1, threading.Event(), lambda *a, **k: None)
        with self.assertRaises(sync.DownloadError):
            downloader.command(self.resource(), self.root / 'temp')

    def test_summary_contains_no_download_url_or_access_token(self):
        self.ingest([record()])
        summary = json.dumps(self.store.summary())
        self.assertNotIn('do-not-log', summary)
        self.assertNotIn('downloadUrl', summary)
        self.assertEqual(self.store.summary()['yolo_training_exports'], 0)

    def test_live_catalog_never_removes_unseen_prior_species(self):
        self.ingest([record(species='s1'), record(species='s2')], 'c2')
        self.ingest([record(species='s1')])
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM annotations').fetchone()[0], 2)

    def test_reopen_database_preserves_completed_file(self):
        self.ingest([record()])
        row = self.store.claim(('PHOTO',), 'worker')
        self.store.completed(row, self.receipt(row))
        self.store.close()
        self.store = sync.Store(self.root)
        self.assertEqual(self.store.reconcile_completed(), 0)
        self.assertIsNone(self.store.claim(('PHOTO', 'VIDEO'), 'new-process'))

    def test_unfinished_catalog_cannot_advance_watermark(self):
        with self.assertRaises(RuntimeError):
            self.store.finish_catalog(self.run)
        self.assertNotIn('catalog_end_date', self.store.summary()['coverage'])

    def test_bounded_sample_does_not_establish_history_watermark(self):
        self.ingest([record()])
        self.assertEqual(self.store.finish_catalog(self.run), 'catalog_complete')
        self.assertNotIn('catalog_end_date', self.store.summary()['coverage'])

    def test_completed_history_advances_to_query_cutoff_not_finish_date(self):
        with self.store.transaction() as db:
            db.execute("UPDATE runs SET status='complete' WHERE run_id=?", (self.run,))
        historical, _ = self.store.create_or_resume_run('2026-11-01', None, {})
        with self.store.transaction() as db:
            db.execute("UPDATE tasks SET status='complete' WHERE run_id=?", (historical,))
        self.store.finish_catalog(historical)
        self.assertEqual(self.store.summary()['coverage']['catalog_end_date'], '2026-11-01')

    def test_resume_keeps_checkpoint_and_clears_paused_finish_time(self):
        self.ingest([record()], 'resume-cursor')
        with self.store.transaction() as db:
            db.execute("UPDATE runs SET status='paused',finished_at=? WHERE run_id=?", (sync.now(),self.run))
        run,resumed=self.store.create_or_resume_run('2026-11-02','2026-11-01',{})
        self.assertTrue(resumed)
        self.assertEqual(run,self.run)
        self.assertEqual(self.store.task(self.task['task_id'])['cursor'],'resume-cursor')
        self.assertIsNone(self.store.summary()['run']['finished_at'])

    def test_404_is_held_after_first_attempt_without_losing_annotations(self):
        self.ingest([record()], 'next')
        row = self.store.claim(('PHOTO',), 'worker')
        self.assertEqual(self.store.failed(row, 'resource_http_404'), 'unavailable')
        self.assertEqual(self.resource()['attempts'], 1)
        self.assertEqual(self.resource()['retry_after'], 0)
        self.assertIsNone(self.store.claim(('PHOTO',), 'another'))
        self.ingest([record(species='s2')])
        self.assertEqual(self.resource()['status'], 'unavailable')
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM annotations').fetchone()[0], 2)
        self.assertEqual(self.store.held_count(), 1)
        self.assertEqual(self.store.summary()['failures'][0]['error'], 'resource_http_404')

    def test_changed_url_releases_held_404_for_one_new_attempt(self):
        self.ingest([record()], 'next')
        row = self.store.claim(('PHOTO',), 'worker')
        self.store.failed(row, 'resource_http_404')
        self.ingest([record(url='https://resource.pbiomon.cn/repaired.jpg')])
        self.assertEqual(self.resource()['status'], 'pending')
        self.assertEqual(self.resource()['attempts'], 0)
        self.assertEqual(self.store.claim(('PHOTO',), 'worker')['attempts'], 1)

    def test_old_inflight_url_failure_does_not_block_refreshed_url(self):
        self.ingest([record()], 'next')
        old = self.store.claim(('PHOTO',), 'worker')
        self.ingest([record(url='https://resource.pbiomon.cn/new-link.jpg')])
        self.assertEqual(self.store.failed(old, 'resource_http_404'), 'pending')
        self.assertEqual(self.resource()['attempts'], 0)

    def test_generic_retry_flag_does_not_reactivate_held_missing_urls(self):
        self.ingest([record()])
        row = self.store.claim(('PHOTO',), 'worker')
        self.store.failed(row, 'resource_http_404')
        self.assertEqual(self.store.retry_failed(), 0)
        self.assertEqual(self.resource()['status'], 'unavailable')
        self.assertEqual(self.store.recheck_unavailable(), 1)
        self.assertIsNotNone(self.store.claim(('PHOTO',), 'explicit-recheck'))

    def test_legacy_hot_retry_queue_is_migrated_without_touching_transients(self):
        self.ingest([record('A'),record('B'),record('C')])
        with self.store.transaction() as db:
            db.execute("UPDATE resources SET status='retry',attempts=2,last_error=? WHERE resource_id=?", ('resource_http_404','A'))
            db.execute("UPDATE resources SET status='failed',attempts=5,last_error=? WHERE resource_id=?", ('resource_http_410','B'))
            db.execute("UPDATE resources SET status='retry',attempts=1,last_error=? WHERE resource_id=?", ('resource_http_503','C'))
        self.assertEqual(self.store.settle_held_failures()['unavailable'], 2)
        self.assertEqual(self.resource('A')['status'], 'unavailable')
        self.assertEqual(self.resource('B')['status'], 'unavailable')
        self.assertEqual(self.resource('C')['status'], 'retry')
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM annotations').fetchone()[0], 3)

    def test_fresh_work_has_priority_but_due_retries_do_not_starve(self):
        self.ingest([record('0-retry')]+[record('F{:02d}'.format(i)) for i in range(10)])
        with self.store.transaction() as db:
            db.execute("UPDATE resources SET status='retry',retry_after=0 WHERE resource_id=?", ('0-retry',))
        first = [self.store.claim(('PHOTO',), str(i)) for i in range(9)]
        self.assertTrue(all(row['resource_id'].startswith('F') for row in first))
        self.assertEqual(self.store.claim(('PHOTO',), 'retry-slot')['resource_id'], '0-retry')

    def test_resource_auth_failures_wait_for_refresh_instead_of_hot_retry(self):
        self.ingest([record()])
        row = self.store.claim(('PHOTO',), 'worker')
        self.assertEqual(self.store.failed(row, 'resource_http_403'), 'refresh_required')
        self.assertIsNone(self.store.claim(('PHOTO',), 'worker'))

    def fake_curl(self, status, peer='10.249.0.110', retry_after=None, body=b'synthetic transport body'):
        def start(command, **kwargs):
            output=Path(command[command.index('--output')+1])
            output.write_bytes(body if status=='200' else b'')
            headers='HTTP/1.1 '+status+' Test\r\n'
            if retry_after:
                headers+='Retry-After: '+retry_after+'\r\n'
            Path(command[command.index('--dump-header')+1]).write_text(headers+'\r\n')
            process=mock.Mock()
            process.returncode=0 if status=='200' else 22
            process.communicate.return_value=('\t'.join([status,peer,str(len(body) if status=='200' else 0),'image/jpeg','0']),'')
            return process
        return start

    def test_resource_429_preserves_retry_after_from_real_header_parsing(self):
        self.ingest([record()])
        row=self.store.claim(('PHOTO',),'worker')
        downloader=sync.Downloader(self.store,'10.249.0.110',1,threading.Event(),lambda *a,**k:None)
        with mock.patch.object(sync.subprocess,'Popen',side_effect=self.fake_curl('429',retry_after='120')):
            with self.assertRaises(sync.DownloadError) as caught:
                downloader.download(row)
        self.assertEqual(caught.exception.code,'resource_http_429')
        self.assertEqual(caught.exception.retry_after,120)
        self.store.failed(row,caught.exception.code,server_delay=caught.exception.retry_after)
        self.assertGreaterEqual(self.resource()['retry_after'],sync.time.time()+119)

    def test_failed_http_response_cannot_hide_an_unexpected_public_peer(self):
        self.ingest([record()])
        row=self.store.claim(('PHOTO',),'worker')
        downloader=sync.Downloader(self.store,'10.249.0.110',1,threading.Event(),lambda *a,**k:None)
        with mock.patch.object(sync.subprocess,'Popen',side_effect=self.fake_curl('404',peer='36.110.25.123')):
            with self.assertRaises(sync.DownloadError) as caught:
                downloader.download(row)
        self.assertEqual(caught.exception.code,'private_route_or_tls_mismatch')

    def test_new_receipt_preserves_source_link_and_metadata_hash_without_url(self):
        self.ingest([record()])
        row=self.store.claim(('PHOTO',),'worker')
        downloader=sync.Downloader(self.store,'10.249.0.110',1,threading.Event(),lambda *a,**k:None)
        with mock.patch.object(sync.subprocess, 'Popen', side_effect=self.fake_curl('200', body=self.jpeg_bytes())):
            receipt, reused = downloader.download(row)
        self.assertFalse(reused)
        self.assertTrue(receipt['media']['pixels_decoded'])
        self.assertEqual(receipt['source_url_sha256'],sync.hashlib.sha256(row['download_url'].encode()).hexdigest())
        self.assertEqual(receipt['source_resource_metadata_sha256'],sync.digest(json.loads(row['metadata_json'])))
        self.assertNotIn('do-not-log',json.dumps(receipt))
        self.assertEqual(self.resource()['status'],'done')

    def test_download_rejects_truncated_jpeg_even_when_verify_passes(self):
        from PIL import Image

        truncated = self.jpeg_bytes()[:-20]
        with Image.open(io.BytesIO(truncated)) as image:
            image.verify()
        self.ingest([record()])
        row = self.store.claim(('PHOTO',), 'worker')
        downloader = sync.Downloader(self.store, '10.249.0.110', 1, threading.Event(), lambda *a, **k: None)
        with mock.patch.object(sync.subprocess, 'Popen', side_effect=self.fake_curl('200', body=truncated)):
            with self.assertRaises(sync.DownloadError) as caught:
                downloader.download(row)
        self.assertEqual(caught.exception.code, 'invalid_image')
        self.assertTrue(caught.exception.permanent)
        self.assertFalse(downloader.receipt_path(row).exists())
        self.assertEqual(self.resource()['status'], 'downloading')


class RetryPolicyTests(unittest.TestCase):
    def test_transient_backoff_is_bounded_and_server_delay_is_honored(self):
        with mock.patch.object(sync.random, 'uniform', return_value=0):
            self.assertEqual(sync.retry_policy('resource_http_503', 1), ('retry',30))
            self.assertEqual(sync.retry_policy('curl_exit_28', 2), ('retry',60))
            self.assertEqual(sync.retry_policy('resource_http_429', 1), ('retry',65))
            self.assertEqual(sync.retry_policy('resource_http_503', 1, server_delay=600), ('retry',600))
            self.assertEqual(sync.retry_policy('curl_exit_28', 5), ('failed',0))

    def test_status_specific_failures_are_not_implicitly_retried(self):
        for code,state in [('resource_http_404','unavailable'),('resource_http_410','unavailable'),('resource_http_401','refresh_required'),('resource_http_403','refresh_required'),('resource_http_400','failed'),('curl_exit_3','blocked_url'),('curl_exit_60','blocked_transport')]:
            with self.subTest(code=code):
                self.assertEqual(sync.retry_policy(code,1),(state,0))

    def test_retry_after_accepts_seconds_and_http_date(self):
        self.assertEqual(sync.retry_after_seconds('120'),120)
        self.assertEqual(sync.retry_after_seconds('Thu, 01 Jan 1970 00:02:00 GMT', reference_time=0),120)
        self.assertIsNone(sync.retry_after_seconds('not-a-date'))
        self.assertIsNone(sync.retry_after_seconds('-1'))


class AnnotationOnlyRunnerTests(unittest.TestCase):
    def test_annotations_only_cli_needs_no_media_dependencies(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(mock.patch.object(sync.sys, 'argv', [
                'pbiomon_sync.py', 'run', '--root', directory, '--mode', 'history',
                '--start-date', '2026-11-01', '--end-date', '2026-11-01', '--annotations-only']))
            stack.enter_context(mock.patch.dict(sync.os.environ, {'API_APP_SECRET': 'synthetic-secret'}))
            stack.enter_context(mock.patch.object(sync.Api, 'query', return_value=page([record(), record(kind='VIDEO')])))
            stack.enter_context(mock.patch.object(sync.shutil, 'which', side_effect=AssertionError('media dependency checked')))
            stack.enter_context(mock.patch.object(sync, 'Downloader', side_effect=AssertionError('media downloader constructed')))
            stack.enter_context(mock.patch.object(sync.signal, 'signal'))
            self.assertEqual(sync.main(), 0)
            status = json.loads((Path(directory) / 'reports/status.json').read_text())
            self.assertTrue(status['annotations_only'])
            self.assertEqual(status['run']['status'], 'complete')
            self.assertEqual(status['annotation_records'], 2)
            self.assertEqual(status['resources'], [
                {'type': 'PHOTO', 'status': 'not_requested', 'count': 1, 'bytes': 0},
                {'type': 'VIDEO', 'status': 'not_requested', 'count': 1, 'bytes': 0}])

    def test_refresh_finishes_with_old_media_backlog_and_never_starts_media_work(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            store = sync.Store(root)
            try:
                run_id, _ = store.create_or_resume_run('2026-11-01', '2026-11-01', {})
                task = store.next_task(run_id)
                old = [record(rid=state, kind='VIDEO') for state in ('pending', 'retry', 'downloading', 'unavailable', 'done')]
                payload = page(old)
                store.ingest_page(task, payload, sync.save_page(root, task, payload))
                with store.transaction() as db:
                    for value in old:
                        db.execute('UPDATE resources SET status=? WHERE resource_id=?', (value['resourceId'], value['resourceId']))
                    db.execute("UPDATE runs SET status='complete' WHERE run_id=?", (run_id,))
            finally:
                store.close()
            args = SimpleNamespace(root=directory, include=['PHOTO', 'VIDEO'], annotations_only=True,
                                   api_base='https://example.invalid', app_id='synthetic', api_interval=6.5,
                                   private_ip='10.249.0.110', reserve_gib=100, workers=4,
                                   start_date='2026-11-01', end_date='2026-11-01', new_scan=True,
                                   overlap_days=7, retry_failed=False, recheck_unavailable=False,
                                   split_pages=1000, report_interval=30, max_downloads=0, max_seconds=5)
            updated = [record(rid=value['resourceId'], kind='VIDEO', url='https://resource.pbiomon.cn/refreshed') for value in old]
            for value in updated:
                value['finalIdentification']['attributes'][0].update(gender='雌性', age='成体')
            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(sync, 'Downloader', side_effect=AssertionError('media downloader constructed')))
                for method in ('recover_claims', 'settle_held_failures', 'reconcile_completed', 'retry_failed', 'recheck_unavailable', 'claim'):
                    stack.enter_context(mock.patch.object(sync.Store, method, side_effect=AssertionError('media queue touched')))
                query = stack.enter_context(mock.patch.object(sync.Api, 'query', side_effect=[page(updated[:2], 'next'), page(updated[2:] + [record(rid='new')])]))
                worker = stack.enter_context(mock.patch.object(sync.Runner, 'worker'))
                runner = sync.Runner(args, 'synthetic-secret')
                try:
                    self.assertEqual(runner.run(), 0)
                    summary = runner.store.summary(runner.run_id)
                    self.assertEqual(summary['run']['status'], 'complete')
                    self.assertEqual(summary['annotation_files_pending'], 0)
                    self.assertEqual(query.call_count, 2)
                    self.assertEqual(query.call_args_list[1].args[0]['cursor'], 'next')
                    worker.assert_not_called()
                    for value in old:
                        row = runner.store.db.execute('SELECT * FROM resources WHERE resource_id=?', (value['resourceId'],)).fetchone()
                        self.assertEqual(row['status'], value['resourceId'])
                        saved = json.loads((root / row['annotation_path']).read_text())
                        self.assertEqual(saved['annotations'][0]['finalIdentification']['attributes'][0]['gender'], '雌性')
                    status = json.loads((root / 'reports/status.json').read_text())
                    self.assertTrue(status['annotations_only'])
                    self.assertEqual(status['download_workers'], 0)
                    self.assertEqual(status['completed_downloads_this_process'], 0)
                    self.assertFalse(status['disk_downloads_paused'])
                finally:
                    runner.store.close()

    def test_conflicting_download_options_are_rejected_before_secret_prompt(self):
        for option in ('--retry-failed', '--recheck-unavailable', '--max-downloads=1'):
            with self.subTest(option=option), mock.patch.object(sync.sys, 'argv', ['pbiomon_sync.py', 'run', '--annotations-only', option]), \
                    mock.patch.object(sync.getpass, 'getpass') as prompt, contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(sync.main(), 1)
                prompt.assert_not_called()


class AssociationAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec=importlib.util.spec_from_file_location('pbiomon_audit',MODULE.with_name('pbiomon_audit.py'))
        cls.audit=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.audit)

    def setUp(self):
        self.annotation=self.audit.normalized_annotation(record())
        self.resource={'resource_type':'PHOTO','resource_id':'A','sha256':'hash-A','file_path':'raw/objects/hash-A.jpg'}
        self.annotations=[{'species_id':'s1','annotation_hash':sync.digest(self.annotation)}]
        self.bundle={'resource':{'resourceType':'PHOTO','resourceId':'A'},'file':{'status':'done','sha256':'hash-A','path':'raw/objects/hash-A.jpg'},'annotations':[self.annotation]}

    def test_correct_source_and_asset_mapping_passes(self):
        self.assertTrue(self.audit.bundle_matches(self.bundle,self.resource,self.annotations))

    def test_swapped_image_identity_or_object_is_detected(self):
        changed=copy.deepcopy(self.bundle)
        changed['resource']['resourceId']='B'
        self.assertFalse(self.audit.bundle_matches(changed,self.resource,self.annotations))
        changed=copy.deepcopy(self.bundle)
        changed['file']['sha256']='hash-B'
        self.assertFalse(self.audit.bundle_matches(changed,self.resource,self.annotations))

    def test_missing_duplicate_or_changed_species_annotation_is_detected(self):
        for entries in [[],[self.annotation,self.annotation]]:
            changed=copy.deepcopy(self.bundle)
            changed['annotations']=entries
            self.assertFalse(self.audit.bundle_matches(changed,self.resource,self.annotations))
        changed=copy.deepcopy(self.bundle)
        changed['annotations'][0]['finalIdentification']['boxes'][0]['left']=99
        self.assertFalse(self.audit.bundle_matches(changed,self.resource,self.annotations))

    def test_receipt_source_hash_must_belong_to_same_observed_record_pair(self):
        pairs={('url-A','metadata-A'),('url-B','metadata-B')}
        self.assertTrue(self.audit.receipt_source_matches({'source_url_sha256':'url-A','source_resource_metadata_sha256':'metadata-A'},pairs))
        self.assertFalse(self.audit.receipt_source_matches({'source_url_sha256':'url-A','source_resource_metadata_sha256':'metadata-B'},pairs))
        self.assertFalse(self.audit.receipt_source_matches({'source_url_sha256':'other-resource-url'},pairs))

    def test_legacy_receipt_is_reported_as_unproven_not_falsely_verified(self):
        self.assertIsNone(self.audit.receipt_source_matches({'sha256':'local-hash'},set()))

    def test_source_pair_is_stable_across_species_but_changes_with_asset_url(self):
        first=record(species='s1')
        second=record(species='s2')
        self.assertEqual(self.audit.source_provenance_pair(first),self.audit.source_provenance_pair(second))
        second['downloadUrl']='https://resource.pbiomon.cn/other.jpg'
        self.assertNotEqual(self.audit.source_provenance_pair(first),self.audit.source_provenance_pair(second))


class RangeTests(unittest.TestCase):
    def test_history_covers_all_dates_without_assuming_oldest_year(self):
        ranges = sync.monthly_ranges('2026-11-02')
        ascending = list(reversed(ranges))
        self.assertIsNone(ascending[0][0])
        self.assertEqual(ascending[-1][1], '2026-11-02')
        for previous, current in zip(ascending, ascending[1:]):
            self.assertEqual(sync.dt.date.fromisoformat(previous[1]) + sync.dt.timedelta(days=1), sync.dt.date.fromisoformat(current[0]))

    def test_adaptive_split_has_no_gap_or_overlap(self):
        ranges = sync.split_range('2026-10-01', '2026-10-31')
        self.assertEqual(ranges, [('2026-10-01', '2026-10-16'), ('2026-10-17', '2026-10-31')])
        self.assertIsNone(sync.split_range('2026-11-02', '2026-11-02'))

    def test_unbounded_split_preserves_old_history(self):
        ranges = sync.split_range(None, '2019-12-31', '2015-01-01')
        self.assertIsNone(ranges[0][0])
        self.assertEqual(ranges[-1][1], '2019-12-31')


if __name__ == '__main__':
    unittest.main()
