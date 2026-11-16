import copy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import yaml

from datasets.external_test_intake import physician_evidence_ready, validate_rows, verify_quarantine
from datasets.holdout import perceptual_hashes
from datasets.splits import image_hashes
from scripts.prepare_external_test_intake import analyze_source


TASKS = {'coating_color': {'classes': ['white', 'light_yellow', 'yellow']},
         'body_color': {'classes': ['light', 'regular', 'dark']},
         'fissure': {'classes': ['light', 'severe']}, 'toothmark': {'classes': ['light', 'severe']}}


class IntakeTests(unittest.TestCase):
    def test_presence_unknown_or_predictions_are_not_manual_severity_truth(self):
        row = {'sample_id': 'x', 'image_path': 'x.png', 'patient_id': '1', 'source_id': 'fixture',
               'annotation_kind': 'manual', 'coating_color': 'white', 'body_color': 'regular',
               'fissure': 'light', 'toothmark': 'severe'}
        validate_rows([row], TASKS)
        for key, value in [('fissure', 'present'), ('body_color', '-100'), ('annotation_kind', 'predicted')]:
            bad = {**row, key: value}
            with self.assertRaises(ValueError):
                validate_rows([bad], TASKS)
        with self.assertRaises(ValueError):
            validate_rows([], TASKS)

    def test_keywords_do_not_approve_a_source_and_public_metadata_is_not_raw_data(self):
        self.assertFalse(physician_evidence_ready({'annotated_by_TCM_physicians': True}))
        xml = b'<article><article-title>Fixture study</article-title><p>Three TCM physicians annotated it.</p></article>'
        self.assertEqual(len(analyze_source(xml, 'xml')['relevant_paragraphs']), 1)
        record = analyze_source(b'{"id":1,"metadata":{"access_right":"restricted"},"files":[]}', 'json')
        self.assertEqual(record['access_right'], 'restricted')
        self.assertEqual(record['files'], [])

    def fixture(self, root):
        quarantine = root / 'quarantine'
        quarantine.mkdir()
        source = root / 'primary_source.txt'
        source.write_text('Synthetic test evidence only, not a real physician credential.', encoding='utf-8')
        rng = np.random.RandomState(17)
        protected_image = Image.fromarray(rng.randint(0, 256, (32, 32, 3), dtype=np.uint8))
        protected_image.save(root / 'protected.png')
        phash, dhash = perceptual_hashes(protected_image)
        filehash, pixelhash = image_hashes(root / 'protected.png')
        protected = root / 'protected.csv'
        protected.write_text(f'sha256,pixel_sha256,phash,dhash\n{filehash},{pixelhash},{phash:016x},{dhash:016x}\n')
        (root / 'protected.json').write_text(json.dumps({'full_manifest_sha256': hashlib.sha256(protected.read_bytes()).hexdigest()}))
        (root / 'baseline.yaml').write_text(yaml.safe_dump({'tasks': TASKS}))
        rows = []
        for i in range(6):
            path = quarantine / f'{i}.png'
            Image.fromarray(rng.randint(0, 256, (32, 32, 3), dtype=np.uint8)).save(path)
            rows.append({'sample_id': str(i), 'image_path': path.name, 'patient_id': str(i), 'source_id': 'fixture',
                         'annotation_kind': 'manual', **{t: spec['classes'][i % len(spec['classes'])] for t, spec in TASKS.items()}})
        labels = quarantine / 'labels.csv'
        with labels.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        evidence = {'review_status': 'approved_for_current_four_tasks', 'annotated_by_TCM_physicians': True,
                    'all_four_are_observed_manual_targets': True, 'schema_matches_current_tasks': True,
                    'primary_source_url': 'https://example.org/synthetic-fixture',
                    'source_snapshot_path': source.name, 'source_snapshot_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                    'source_id': 'fixture', 'labels_sha256': hashlib.sha256(labels.read_bytes()).hexdigest(),
                    'task_schema': {t: s['classes'] for t, s in TASKS.items()},
                    'review_rationale': 'Synthetic unit fixture; never an actual dataset approval'}
        proof = quarantine / 'evidence.json'
        proof.write_text(json.dumps(evidence))
        config = {'quarantine_dir': 'quarantine', 'output_dir': 'audit', 'baseline_config': 'baseline.yaml',
                  'protected_manifest': 'protected.csv', 'protected_metadata': 'protected.json', 'near_hash_threshold': 6}
        return config, labels, proof

    def test_complete_fixture_creates_only_candidate_audit_not_test_adoption(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, labels, proof = self.fixture(root)
            result = verify_quarantine(config, root, labels, proof)
            self.assertEqual(result['images'], 6)
            self.assertFalse(result['test_adopted'])
            self.assertFalse(result['model_inference_performed'])
            self.assertFalse((root / 'test_manifest.csv').exists())
            self.assertEqual(result, verify_quarantine(config, root, labels, proof))

    def test_changed_label_file_or_schema_cannot_reuse_source_review(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, labels, proof = self.fixture(root)
            labels.write_text(labels.read_text().replace('white', 'yellow', 1))
            with self.assertRaises(ValueError):
                verify_quarantine(config, root, labels, proof)

    def test_exact_protected_image_and_source_evidence_change_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, labels, proof = self.fixture(root)
            (root / 'quarantine/0.png').write_bytes((root / 'protected.png').read_bytes())
            with self.assertRaises(ValueError):
                verify_quarantine(config, root, labels, proof)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, labels, proof = self.fixture(root)
            (root / 'primary_source.txt').write_text('changed')
            with self.assertRaises(ValueError):
                verify_quarantine(config, root, labels, proof)

    def test_paths_outside_quarantine_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, labels, proof = self.fixture(root)
            with self.assertRaises(ValueError):
                verify_quarantine(config, root, root / 'outside.csv', proof)


if __name__ == '__main__':
    unittest.main()
