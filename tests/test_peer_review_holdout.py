import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.peer_review_holdout import load_plan, score_locked_comparisons
from scripts.run_tonguexpert_ensemble import require, sha256


class PeerReviewHoldoutTests(unittest.TestCase):
    def test_pinned_participant_audit_and_overlap(self):
        holdout = {'rows': [
            {'participant_id': 'new-a', 'sha256': 'image-a', 'pixel_sha256': 'pixels-a'},
            {'participant_id': 'new-b', 'sha256': 'image-b', 'pixel_sha256': 'pixels-b'},
        ]}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            audit_path, plan_path = root / 'audit.json', root / 'plan.json'
            audit = {
                'reviewed': True, 'holdout_manifest_sha256': 'keep-test',
                'cross_cohort_near_duplicate_count': 0, 'prior_exposure_scope': ['training', 'development'],
                'reference_standard_provenance': 'synthetic example, two categorical labels',
                'participant_count': 2, 'image_count': 2,
                'prior_exposures': {'participant_id': ['old-a'], 'sha256': ['image-old'],
                                    'pixel_sha256': ['pixels-old']},
            }
            audit_path.write_text(json.dumps(audit), encoding='utf-8')
            plan = {'schema': 1, 'primary': 'locked_ensemble_minus_baseline', 'secondary': [],
                    'resampling_unit': 'participant', 'holdout_manifest_sha256': 'keep-test',
                    'locked_selection_sha256': 'locked', 'independence_audit': audit_path.name,
                    'independence_audit_sha256': sha256(audit_path)}
            plan_path.write_text(json.dumps(plan), encoding='utf-8')
            token = hashlib.sha256(plan_path.read_bytes()).hexdigest()
            self.assertEqual(load_plan(plan_path, token, 'keep-test', 'locked', holdout, sha256, require), plan)
            holdout['rows'][0]['participant_id'] = 'old-a'
            with self.assertRaisesRegex(ValueError, 'overlaps prior exposure'):
                load_plan(plan_path, token, 'keep-test', 'locked', holdout, sha256, require)
            with self.assertRaisesRegex(ValueError, 'plan SHA256 differs'):
                load_plan(plan_path, 'wrong', 'keep-test', 'locked', holdout, sha256, require)

    def test_fixed_predictions_with_repeated_images_and_unlabeled_task(self):
        rows = [{'participant_id': 'a', 'task': 0}, {'participant_id': 'a', 'task': -100},
                {'participant_id': 'b', 'task': 1}, {'participant_id': 'c', 'task': 0}]
        probabilities = {'task': np.asarray([
            [[.8, .2], [.6, .4], [.9, .1], [.7, .3]],
            [[.5, .5], [.7, .3], [.2, .8], [.2, .8]],
            [[.7, .3], [.05, .95], [.6, .4], [.05, .95]],
            [[.8, .2], [.8, .2], [.6, .4], [.7, .3]],
        ])}
        lock = {'members': ['convnext', 'vit', 'resnet50', 'efficient'], 'weights': [.25] * 4}
        cfg = {'baseline': 'convnext', 'bootstrap_replicates': 80, 'seed': 42}
        plan = {'secondary': ['equal3_minus_locked_ensemble', 'equal3_minus_baseline'],
                'excluded_member': 'resnet50'}
        pools, result = score_locked_comparisons(probabilities, rows, {'task': {'classes': ['a', 'b']}},
                                                cfg, lock, plan)
        self.assertEqual(result['participants'], 3)
        self.assertEqual(result['extra_images_beyond_first_per_participant'], 1)
        self.assertEqual(result['scores']['baseline']['tasks']['task']['num_targets'], 3)
        self.assertAlmostEqual(result['contrasts']['locked_ensemble_minus_baseline']
                               ['deltas']['mean']['accuracy'], 1 / 3)
        self.assertEqual(len(result['contrasts']), 3)
        np.testing.assert_allclose(pools['equal3']['task'], probabilities['task'][:, [0, 1, 3]].mean(axis=1))

