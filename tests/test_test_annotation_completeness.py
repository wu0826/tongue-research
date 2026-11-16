import unittest

from scripts.audit_test_annotation_completeness import eligible_candidate, profile


class CompletenessTests(unittest.TestCase):
    def test_unknown_is_not_implicit_negative_or_complete(self):
        tasks = ['a', 'b', 'c', 'd']
        rows = [dict(sid='one', a='0', b='1', c='-100', d='0'),
                dict(sid='two', a='0', b='1', c='0', d='1')]
        result = profile(rows, tasks)
        self.assertEqual(result['complete_all_four'], 1)
        self.assertEqual(result['complete_sample_ids'], ['two'])
        self.assertEqual(result['known_features_per_image']['3'], 1)

    def test_physician_claim_alone_is_insufficient_for_test_adoption(self):
        item = {'physician_annotation_verified_from_primary': True,
                'exact_four_task_compatibility': False}
        self.assertFalse(eligible_candidate(item))
        item['exact_four_task_compatibility'] = True
        self.assertFalse(eligible_candidate(item))
        item.update(local_files_verified=True, no_train_val_overlap_verified=True,
                    all_four_manual_targets_observed=True)
        self.assertTrue(eligible_candidate(item))
        item['physician_annotation_verified_from_primary'] = None
        self.assertFalse(eligible_candidate(item))


if __name__ == '__main__':
    unittest.main()
