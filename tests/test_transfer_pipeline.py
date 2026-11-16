import copy
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from datasets.tonguexpert import exact_multilabel_split, prepare_feature_registry, load_feature_registry, TransferDataset
from models.tongue_transfer import TongueTransferModel, create_backbone
from trainers.transfer_trainer import masked_task_loss, task_weights
import test_classification_weights as fixtures


class TransferPipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_missing_labels_do_not_enter_loss_or_gradient(self):
        output = {'a': torch.tensor([[2., -1.], [.2, .4]], requires_grad=True),
                  'b': torch.tensor([[9., -9.], [5., -5.]], requires_grad=True)}
        target = torch.tensor([[0, -100], [-100, -100]])
        loss = masked_task_loss(output, target, ['a', 'b'], {'a': torch.ones(2), 'b': torch.ones(2)})
        reference = torch.nn.functional.cross_entropy(output['a'][:1], torch.tensor([0]))
        torch.testing.assert_close(loss, reference)
        loss.backward()
        self.assertTrue(torch.all(output['a'].grad[1] == 0))
        self.assertIsNone(output['b'].grad)

    def test_all_missing_batch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'no manually observed'):
            masked_task_loss({'a': torch.zeros(2, 2)}, torch.full((2, 1), -100), ['a'], {'a': torch.ones(2)})

    def test_task_weights_ignore_missing_labels(self):
        weights, counts = task_weights([{'a': 0}, {'a': 0}, {'a': 1}, {'a': -100}], {'a': {'classes': ['x', 'y']}})
        self.assertEqual(counts['a'], [2, 1])
        torch.testing.assert_close(weights['a'], torch.tensor([.75, 1.5]))

    def test_feature_transfer_copies_backbone_without_copying_task_heads(self):
        source = TongueTransferModel(create_backbone('simple_cnn', None, 8, False), {'feature': 3})
        target = TongueTransferModel(create_backbone('simple_cnn', None, 8, False), {'constitution': 8})
        target_head = target.heads['constitution'].weight.detach().clone()
        target.backbone.load_state_dict(source.backbone.state_dict(), strict=True)
        for key, value in source.backbone.state_dict().items():
            torch.testing.assert_close(target.backbone.state_dict()[key], value)
        torch.testing.assert_close(target.heads['constitution'].weight, target_head)
        self.assertEqual(target(torch.randn(2, 3, 32, 32))['constitution'].shape, (2, 8))

    def test_warmup_freezes_encoder_but_trains_projection_and_heads(self):
        model = TongueTransferModel(create_backbone('simple_cnn', None, 8, False), {'a': 2})
        model.train()
        model.set_warmup(True)
        self.assertFalse(model.backbone.encoder.training)
        self.assertTrue(all(not value.requires_grad for value in model.backbone.encoder.parameters()))
        self.assertTrue(all(value.requires_grad for value in model.backbone.projection.parameters()))
        self.assertTrue(all(value.requires_grad for value in model.heads.parameters()))
        model.train()
        model.set_warmup(False)
        self.assertTrue(all(value.requires_grad for value in model.backbone.parameters()))

    def test_iterative_split_is_exact_reproducible_and_disjoint(self):
        rng = np.random.RandomState(7)
        labels = np.zeros((106, 6), dtype=int)
        labels[np.arange(106), rng.randint(0, 3, 106)] = 1
        labels[np.arange(106), 3 + rng.randint(0, 3, 106)] = 1
        first = exact_multilabel_split(labels, .1, 42)
        second = exact_multilabel_split(labels, .1, 42)
        self.assertEqual(first, second)
        self.assertEqual(len(first[1]), 11)
        self.assertFalse(set(first[0]) & set(first[1]))
        self.assertEqual(len(first[0]) + len(first[1]), 106)
        self.assertTrue((labels[first[0]].sum(0) > 0).all())
        self.assertTrue((labels[first[1]].sum(0) > 0).all())

    def test_importer_uses_manual_labels_and_detects_later_label_edits(self):
        fixture = fixtures.ClassificationWeightTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        root = fixture.root
        import json, yaml
        fixture.config['classification']['label_map_file'] = 'map.json'
        (root / 'map.json').write_text(json.dumps({'num_classes': 2, 'id_to_label': {'0': 'a', '1': 'b'}}))
        (root / 'original.yaml').write_text(yaml.safe_dump(fixture.config))
        raw = root / 'source/Raw'
        mask = root / 'source/Mask'
        raw.mkdir(parents=True)
        mask.mkdir()
        rows = []
        for index in range(40):
            sid = f'TE{index:05d}'
            Image.new('RGB', (16, 16), (index * 5, 70, 120)).save(raw / (sid + '.jpg'))
            Image.new('L', (16, 16), 255).save(mask / (sid + '.jpg'))
            rows.append({'SID': sid, 'a': ['x', 'y', 'NA'][index % 3]})
        labels = root / 'source/manual.txt'
        with labels.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['SID', 'a'], delimiter='\t')
            writer.writeheader()
            writer.writerows(rows)
        config = {'seed': 42, 'original_config': 'original.yaml',
                  'source': {'manifest_dir': 'prepared', 'dataset_dir': 'source', 'manual_labels': 'manual.txt',
                             'raw_dir': 'Raw', 'mask_dir': 'Mask', 'missing_label': 'NA', 'validation_ratio': .1},
                  'tasks': {'a': {'column': 'a', 'classes': ['x', 'y']}}}
        result = prepare_feature_registry(config, root)
        self.assertEqual(result['samples'], 27)
        prepared, _ = load_feature_registry(config, root)
        self.assertTrue(all(int(row['a']) >= 0 for row in prepared))
        dataset = TransferDataset(prepared, ['a'], {'image_size': [32, 32]}, root)
        self.assertEqual(dataset[0]['image'].shape, (3, 32, 32))
        labels.write_text(labels.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'Manual phenotype labels changed'):
            load_feature_registry(config, root)


if __name__ == '__main__':
    unittest.main()
