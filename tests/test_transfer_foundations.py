import unittest
import numpy as np
import torch
from evaluators.probability_metrics import binary_auc, probability_metrics
from trainers.precision import PrecisionPolicy, resolve_precision


class TransferFoundationTests(unittest.TestCase):
    def test_auc_uses_ranking_and_handles_tied_scores(self):
        self.assertEqual(binary_auc([0, 1], [.5, .5]), .5)
        self.assertEqual(binary_auc([0, 1], [.9, .1]), 0.)
        self.assertEqual(binary_auc([0, 1], [.1, .9]), 1.)
        self.assertIsNone(binary_auc([1, 1], [.1, .9]))

    def test_auc_is_not_accuracy_of_argmax(self):
        result = probability_metrics([0, 1], [[.9, .1], [.8, .2]], ['a', 'b'])
        self.assertEqual(result['accuracy'], .5)
        self.assertEqual(result['auc'], 1.)

    def test_missing_auc_class_is_explicitly_undefined(self):
        result = probability_metrics([0, 0], [[.9, .1], [.8, .2]], ['a', 'b'])
        self.assertIsNone(result['auc'])
        self.assertEqual(result['auc_undefined_classes'], ['a', 'b'])

    def test_bad_probabilities_are_rejected(self):
        for probabilities in ([[1., 1.]], [[float('nan'), .5]], [[-.2, 1.2]]):
            with self.assertRaises(ValueError):
                probability_metrics([0], probabilities, ['a', 'b'])

    def test_precision_resolution_is_explicit(self):
        self.assertEqual(resolve_precision('auto', 'cuda', True), 'bf16')
        self.assertEqual(resolve_precision('auto', 'cuda', False), 'fp16')
        self.assertEqual(resolve_precision('auto', 'cpu'), 'off')
        for mode, device, bf16 in [('bf16', 'cuda', False), ('fp16', 'cpu', False), ('typo', 'cpu', False)]:
            with self.assertRaises(ValueError):
                resolve_precision(mode, device, bf16)

    def test_cpu_fp32_training_step_updates_weights(self):
        torch.set_num_threads(1)
        model = torch.nn.Linear(2, 2)
        before = model.weight.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        precision = PrecisionPolicy('auto', 'cpu')
        with precision.autocast():
            loss = model(torch.ones(2, 2)).square().mean()
        precision.step(loss, optimizer, model.parameters())
        self.assertFalse(torch.equal(before, model.weight))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA GPU required')
    def test_real_gpu_amp_step_remains_finite(self):
        for mode in ('auto', 'fp16'):
            model = torch.nn.Linear(4, 2).cuda()
            optimizer = torch.optim.SGD(model.parameters(), lr=.01)
            precision = PrecisionPolicy(mode, 'cuda')
            with precision.autocast():
                loss = model(torch.ones(2, 4, device='cuda')).float().square().mean()
            precision.step(loss, optimizer, model.parameters())
            self.assertTrue(all(torch.isfinite(value).all() for value in model.parameters()))


if __name__ == '__main__':
    unittest.main()
