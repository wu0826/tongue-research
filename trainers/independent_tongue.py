"""Short real-data trials with source-native objectives and equal image/update budgets."""
import csv
from collections import Counter
from contextlib import nullcontext
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from datasets.independent_tongue import prepare_independent_data
from datasets.mixed_tongue import MixedTongueDataset, mixed_collate, TONGUEXPERT, SHEZHEN
from datasets.tonguexpert import file_digest
from evaluators.probability_metrics import probability_metrics
from models.independent_tongue import build_independent_model
from .mixed_tongue import positive_set_loss
from .precision import PrecisionPolicy
from .source_comparison import model_digest
from .transfer_trainer import TransferTrainer, task_weights, masked_task_loss, seed_all, signature, atomic_json


class IndependentTrainer(TransferTrainer):
    def __init__(self, config, mixed, baseline, policy, root, model_name, source, output, device=None):
        if source not in (TONGUEXPERT, SHEZHEN) or config.get('training_enabled') is not True:
            raise ValueError('Unsupported or disabled independent source trial')
        self.config, self.root, self.output = config, Path(root), Path(output)
        self.model_name, self.source, self.stage = model_name, source, 'independent_source_trial'
        self.training, self.smoke = config['training'], False
        self.batch_size, self.epochs = int(self.training['batch_size']), int(self.training['epochs'])
        self.settings, self.tasks = mixed['adapter'], baseline['tasks']
        self.task_names = list(self.tasks)
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        torch.set_num_threads(1)
        seed_all(config['seed'])
        rows, metadata = prepare_independent_data(config, mixed, baseline, root)
        self.train_rows = [row for row in rows if row['source_dataset'] == source and row['split'] == 'train']
        self.val_rows = [row for row in rows if row['source_dataset'] == source and row['split'] == 'val']
        self.weights, self.counts = task_weights(self.train_rows, self.tasks) if source == TONGUEXPERT else ({}, {})
        self.weights = {key: value.to(self.device) for key, value in self.weights.items()}
        self.model = build_independent_model(config, mixed, baseline, policy, model_name, root)
        initial_hash = model_digest(self.model.state_dict())
        for name, parameter in self.model.named_parameters():
            if (source == SHEZHEN and name.startswith('heads.')) or (
                    source == TONGUEXPERT and name.startswith(('queries.', 'native_'))):
                parameter.requires_grad_(False)
        self.inactive_initial = {name: value.detach().cpu().clone() for name, value in self.model.named_parameters() if not value.requires_grad}
        self.model.to(self.device)
        self.precision = PrecisionPolicy(self.training['precision'], self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameter_groups(self.training['backbone_lr'], self.training['head_lr']),
                                          weight_decay=self.training['weight_decay'])
        horizon, minimum = self.training['scheduler_horizon'], self.training['cosine_min_ratio']
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer,
            lambda epoch: minimum + (1 - minimum) * .5 * (1 + math.cos(math.pi * min(epoch, horizon) / horizon)))
        self.train_dataset, self.val_dataset = [MixedTongueDataset(
            records, self.task_names, mixed['preprocessing'], root, policy['native_classes'], policy['ignored_native_ids'],
            self.settings['num_queries'], training) for records, training in [(self.train_rows, True), (self.val_rows, False)]]
        implementation = ['datasets/independent_tongue.py', 'models/independent_tongue.py', 'trainers/independent_tongue.py',
                          'datasets/mixed_tongue.py', 'datasets/transforms.py', 'models/mixed_tongue.py',
                          'models/tongue_transfer.py', 'models/classification/vit.py', 'models/classification/torchvision_backbones.py',
                          'trainers/mixed_tongue.py', 'trainers/precision.py', 'trainers/transfer_trainer.py']
        hashes = {name: file_digest(self.root / name) for name in implementation if (self.root / name).exists()}
        self.fingerprint = signature({'config': config, 'mixed': mixed, 'baseline': baseline, 'policy': policy,
                                      'data': metadata, 'model': model_name, 'source': source, 'implementation': hashes,
                                      'imagenet': file_digest(self.root / baseline['models'][model_name])})
        self.metadata = {'fingerprint': self.fingerprint, 'model_name': model_name, 'stage': self.stage, 'source_dataset': source,
                         'train_samples': len(self.train_rows), 'val_samples': len(self.val_rows),
                         'batch_size': self.batch_size, 'image_size': mixed['preprocessing']['image_size'],
                         'source_initial_model_sha256': initial_hash, 'data_manifest_sha256': metadata['manifest_sha256'][source],
                         'implementation_sha256': hashes, 'train_class_counts': self.counts,
                         'precision_training': self.precision.mode, 'precision_validation': 'fp32',
                         'warmup_epochs': self.training['warmup_epochs'], 'encoder_fully_unfrozen': True,
                         'scheduler_horizon': horizon, 'selection_metric': 'TE_mean_macro_f1' if source == TONGUEXPERT else 'negative_native_positive_set_loss',
                         'native_metric_scope': 'positive_annotation_loss_only_not_mAP_or_presence_accuracy',
                         'initialization': 'fresh_imagenet_same_seed_new_heads', 'test_evaluated': False, 'capacity_trial_only': True}
        self.history, self.best_score, self.best_epoch, self.start_epoch = [], -math.inf, 0, 1
        self.current_epoch = 0
        self.output.mkdir(parents=True, exist_ok=True)
        if (self.output / 'metadata.json').exists():
            import json
            if json.loads((self.output / 'metadata.json').read_text(encoding='utf-8'))['fingerprint'] != self.fingerprint:
                raise ValueError('Output belongs to a different independent trial')
        atomic_json(self.output / 'metadata.json', self.metadata)

    def run_epoch(self, training, max_batches=None, export_predictions=False):
        dataset = self.train_dataset if training else self.val_dataset
        generator = torch.Generator().manual_seed(self.config['seed'] + self.current_epoch)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=training, drop_last=False,
                            num_workers=self.training['num_workers'], collate_fn=mixed_collate, generator=generator)
        self.model.train(training)
        labels, probabilities = {key: [] for key in self.tasks}, {key: [] for key in self.tasks}
        numerators, denominators = {key: 0. for key in self.tasks}, {key: 0. for key in self.tasks}
        samples, updates, native_sum, objects = 0, 0, 0., 0
        components = {'class_loss': 0., 'box_l1': 0., 'giou_loss': 0.}
        seen, predictions, batch_sizes = [], [], []
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            if any(value != self.source for value in batch['source_dataset']):
                raise ValueError('Another source entered an independent training batch')
            image = batch['image'].to(self.device)
            expected = tuple(self.metadata['image_size'])
            if image.shape[1:] != (3, *expected):
                raise ValueError('Actual model input resolution differs from the registered trial')
            targets = batch['targets'].to(self.device)
            if training:
                self.optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                with self.precision.autocast() if training else nullcontext():
                    output = self.model(image)
                    if self.source == TONGUEXPERT:
                        loss = masked_task_loss(output['phenotype'], targets, self.task_names, self.weights)
                    else:
                        native_losses = []
                        for index, target in enumerate(batch['objects']):
                            value, detail = positive_set_loss(output['native_logits'][index], output['native_boxes'][index], target, self.settings)
                            native_losses.append(value)
                            native_sum += float(value.detach())
                            objects += detail['objects']
                            for key in components:
                                components[key] += detail[key]
                        loss = torch.stack(native_losses).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite independent source loss')
                if training:
                    old_scale = self.precision.scaler.get_scale()
                    self.precision.step(loss, self.optimizer, self.model.parameters(), self.training['grad_clip_norm'])
                    if self.precision.scaler.get_scale() < old_scale:
                        raise FloatingPointError('AMP skipped an optimizer update')
                    updates += 1
            if self.source == TONGUEXPERT:
                with torch.no_grad():
                    for column, task in enumerate(self.task_names):
                        valid = targets[:, column] >= 0
                        if valid.any():
                            logits, truth = output['phenotype'][task].detach().float()[valid], targets[valid, column]
                            numerators[task] += float(F.cross_entropy(logits, truth, weight=self.weights[task], reduction='sum'))
                            denominators[task] += float(self.weights[task][truth].sum())
                            p = logits.softmax(-1).cpu().tolist()
                            labels[task].extend(truth.cpu().tolist())
                            probabilities[task].extend(p)
                            if export_predictions:
                                ids = [batch['image_id'][i] for i in valid.nonzero(as_tuple=False).flatten().tolist()]
                                predictions.extend({'image_id': identifier, 'task': task, 'target': int(target),
                                    **{f'probability_{i}': value for i, value in enumerate(probability)}}
                                    for identifier, target, probability in zip(ids, truth.cpu().tolist(), p))
            samples += len(image)
            batch_sizes.append(len(image))
            seen.extend(batch['image_id'])
            del output, loss
        expected_ids = {row['sample_id'] for row in dataset.rows}
        if max_batches is None and (len(seen) != len(expected_ids) or set(seen) != expected_ids):
            raise ValueError('A source sample was duplicated or omitted')
        tasks = {key: probability_metrics(labels[key], probabilities[key], self.tasks[key]['classes'])
                 for key in self.tasks if labels[key]}
        value = (sum(numerators[key] / denominators[key] for key in tasks) / len(tasks)
                 if tasks else native_sum / samples)
        if not math.isfinite(value):
            raise FloatingPointError('Non-finite epoch result')
        return {'num_samples': samples, 'optimizer_steps': updates, 'loss': value, 'tasks': tasks,
                'macro_f1': sum(row['macro_f1'] for row in tasks.values()) / len(tasks) if tasks else None,
                'source_dataset': self.source, 'unique_images': len(set(seen)),
                'exposure_sha256': signature(sorted(seen)), 'batch_sizes': dict(Counter(batch_sizes)),
                'native_auxiliary': {'images': samples if self.source == SHEZHEN else 0, 'objects': objects,
                    'mean_positive_set_loss': native_sum / samples if self.source == SHEZHEN else None,
                    **{key: value / samples if self.source == SHEZHEN else None for key, value in components.items()}}}, predictions

    def evaluate_best(self):
        state = torch.load(self.output / 'best.pt', map_location='cpu', weights_only=True)
        if state['fingerprint'] != self.fingerprint:
            raise ValueError('Best checkpoint provenance mismatch')
        self.model.load_state_dict(state['model_state'], strict=True)
        metrics, predictions = self.run_epoch(False, export_predictions=True)
        expected = state['metrics']['val']
        if metrics['tasks'] != expected['tasks'] or not math.isclose(metrics['loss'], expected['loss'], rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError('Best checkpoint does not reproduce FP32 validation')
        if predictions:
            fields = ['image_id', 'task', 'target'] + [f'probability_{i}' for i in range(max(len(t['classes']) for t in self.tasks.values()))]
            with (self.output / 'val_predictions.csv').open('w', encoding='utf-8', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(predictions)
        atomic_json(self.output / 'evaluation.json', {'epoch': state['epoch'], 'metrics': metrics, 'checkpoint_reloaded': True})
        return metrics

    def fit(self):
        started = time.perf_counter()
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        for epoch in range(self.start_epoch, self.epochs + 1):
            self.current_epoch = epoch
            seed_all(self.config['seed'] + epoch)
            train, _ = self.run_epoch(True)
            val, _ = self.run_epoch(False)
            self.history.append({'epoch': epoch, 'train': train, 'val': val})
            self.scheduler.step()
            score = val['macro_f1'] if self.source == TONGUEXPERT else -val['loss']
            if score > self.best_score:
                self.best_score, self.best_epoch = score, epoch
                self.checkpoint(epoch, False)
            self.checkpoint(epoch, True)
            atomic_json(self.output / 'progress.json', {**self.metadata, 'status': 'running', 'latest': self.history[-1]})
        for name, value in self.model.named_parameters():
            if name in self.inactive_initial and not torch.equal(value.detach().cpu(), self.inactive_initial[name]):
                raise ValueError('An inactive source head was updated')
        evaluation = self.evaluate_best()
        report = {**self.metadata, 'status': 'completed', 'epochs': self.epochs, 'history': self.history,
                  'best_epoch': self.best_epoch, 'best_score': self.best_score, 'evaluation': evaluation,
                  'seconds_this_process': time.perf_counter() - started, 'inactive_heads_unchanged': True,
                  'peak_cuda_memory_bytes': torch.cuda.max_memory_allocated() if self.device.type == 'cuda' else None,
                  'peak_reserved_cuda_bytes': torch.cuda.max_memory_reserved() if self.device.type == 'cuda' else None}
        atomic_json(self.output / 'report.json', report)
        atomic_json(self.output / 'progress.json', {**self.metadata, 'status': 'completed'})
        return report
