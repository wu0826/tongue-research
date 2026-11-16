"""Source-paired training with fixed exposure, common initialization, and budget snapshots."""
import copy
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import shutil

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from datasets.mixed_tongue import MixedTongueDataset, mixed_collate, TONGUEXPERT, SHEZHEN
from datasets.source_comparison import stable_seed, planned_batch, id_digest
from datasets.tonguexpert import file_digest
from evaluators.probability_metrics import probability_metrics
from .mixed_tongue import MixedTrainer, positive_set_loss, require_training_enabled
from .transfer_trainer import atomic_json, signature


def model_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def phenotype_micro_loss(outputs, micro_targets, logical_targets, task_names, weights):
    """Use whole logical-batch class-weight denominators, even for sparse microbatches."""
    logical_targets = logical_targets.to(next(iter(outputs.values())).device)
    micro_targets = micro_targets.to(logical_targets.device)
    active_tasks = [index for index in range(len(task_names)) if (logical_targets[:, index] >= 0).any()]
    losses = []
    for index in active_tasks:
        task = task_names[index]
        observed = logical_targets[:, index] >= 0
        valid = micro_targets[:, index] >= 0
        if valid.any():
            denominator = weights[task][logical_targets[observed, index]].sum()
            losses.append(F.cross_entropy(outputs[task][valid].float(), micro_targets[valid, index],
                                           weight=weights[task], reduction='sum') / denominator / len(active_tasks))
    if not losses:
        raise ValueError('No observed primary target in microbatch')
    return torch.stack(losses).sum()


def slice_batch(batch, start, end):
    return {key: value[start:end] for key, value in batch.items()}


def rng_state():
    state = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [state[0], state[1].tolist(), state[2], state[3], state[4]],
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    numpy_state = state['numpy']
    np.random.set_state((numpy_state[0], np.array(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


class SourceComparisonTrainer(MixedTrainer):
    def __init__(self, config, baseline, policy, root, model_name, output, initial_dir, device=None):
        self.group = config['comparison']['group']
        self.microbatch = int(config['training']['physical_microbatch_size'])
        self.budgets = config['comparison']['checkpoints']
        super().__init__(config, baseline, policy, root, model_name, output, device=device)
        self.index_by_id = {row['sample_id']: index for index, row in enumerate(self.train_rows)}
        self.plan_dir = self.root / config['comparison']['data_dir'] / f"seed{config['seed']}"
        prepared = json.loads((self.plan_dir.parent / 'metadata.json').read_text(encoding='utf-8'))
        for epoch in range(1, self.epochs + 1):
            relative = f"seed{config['seed']}/epoch{epoch:03d}.json"
            if file_digest(self.plan_dir.parent / relative) != prepared['files'][relative]:
                raise ValueError('Frozen source sampling plan changed')
        self.schedules = {epoch: json.loads((self.plan_dir / f'epoch{epoch:03d}.json').read_text(encoding='utf-8'))
                          for epoch in range(1, self.epochs + 1)}
        self.primary_val = MixedTongueDataset([row for row in self.val_rows if row['source_dataset'] == TONGUEXPERT],
            self.task_names, config['preprocessing'], root, policy['native_classes'], policy['ignored_native_ids'], config['adapter']['num_queries'])
        self.native_val = MixedTongueDataset([row for row in self.val_rows if row['source_dataset'] == SHEZHEN],
            self.task_names, config['preprocessing'], root, policy['native_classes'], policy['ignored_native_ids'], config['adapter']['num_queries'])
        initial_dir = Path(initial_dir)
        initial_dir.mkdir(parents=True, exist_ok=True)
        initial_path = initial_dir / 'initial_state.pt'
        identity = signature({'model': model_name, 'seed': config['seed'], 'tasks': self.tasks,
                              'native_classes': policy['native_classes'], 'feature_dim': baseline.get('feature_dim'),
                              'imagenet_sha256': file_digest(self.root / baseline['models'][model_name])})
        if initial_path.exists():
            initial = torch.load(initial_path, map_location='cpu', weights_only=True)
            if initial['identity'] != identity or model_digest(initial['model_state']) != initial['model_sha256']:
                raise ValueError('Common initialization belongs to another model/protocol')
            self.model.load_state_dict(initial['model_state'], strict=True)
            initial_hash = initial['model_sha256']
            del initial
        else:
            initial_state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
            initial_hash = model_digest(initial_state)
            self._save_state({'model_state': initial_state, 'model_sha256': initial_hash, 'identity': identity}, initial_path)
            del initial_state
        self.metadata.update(source_group=self.group, physical_microbatch_size=self.microbatch,
                             validation_batch_size=self.batch_size, common_initial_model_sha256=initial_hash,
                             comparison_plan_sha256=file_digest(self.plan_dir.parent / 'metadata.json'),
                             expected_updates_per_epoch=config['comparison']['expected_updates_per_epoch'],
                             comparison_protocol=prepared['protocol'], budget_snapshots=self.budgets,
                             training_implementation_sha256=config['comparison'].get('implementation_sha256', {}),
                             rng_policy='source_step_and_sample_specific_v1')
        atomic_json(self.output / 'metadata.json', self.metadata)

    def select_rows(self, rows):
        return [row for row in rows if self.group == 'B' or row['source_dataset'] == TONGUEXPERT]

    def checkpoint(self, epoch, resumable):
        state = {**self.metadata, 'epoch': epoch, 'model_state': self.model.state_dict(),
                 'backbone_state': self.model.backbone.state_dict(), 'metrics': self.history[-1],
                 'best_score': self.best_score, 'best_epoch': self.best_epoch, 'batch_size': self.batch_size,
                 'history': self.history, 'rng_state': rng_state()}
        if resumable:
            state.update(optimizer_state=self.optimizer.state_dict(), scheduler_state=self.scheduler.state_dict(),
                         scaler_state=self.precision.scaler.state_dict(),
                         best_checkpoint=torch.load(self.output / 'best.pt', map_location='cpu', weights_only=True))
        destination = self.output / ('resume.pt' if resumable else 'best.pt')
        self._save_state(state, destination)
        if resumable and epoch in self.budgets:
            for source, name in [(destination, f'epoch{epoch:03d}.pt'),
                                 (self.output / 'best.pt', f'best_upto{epoch:03d}.pt')]:
                target = self.output / name
                temporary = target.with_suffix('.copy.tmp')
                shutil.copyfile(source, temporary)
                temporary.replace(target)

    def load_resume(self, path):
        super().load_resume(path)
        state = torch.load(path, map_location='cpu', weights_only=True)
        restore_rng(state['rng_state'])
        del state

    def _validation(self, export_predictions=False):
        original = self.val_dataset
        self.val_dataset = self.primary_val
        try:
            result, predictions = super().run_epoch(False, export_predictions=export_predictions)
        finally:
            self.val_dataset = original
        components = {'class_loss': 0., 'box_l1': 0., 'giou_loss': 0.}
        total, images, objects = 0., 0, 0
        if len(self.native_val):
            loader = DataLoader(self.native_val, batch_size=self.batch_size, collate_fn=mixed_collate, shuffle=False)
            self.model.eval()
            with torch.no_grad():
                for batch in loader:
                    outputs = self.model(batch['image'].to(self.device))
                    for index, target in enumerate(batch['objects']):
                        loss, detail = positive_set_loss(outputs['native_logits'][index], outputs['native_boxes'][index], target, self.config['adapter'])
                        total += float(loss)
                        images += 1
                        objects += detail['objects']
                        for key in components:
                            components[key] += detail[key]
        result['num_samples'] += images
        result['loss'] += float(self.config['adapter']['native_weight']) * total / images if images else 0.
        result['native_auxiliary'] = {'images': images, 'objects': objects, 'mean_positive_set_loss': total / images if images else None,
                                      **{key: value / images if images else None for key, value in components.items()},
                                      'scope': 'annotation_only_not_complete_detection_metrics'}
        return result, predictions

    def run_epoch(self, training, max_batches=None, export_predictions=False):
        if not training:
            return self._validation(export_predictions)
        require_training_enabled(self.config, self.policy)
        self.model.train()
        self.model.set_warmup(self.current_epoch <= self.metadata['warmup_epochs'])
        schedule = self.schedules[self.current_epoch]
        labels, probabilities = {key: [] for key in self.task_names}, {key: [] for key in self.task_names}
        numerators, denominators = dict.fromkeys(self.task_names, 0.), dict.fromkeys(self.task_names, 0.)
        native_components = {'class_loss': 0., 'box_l1': 0., 'giou_loss': 0.}
        seen_te, seen_native, native_sum, native_objects, updates, grad_sum = [], [], 0., 0, 0, 0.
        cuda_devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()] if self.device.type == 'cuda' else []
        for step, slot in enumerate(schedule['batches']):
            if max_batches is not None and step >= max_batches:
                break
            self.optimizer.zero_grad(set_to_none=True)
            for source, identifiers in [(TONGUEXPERT, slot['primary']), (SHEZHEN, slot['native'] if self.group == 'B' else [])]:
                if not identifiers:
                    continue
                logical = planned_batch(self.train_dataset, self.index_by_id, identifiers, self.config['seed'], self.current_epoch)
                (seen_te if source == TONGUEXPERT else seen_native).extend(identifiers)
                for start in range(0, len(identifiers), self.microbatch):
                    batch = slice_batch(logical, start, start + self.microbatch)
                    with torch.random.fork_rng(devices=cuda_devices):
                        torch.manual_seed(stable_seed(self.config['seed'], self.current_epoch, step, source, start, 'forward'))
                        with self.precision.autocast():
                            outputs = self.model(batch['image'].to(self.device))
                            if source == TONGUEXPERT:
                                loss = phenotype_micro_loss(outputs['phenotype'], batch['targets'], logical['targets'], self.task_names, self.weights)
                                loss = loss * float(self.config['adapter']['phenotype_weight'])
                            else:
                                native_losses = []
                                for index, target in enumerate(batch['objects']):
                                    value, detail = positive_set_loss(outputs['native_logits'][index], outputs['native_boxes'][index], target, self.config['adapter'])
                                    native_losses.append(value)
                                    native_sum += float(value.detach())
                                    native_objects += detail['objects']
                                    for key in native_components:
                                        native_components[key] += detail[key]
                                loss = torch.stack(native_losses).sum() / len(identifiers) * float(self.config['adapter']['native_weight'])
                        if not torch.isfinite(loss):
                            raise FloatingPointError('Non-finite comparison loss')
                        self.precision.scaler.scale(loss).backward()
                    if source == TONGUEXPERT:
                        with torch.no_grad():
                            targets = batch['targets'].to(self.device)
                            for column, task in enumerate(self.task_names):
                                logits = outputs['phenotype'][task].detach().float()
                                valid = targets[:, column] >= 0
                                if not torch.isfinite(logits).all():
                                    raise FloatingPointError('Non-finite primary logits')
                                if valid.any():
                                    numerators[task] += float(F.cross_entropy(logits[valid], targets[valid, column], weight=self.weights[task], reduction='sum'))
                                    denominators[task] += float(self.weights[task][targets[valid, column]].sum())
                                p = logits.softmax(-1).cpu().tolist()
                                for index in valid.nonzero(as_tuple=False).flatten().tolist():
                                    labels[task].append(int(targets[index, column]))
                                    probabilities[task].append(p[index])
            self.precision.scaler.unscale_(self.optimizer)
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.training['grad_clip_norm'], error_if_nonfinite=True)
            old_scale = self.precision.scaler.get_scale()
            self.precision.scaler.step(self.optimizer)
            self.precision.scaler.update()
            if self.precision.scaler.get_scale() < old_scale:
                raise FloatingPointError('AMP skipped an optimizer step; paired update counts would differ')
            updates += 1
            grad_sum += float(norm)
        if max_batches is None:
            expected_te = [identifier for item in schedule['batches'] for identifier in item['primary']]
            expected_native = [identifier for item in schedule['batches'] for identifier in item['native']] if self.group == 'B' else []
            if seen_te != expected_te or seen_native != expected_native or updates != schedule['steps']:
                raise AssertionError('Logical updates or source exposures differ from frozen plan')
        metrics = {task: probability_metrics(labels[task], probabilities[task], self.tasks[task]['classes']) for task in self.task_names if labels[task]}
        loss = float(self.config['adapter']['phenotype_weight']) * sum(numerators[key] / denominators[key] for key in metrics) / len(metrics)
        if seen_native:
            loss += float(self.config['adapter']['native_weight']) * native_sum / len(seen_native)
        return {'num_samples': len(seen_te) + len(seen_native), 'loss': loss,
                'macro_f1': sum(item['macro_f1'] for item in metrics.values()) / len(metrics), 'tasks': metrics,
                'primary_metric_source': TONGUEXPERT, 'optimizer_steps': updates,
                'primary_images': len(seen_te), 'primary_exposure_sha256': id_digest(seen_te),
                'native_exposure_sha256': id_digest(seen_native), 'mean_grad_norm': grad_sum / updates,
                'plan_sha256': file_digest(self.plan_dir / f'epoch{self.current_epoch:03d}.json'),
                'native_auxiliary': {'images': len(seen_native), 'objects': native_objects,
                                     'mean_positive_set_loss': native_sum / len(seen_native) if seen_native else None,
                                     **{key: value / len(seen_native) if seen_native else None for key, value in native_components.items()}}}, []

    def evaluate_snapshots(self):
        results = {}
        for budget in self.budgets:
            for prefix in ('epoch', 'best_upto'):
                name = f'{prefix}{budget:03d}'
                path = self.output / (name + '.pt')
                checkpoint = torch.load(path, map_location='cpu', weights_only=True)
                if checkpoint['fingerprint'] != self.fingerprint or checkpoint['epoch'] > budget:
                    raise ValueError('Snapshot belongs to another comparison or budget')
                if prefix == 'epoch' and checkpoint['epoch'] != budget:
                    raise ValueError('Fixed-epoch snapshot has wrong epoch')
                self.model.load_state_dict(checkpoint['model_state'], strict=True)
                metrics, predictions = self.run_epoch(False, export_predictions=True)
                if metrics['tasks'] != checkpoint['metrics']['val']['tasks']:
                    raise AssertionError('Snapshot inference does not reproduce validation metrics')
                fields = ['image_id', 'task', 'target', 'prediction'] + [f'probability_{index}' for index in range(max(len(spec['classes']) for spec in self.tasks.values()))]
                with (self.output / (name + '_predictions.csv')).open('w', encoding='utf-8', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(predictions)
                results[name] = {'selected_epoch': checkpoint['epoch'], 'budget': budget, 'checkpoint_sha256': file_digest(path),
                                 'metrics': metrics, 'fingerprint': self.fingerprint, 'test_evaluated': False}
                del checkpoint
                gc.collect()
        atomic_json(self.output / 'snapshots.json', results)
        return results

    def fit(self):
        report = super().fit()
        report['snapshots'] = self.evaluate_snapshots()
        atomic_json(self.output / 'report.json', report)
        return report
