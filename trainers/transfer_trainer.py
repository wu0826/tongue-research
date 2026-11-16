"""Two-stage expert-phenotype transfer learning with explicit sparse categorical labels."""
import copy
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from datasets.tongue_dataset import build_train_val_datasets, load_project_config
from datasets.tonguexpert import TransferDataset, file_digest, load_feature_registry
from evaluators.probability_metrics import probability_metrics
from models.tongue_transfer import TongueTransferModel, create_backbone
from .precision import PrecisionPolicy


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def task_weights(rows, task_definitions):
    weights, counts = {}, {}
    for task, spec in task_definitions.items():
        known = [int(row[task]) for row in rows if int(row[task]) >= 0]
        counts[task] = [known.count(index) for index in range(len(spec['classes']))]
        if not all(counts[task]):
            raise ValueError(f'Training class missing for {task}')
        weights[task] = torch.tensor([len(known) / (len(counts[task]) * count)
                                     for count in counts[task]], dtype=torch.float32)
    return weights, counts


def masked_task_loss(outputs, targets, task_names, weights):
    losses = []
    for index, task in enumerate(task_names):
        valid = targets[:, index] >= 0
        if valid.any():
            losses.append(nn.functional.cross_entropy(outputs[task][valid].float(), targets[valid, index], weight=weights[task]))
    if not losses:
        raise ValueError('Batch has no manually observed target labels')
    return torch.stack(losses).mean()


def build_stage_data(config, project_root, stage):
    root = Path(project_root)
    source_rows, metadata = load_feature_registry(config, root)
    if stage == 'phenotype':
        return source_rows, config['tasks'], metadata
    original = load_project_config(root / config['original_config'])
    original['preprocessing'] = copy.deepcopy(config['preprocessing'])
    train, val = build_train_val_datasets(original, root, .1, int(config['seed']))
    with (root / original['classification']['label_map_file']).open(encoding='utf-8') as handle:
        label_map = json.load(handle)
    classes = [label_map['id_to_label'][str(index)] for index in range(label_map['num_classes'])]
    rows = [{'group_id': record.image_id, 'image_path': str(record.image_path),
             'split': record.split, 'constitution': record.label}
            for dataset in (train, val) for record in dataset.records if type(record.label) is int]
    return rows, {'constitution': {'classes': classes}}, metadata


class TransferTrainer:
    def __init__(self, config, project_root, model_name, stage, output_dir,
                 source_checkpoint=None, batch_size=None, device=None, smoke=False):
        self.config, self.root = config, Path(project_root)
        self.model_name, self.stage, self.output = model_name, stage, Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(1)
        seed_all(int(config['seed']))
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.training = config['training']
        self.smoke = smoke
        self.batch_size = int(batch_size or self.training['batch_size'])
        self.epochs = 1 if smoke else int(self.training[f'{stage}_epochs'])
        rows, self.tasks, metadata = build_stage_data(config, self.root, stage)
        self.task_names = list(self.tasks)
        self.train_rows = [row for row in rows if row['split'] == 'train']
        self.val_rows = [row for row in rows if row['split'] == 'val']
        if not self.train_rows or not self.val_rows:
            raise ValueError('Both train and validation data are required')
        if {row['group_id'] for row in self.train_rows} & {row['group_id'] for row in self.val_rows}:
            raise ValueError('Training/validation SID leakage')
        self.weights, self.counts = task_weights(self.train_rows, self.tasks)
        self.weights = {task: weight.to(self.device) for task, weight in self.weights.items()}
        weights_path = config['models'][model_name]
        if weights_path is not None:
            weights_path = self.root / weights_path
        backbone = create_backbone(model_name, weights_path, int(config['feature_dim']), pretrained=weights_path is not None)
        self.model = TongueTransferModel(backbone, {task: len(spec['classes']) for task, spec in self.tasks.items()}, config['dropout']).to(self.device)
        source_digest = None
        if stage == 'constitution':
            if source_checkpoint is None:
                raise ValueError('Constitution stage requires a phenotype-pretrained checkpoint')
            source = torch.load(source_checkpoint, map_location='cpu', weights_only=True)
            if source['stage'] != 'phenotype' or source['model_name'] != model_name:
                raise ValueError('Wrong source stage or backbone architecture')
            if source['smoke_test'] != smoke:
                raise ValueError('Smoke and formal checkpoints must not be mixed')
            if source['data_manifest_sha256'] != metadata['manifest_sha256']:
                raise ValueError('Source phenotype split differs from the current frozen split')
            self.model.backbone.load_state_dict(source['backbone_state'], strict=True)
            source_digest = file_digest(source_checkpoint)
            del source
        self.fingerprint = signature({'config': config, 'model': model_name, 'stage': stage,
                                      'data': metadata, 'source_checkpoint_sha256': source_digest, 'smoke': smoke,
                                      'imagenet_sha256': file_digest(weights_path) if weights_path else None})
        self.metadata = {'model_name': model_name, 'stage': stage, 'task_definitions': self.tasks,
                         'train_samples': len(self.train_rows), 'val_samples': len(self.val_rows),
                         'train_class_counts': self.counts, 'class_weight_source': 'train_only',
                         'source_checkpoint': str(source_checkpoint) if source_checkpoint else None,
                         'source_checkpoint_sha256': source_digest, 'backbone_info': backbone.describe(),
                         'initialization': 'phenotype_backbone_with_new_head' if stage == 'constitution' else 'imagenet_backbone_with_new_heads',
                         'data_manifest_sha256': metadata['manifest_sha256'], 'fingerprint': self.fingerprint,
                         'precision_training': None, 'precision_validation': 'fp32', 'smoke_test': smoke,
                         'input_pipeline': 'original_image', 'test_evaluated': False}
        self.metadata['environment'] = {'torch': str(torch.__version__), 'cuda': torch.version.cuda,
                                        'device': str(self.device), 'cpu_threads': torch.get_num_threads(),
                                        'gpu': torch.cuda.get_device_name(self.device) if self.device.type == 'cuda' else None}
        self.precision = PrecisionPolicy(self.training['precision'], self.device)
        self.metadata['precision_training'] = self.precision.mode
        self.optimizer = torch.optim.AdamW(self.model.parameter_groups(self.training['backbone_lr'], self.training[f'{stage}_head_lr']),
                                          weight_decay=self.training['weight_decay'])
        minimum = float(self.training['cosine_min_ratio'])
        if not 0 <= minimum <= 1:
            raise ValueError('cosine_min_ratio must be in [0, 1]')
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda epoch: minimum + (1 - minimum) * .5 * (1 + math.cos(math.pi * min(epoch, self.epochs) / self.epochs)))
        self.history, self.best_score, self.best_epoch, self.start_epoch = [], -1., 0, 1
        self.metadata['warmup_epochs'] = 0 if smoke else int(self.training['warmup_epochs'])
        self.train_dataset = TransferDataset(self.train_rows, self.task_names, config['preprocessing'], self.root, True)
        self.val_dataset = TransferDataset(self.val_rows, self.task_names, config['preprocessing'], self.root, False)
        metadata_path = self.output / 'metadata.json'
        if metadata_path.exists() and json.loads(metadata_path.read_text(encoding='utf-8'))['fingerprint'] != self.fingerprint:
            raise ValueError('Existing stage output belongs to another experiment')
        atomic_json(metadata_path, self.metadata)

    def load_resume(self, path):
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['fingerprint'] != self.fingerprint:
            raise ValueError('Resume checkpoint does not match the configuration and frozen data')
        self.model.load_state_dict(state['model_state'], strict=True)
        self.optimizer.load_state_dict(state['optimizer_state'])
        self.scheduler.load_state_dict(state['scheduler_state'])
        self.precision.scaler.load_state_dict(state['scaler_state'])
        self.history, self.best_score, self.best_epoch = state['history'], state['best_score'], state['best_epoch']
        self.start_epoch = state['epoch'] + 1
        # An OOM may occur after a newer best file was written. Restore the best
        # belonging to this atomic optimizer snapshot before replaying epochs.
        self._save_state(state['best_checkpoint'], self.output / 'best.pt')
        del state

    @staticmethod
    def _save_state(state, destination):
        temporary = destination.with_suffix('.tmp')
        torch.save(state, temporary)
        temporary.replace(destination)

    def checkpoint(self, epoch, resumable):
        state = {**self.metadata, 'epoch': epoch, 'model_state': self.model.state_dict(),
                 'backbone_state': self.model.backbone.state_dict(), 'metrics': self.history[-1],
                 'best_score': self.best_score, 'best_epoch': self.best_epoch,
                 'batch_size': self.batch_size, 'history': self.history}
        if resumable:
            state.update(optimizer_state=self.optimizer.state_dict(), scheduler_state=self.scheduler.state_dict(),
                         scaler_state=self.precision.scaler.state_dict(),
                         best_checkpoint=torch.load(self.output / 'best.pt', map_location='cpu', weights_only=True))
        destination = self.output / ('resume.pt' if resumable else 'best.pt')
        self._save_state(state, destination)

    def run_epoch(self, training, max_batches=None, export_predictions=False):
        dataset = self.train_dataset if training else self.val_dataset
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=training, num_workers=self.training['num_workers'])
        self.model.train(training)
        if training:
            self.model.set_warmup(self.current_epoch <= self.metadata['warmup_epochs'])
        labels = {task: [] for task in self.task_names}
        probabilities = {task: [] for task in self.task_names}
        numerators, denominators = dict.fromkeys(self.task_names, 0.), dict.fromkeys(self.task_names, 0.)
        records, samples = [], 0
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            image, target = batch['image'].to(self.device), batch['targets'].to(self.device)
            if training:
                self.optimizer.zero_grad(set_to_none=True)
                with self.precision.autocast():
                    outputs = self.model(image)
                    loss = masked_task_loss(outputs, target, self.task_names, self.weights)
                self.precision.step(loss, self.optimizer, self.model.parameters(), self.training['grad_clip_norm'])
            else:
                with torch.no_grad():
                    outputs = self.model(image)
            samples += len(image)
            with torch.no_grad():
                for index, task in enumerate(self.task_names):
                    valid = target[:, index] >= 0
                    logits = outputs[task].detach().float()
                    if not torch.isfinite(logits).all():
                        raise FloatingPointError(f'Non-finite logits for {task}')
                    probability = torch.softmax(logits, 1).cpu().numpy()
                    truth = target[:, index]
                    if valid.any():
                        numerators[task] += float(nn.functional.cross_entropy(logits[valid], truth[valid], weight=self.weights[task], reduction='sum'))
                        denominators[task] += float(self.weights[task][truth[valid]].sum())
                    for row_index in valid.nonzero(as_tuple=False).flatten().tolist():
                        value = int(truth[row_index])
                        labels[task].append(value)
                        probabilities[task].append(probability[row_index].tolist())
                        if export_predictions:
                            records.append({'image_id': batch['image_id'][row_index], 'task': task, 'target': value,
                                            'prediction': int(probability[row_index].argmax()),
                                            **{f'probability_{class_index}': float(number) for class_index, number in enumerate(probability[row_index])}})
        metrics = {task: probability_metrics(labels[task], probabilities[task], self.tasks[task]['classes'])
                   for task in self.task_names if labels[task]}
        if not metrics:
            raise ValueError('No observed target labels were evaluated')
        losses = [numerators[task] / denominators[task] for task in self.task_names if denominators[task] > 0]
        result = {'num_samples': samples, 'loss': float(np.mean(losses)),
                  'macro_f1': float(np.mean([item['macro_f1'] for item in metrics.values()])), 'tasks': metrics}
        if not math.isfinite(result['loss']):
            raise FloatingPointError('Non-finite epoch loss')
        return result, records

    def evaluate_best(self):
        checkpoint = torch.load(self.output / 'best.pt', map_location='cpu', weights_only=True)
        if checkpoint['fingerprint'] != self.fingerprint:
            raise ValueError('Best checkpoint fingerprint mismatch')
        self.model.load_state_dict(checkpoint['model_state'], strict=True)
        metrics, records = self.run_epoch(False, export_predictions=True)
        if not self.smoke and metrics['tasks'] != checkpoint['metrics']['val']['tasks']:
            raise AssertionError('Reloaded best checkpoint does not reproduce validation metrics')
        fieldnames = ['image_id', 'task', 'target', 'prediction'] + [f'probability_{index}' for index in range(max(len(spec['classes']) for spec in self.tasks.values()))]
        with (self.output / 'val_predictions.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        atomic_json(self.output / 'evaluation.json', {**self.metadata, 'status': 'completed', 'epoch': checkpoint['epoch'],
                                                    'metrics': metrics, 'checkpoint_reloaded': True})
        return metrics

    def fit(self):
        started = time.perf_counter()
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        for epoch in range(self.start_epoch, self.epochs + 1):
            self.current_epoch = epoch
            seed_all(int(self.config['seed']) + epoch)
            train, _ = self.run_epoch(True, 1 if self.smoke else None)
            val, _ = self.run_epoch(False, 1 if self.smoke else None)
            self.history.append({'epoch': epoch, 'train': train, 'val': val, 'batch_size': self.batch_size})
            self.scheduler.step()
            if val['macro_f1'] > self.best_score:
                self.best_score, self.best_epoch = val['macro_f1'], epoch
                self.checkpoint(epoch, False)
            if epoch % int(self.training['resume_interval']) == 0 or epoch == self.epochs:
                self.checkpoint(epoch, True)
            atomic_json(self.output / 'progress.json', {**self.metadata, 'status': 'running', 'epoch': epoch,
                                                      'epochs': self.epochs, 'best_epoch': self.best_epoch,
                                                      'best_macro_f1': self.best_score, 'batch_size': self.batch_size,
                                                      'latest': self.history[-1], 'seconds_this_process': time.perf_counter() - started})
            print(json.dumps({'model': self.model_name, 'stage': self.stage, 'epoch': epoch, 'epochs': self.epochs,
                              'best_macro_f1': self.best_score, 'val_macro_f1': val['macro_f1']}), flush=True)
        evaluation = self.evaluate_best()
        report = {**self.metadata, 'status': 'completed', 'epochs': self.epochs, 'best_epoch': self.best_epoch,
                  'best_macro_f1': self.best_score, 'batch_size': self.batch_size, 'history': self.history,
                  'evaluation': evaluation, 'seconds_this_process': time.perf_counter() - started,
                  'peak_cuda_memory_bytes': torch.cuda.max_memory_allocated() if self.device.type == 'cuda' else None}
        atomic_json(self.output / 'report.json', report)
        atomic_json(self.output / 'progress.json', {**report, 'history': None})
        return report
