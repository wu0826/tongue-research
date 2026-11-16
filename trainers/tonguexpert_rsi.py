"""Source-pure categorical trainer; immutable terminal-budget RSI comparisons."""
import copy
import csv
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from datasets.tonguexpert_rsi import RSIDataset, assert_disjoint, atomic_json, digest, write_csv
from evaluators.tonguexpert_rsi import aggregate
from evaluators.probability_metrics import probability_metrics
from models.tongue_transfer import TongueTransferModel, create_backbone
from models.independent_tongue import adapt_vit_resolution
from trainers.precision import PrecisionPolicy
from trainers.source_comparison import model_digest
from trainers.transfer_trainer import seed_all, task_weights


def build_model(config, baseline, model_name, root):
    backbone = create_backbone(model_name, Path(root) / baseline['models'][model_name], baseline['feature_dim'], pretrained=True)
    if model_name == 'vit_b_16':
        adapt_vit_resolution(backbone, config['preprocessing']['image_size'][0])
    return TongueTransferModel(backbone, {key: len(spec['classes']) for key, spec in baseline['tasks'].items()},
                               dropout=config['training']['dropout'])


def masked_ce(outputs, targets, tasks, weights, smoothing=0.):
    losses = []
    for column, task in enumerate(tasks):
        known = targets[:, column] >= 0
        if known.any():
            losses.append(F.cross_entropy(outputs[task][known].float(), targets[known, column],
                                           weight=weights[task], label_smoothing=smoothing))
    if not losses:
        raise ValueError('No observed manual labels in an entire batch')
    return torch.stack(losses).mean()


class EMA:
    def __init__(self, model, decay):
        self.model, self.decay, self.updates = copy.deepcopy(model).eval(), float(decay), 0
        self.model.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for shadow, value in zip(self.model.parameters(), model.parameters()):
            shadow.mul_(self.decay).add_(value, alpha=1 - self.decay)
        # Integer counters are copied, never interpolated. BN is recalibrated on train only at terminal evaluation.
        for shadow, value in zip(self.model.buffers(), model.buffers()):
            shadow.copy_(value)
        self.updates += 1


def save_state(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    for attempt in range(21):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 20:
                raise
            time.sleep(.05)


class RSITrainer:
    def __init__(self, config, baseline, root, train_rows, val_rows, model_name, seed, output,
                 protocol_sha, case, device=None):
        self.config, self.baseline, self.root = config, baseline, Path(root)
        self.output, self.case = Path(output), case
        self.output.mkdir(parents=True, exist_ok=True)
        self.model_name, self.seed, self.tasks = model_name, seed, baseline['tasks']
        self.train_rows, self.val_rows, self.training = train_rows, val_rows, config['training']
        assert_disjoint(train_rows, val_rows)
        if any(row['split'] != 'train' for row in train_rows) or any(row['split'] == 'test' for row in val_rows):
            raise ValueError('Reserved validation/test cannot enter training, or test enter development')
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        torch.set_num_threads(1)
        seed_all(seed)
        self.model = build_model(config, baseline, model_name, root).to(self.device)
        self.initial_sha = model_digest(self.model.state_dict())
        weights, self.counts = task_weights(train_rows, self.tasks)
        self.weights = {key: value.to(self.device) for key, value in weights.items()}
        self.precision = PrecisionPolicy(self.training['precision'], self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameter_groups(self.training['backbone_lr'], self.training['head_lr']),
                                          weight_decay=self.training['weight_decay'])
        minimum, horizon = self.training['cosine_min_ratio'], self.training['scheduler_horizon']
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer,
            lambda epoch: minimum + (1 - minimum) * .5 * (1 + math.cos(math.pi * min(epoch, horizon) / horizon)))
        self.ema = EMA(self.model, self.training['ema_decay']) if self.training['ema_decay'] else None
        self.train_dataset = RSIDataset(train_rows, self.tasks, config['preprocessing'], root, True)
        self.val_dataset = RSIDataset(val_rows, self.tasks, config['preprocessing'], root, False)
        self.pairing = {'model': model_name, 'seed': seed, 'case': case,
                        'train_ids': digest(sorted(r['sample_id'] for r in train_rows)),
                        'val_ids': digest(sorted(r['sample_id'] for r in val_rows)),
                        'initial_state': self.initial_sha, 'batch_size': self.training['batch_size']}
        self.fingerprint = digest({'protocol': protocol_sha, 'config': config, 'pairing': self.pairing})
        self.metadata = {'fingerprint': self.fingerprint, 'protocol_sha': protocol_sha, 'pairing': self.pairing,
                         'config': config, 'model': model_name, 'seed': seed, 'case': case,
                         'train_counts': self.counts, 'source': 'TonguExpertDatabase',
                         'train_samples': len(train_rows), 'val_samples': len(val_rows),
                         'precision': self.precision.mode, 'test_evaluated': False}
        if (self.output / 'metadata.json').exists():
            from datasets.tonguexpert_rsi import read_json
            if read_json(self.output / 'metadata.json')['fingerprint'] != self.fingerprint:
                raise ValueError('Cannot overwrite an experiment from a different protocol')
        atomic_json(self.output / 'metadata.json', self.metadata)
        self.start_epoch, self.current_epoch, self.best_score, self.best_epoch = 1, 0, -1., 0
        self.history, self.best_state, self.steps = [], None, 0
        self.previous_seconds, self.previous_peak, self.previous_reserved = 0., 0, 0

    def loader(self, dataset, training=False):
        generator = torch.Generator().manual_seed(self.seed + self.current_epoch)
        return DataLoader(dataset, batch_size=self.training['batch_size'], shuffle=training, drop_last=False,
                          num_workers=self.training['num_workers'], generator=generator)

    def epoch(self, training, model=None, export=False):
        model = self.model if model is None else model
        model.train(training)
        dataset = self.train_dataset if training else self.val_dataset
        labels, probabilities = {t: [] for t in self.tasks}, {t: [] for t in self.tasks}
        numerators, denominators = dict.fromkeys(self.tasks, 0.), dict.fromkeys(self.tasks, 0.)
        seen, records, steps, objective_sum = [], [], 0, 0.
        for batch in self.loader(dataset, training):
            image, target = batch['image'].to(self.device), batch['targets'].to(self.device)
            if tuple(image.shape[1:]) != (3, *self.config['preprocessing']['image_size']):
                raise ValueError('Actual input resolution differs from the frozen configuration')
            if training:
                self.optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                with self.precision.autocast() if training else torch.autocast('cpu', enabled=False):
                    outputs = model(image)
                    if training:
                        loss = masked_ce(outputs, target, self.tasks, self.weights, self.training['label_smoothing'])
                if training:
                    scale = self.precision.scaler.get_scale()
                    self.precision.step(loss, self.optimizer, model.parameters(), self.training['grad_clip_norm'])
                    if self.precision.scaler.get_scale() < scale:
                        raise FloatingPointError('AMP skipped an optimizer update')
                    objective_sum += float(loss.detach()) * len(image)
                    steps += 1
                    self.steps += 1
                    if self.ema:
                        self.ema.update(model)
            with torch.no_grad():
                for column, task in enumerate(self.tasks):
                    known = target[:, column] >= 0
                    if not known.any():
                        continue
                    logits, truth = outputs[task].detach().float()[known], target[known, column]
                    if not torch.isfinite(logits).all():
                        raise FloatingPointError('Non-finite logits')
                    # Common unsmoothed diagnostic loss, not the changed training objective.
                    numerators[task] += float(F.cross_entropy(logits, truth, weight=self.weights[task], reduction='sum'))
                    denominators[task] += float(self.weights[task][truth].sum())
                    p, y = logits.softmax(-1).cpu().tolist(), truth.cpu().tolist()
                    labels[task].extend(y)
                    probabilities[task].extend(p)
                    if export:
                        ids = [batch['image_id'][i] for i in known.nonzero(as_tuple=False).flatten().tolist()]
                        records.extend({'image_id': sid, 'task': task, 'target': value,
                                        **{f'probability_{i}': number for i, number in enumerate(prob)}}
                                       for sid, value, prob in zip(ids, y, p))
            seen.extend(batch['image_id'])
        expected = {r['sample_id'] for r in dataset.rows}
        if len(seen) != len(expected) or set(seen) != expected:
            raise ValueError('Duplicated or missing images in an epoch')
        task_metrics = {t: probability_metrics(labels[t], probabilities[t], self.tasks[t]['classes']) for t in self.tasks}
        common_loss = sum(numerators[t] / denominators[t] for t in self.tasks) / len(self.tasks)
        return {'num_samples': len(seen), 'unique_images': len(set(seen)), 'exposure_sha256': digest(sorted(seen)),
                'optimizer_steps': steps, 'loss': common_loss,
                'training_objective': objective_sum / len(seen) if training else None,
                'metrics': aggregate(task_metrics), 'tasks': task_metrics}, records

    def _snapshot(self, epoch, model=None):
        model = self.model if model is None else model
        return {**self.metadata, 'epoch': epoch, 'model_state': model.state_dict(), 'history': self.history,
                'steps': self.steps, 'evaluation_kind': 'ema_train_only_bn' if model is not self.model else 'online'}

    def resume(self, path):
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['fingerprint'] != self.fingerprint:
            raise ValueError('Incompatible resume checkpoint')
        self.model.load_state_dict(state['model_state'], strict=True)
        self.optimizer.load_state_dict(state['optimizer_state'])
        self.scheduler.load_state_dict(state['scheduler_state'])
        self.precision.scaler.load_state_dict(state['scaler_state'])
        if self.ema:
            self.ema.model.load_state_dict(state['ema_state'], strict=True)
            self.ema.updates = state['ema_updates']
        self.history, self.steps = state['history'], state['steps']
        self.start_epoch = state['epoch'] + 1
        self.best_score, self.best_epoch, self.best_state = state['best_score'], state['best_epoch'], state['best_checkpoint']
        save_state(self.output / 'best.pt', self.best_state)
        self.previous_seconds = state['recorded_seconds']
        self.previous_peak, self.previous_reserved = state['peak_allocated'], state['peak_reserved']

    @torch.no_grad()
    def recalibrate_bn(self, model):
        modules = [module for module in model.modules() if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)]
        if not modules:
            return 0
        model.eval()  # Dropout remains disabled while only BN modules learn train-only statistics.
        momenta = {module: module.momentum for module in modules}
        for module in modules:
            module.reset_running_stats()
            module.momentum = None
            module.train()
        dataset = RSIDataset(self.train_rows, self.tasks, self.config['preprocessing'], self.root, False)
        for batch in self.loader(dataset):
            model(batch['image'].to(self.device))
        for module in modules:
            module.momentum = momenta[module]
        model.eval()
        return len(dataset)

    def fit(self, stop_after=None):
        started = time.perf_counter()
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        budget = self.training['epochs']
        for epoch in range(self.start_epoch, budget + 1):
            self.current_epoch = epoch
            seed_all(self.seed + epoch)
            train, _ = self.epoch(True)
            val, _ = self.epoch(False)
            self.history.append({'epoch': epoch, 'train': train, 'val': val,
                                 'learning_rates': [group['lr'] for group in self.optimizer.param_groups]})
            self.scheduler.step()
            if val['metrics']['ACC'] > self.best_score:
                self.best_score, self.best_epoch = val['metrics']['ACC'], epoch
                save_state(self.output / 'best.pt', self._snapshot(epoch))
            peak = max(self.previous_peak, torch.cuda.max_memory_allocated() if self.device.type == 'cuda' else 0)
            reserved = max(self.previous_reserved, torch.cuda.max_memory_reserved() if self.device.type == 'cuda' else 0)
            state = self._snapshot(epoch)
            state.update(optimizer_state=self.optimizer.state_dict(), scheduler_state=self.scheduler.state_dict(),
                         scaler_state=self.precision.scaler.state_dict(), best_score=self.best_score, best_epoch=self.best_epoch,
                         best_checkpoint=torch.load(self.output / 'best.pt', map_location='cpu', weights_only=True),
                         ema_state=self.ema.model.state_dict() if self.ema else None,
                         ema_updates=self.ema.updates if self.ema else 0,
                         recorded_seconds=self.previous_seconds + time.perf_counter() - started,
                         peak_allocated=peak, peak_reserved=reserved)
            save_state(self.output / 'resume.pt', state)
            if epoch == 20:
                save_state(self.output / 'epoch020.pt', self._snapshot(epoch))
            atomic_json(self.output / 'progress.json', {'status': 'running', 'case': self.case,
                'model': self.model_name, 'seed': self.seed, 'candidate': self.config.get('candidate_id'),
                'protocol_sha': self.metadata['protocol_sha'], 'completed_epoch': epoch,
                'loss_finite': True, 'full_exposure_verified': True})
            if stop_after and epoch >= stop_after and epoch < budget:
                return {'status': 'interrupted_for_test', 'epochs': epoch}
        self.current_epoch = budget
        terminal, predictions = self.epoch(False, export=True)
        save_state(self.output / 'online_epoch100.pt', self._snapshot(budget))
        bn_samples = 0
        if self.ema:
            if self.ema.updates != self.steps:
                raise ValueError('EMA and optimizer update counts differ')
            bn_samples = self.recalibrate_bn(self.ema.model)
            terminal, predictions = self.epoch(False, self.ema.model, export=True)
        save_state(self.output / 'epoch100.pt', self._snapshot(budget, self.ema.model if self.ema else self.model))
        write_csv(self.output / 'predictions.csv', predictions)
        # Export diagnostic best separately. Never use it for candidate ranking.
        best = torch.load(self.output / 'best.pt', map_location='cpu', weights_only=True)
        self.model.load_state_dict(best['model_state'], strict=True)
        best_metrics, best_predictions = self.epoch(False, export=True)
        write_csv(self.output / 'best_predictions.csv', best_predictions)
        report = {**self.metadata, 'status': 'completed', 'epochs': budget, 'steps': self.steps, 'history': self.history,
                  'metrics': terminal['metrics'], 'tasks': terminal['tasks'], 'best_epoch': self.best_epoch,
                  'best_metrics': best_metrics['metrics'], 'best_selection': 'exploratory_online_ACC_not_primary',
                  'ema_updates': self.ema.updates if self.ema else 0, 'ema_bn_train_images': bn_samples,
                  'recorded_seconds': self.previous_seconds + time.perf_counter() - started,
                  'peak_allocated': max(self.previous_peak, torch.cuda.max_memory_allocated() if self.device.type == 'cuda' else 0),
                  'peak_reserved': max(self.previous_reserved, torch.cuda.max_memory_reserved() if self.device.type == 'cuda' else 0)}
        atomic_json(self.output / 'report.json', report)
        atomic_json(self.output / 'progress.json', {'status': 'completed', 'case': self.case})
        return report
