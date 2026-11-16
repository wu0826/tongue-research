"""Verified trial continuation and isolated full-length source-native experiments."""
import copy
import csv
import gc
import json
from pathlib import Path
import shutil

import torch
import yaml

from datasets.independent_tongue import load_independent_config
from datasets.tonguexpert import file_digest
from .independent_tongue import IndependentTrainer
from .transfer_trainer import atomic_json


def validate_promotion_settings(trial, formal):
    for key in ('mixed_config', 'seed', 'models', 'sources', 'data_dir', 'equal_samples', 'preprocessing'):
        if trial[key] != formal[key]:
            raise ValueError(f'Trial continuation would change {key}')
    left, right = dict(trial['training']), dict(formal['training'])
    left.pop('epochs')
    right.pop('epochs')
    if left != right or trial['training']['epochs'] != 3 or formal['training']['epochs'] != 100:
        raise ValueError('Continuation requires identical optimization and 100-epoch scheduler settings')


def load_formal_config(path, root, batch_size=None):
    root = Path(root)
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if config['scope'] != 'independent_sources_formal' or config['training_enabled'] is not True:
        raise ValueError('Independent formal training is not enabled')
    trial, mixed, baseline, policy = load_independent_config(root / config['trial_config'], root)
    validate_promotion_settings(trial, config)
    audit = json.loads((root / trial['output_dir'] / 'independent_verification.json').read_text(encoding='utf-8'))
    expected = {(model, source) for model in config['models'] for source in config['sources']}
    if (audit['status'] != 'passed' or audit['test_evaluated'] or
            audit['config_sha256'] != file_digest(root / config['trial_config']) or
            {(row['model'], row['source']) for row in audit['checks'] if row['status'] == 'passed'} != expected):
        raise ValueError('All eight physical-batch8 trials must pass independent verification first')
    if batch_size is not None:
        if batch_size not in (1, 2, 4, 8):
            raise ValueError('Unsupported automatic memory fallback batch')
        config = copy.deepcopy(config)
        config['training']['batch_size'] = batch_size
    config['formal_implementation_sha256'] = {name: file_digest(root / name)
        for name in ('trainers/independent_formal.py', 'scripts/run_independent_dataset_training.py')}
    return config, mixed, baseline, policy, trial, audit


class IndependentFormalTrainer(IndependentTrainer):
    PROVENANCE = ('promoted_trial_epochs', 'promoted_trial_seconds', 'promoted_trial_peak_cuda_bytes', 'trial_resume_sha256')

    def __init__(self, config, mixed, baseline, policy, root, model, source, output, device=None):
        metadata_path = Path(output) / 'metadata.json'
        prior = json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.exists() else {}
        super().__init__(config, mixed, baseline, policy, root, model, source, output, device)
        self.stage = 'independent_source_formal'
        self.metadata.update(stage=self.stage, capacity_trial_only=False, planned_epochs=100,
                             requested_batch_size=8, promoted_trial_epochs=0,
                             formal_implementation_sha256=config.get('formal_implementation_sha256', {}))
        self.metadata.update({key: prior[key] for key in self.PROVENANCE if key in prior})
        atomic_json(self.output / 'metadata.json', self.metadata)

    def promote_trial(self, trial_config, audit):
        validate_promotion_settings(trial_config, self.config)
        record = next(row for row in audit['checks'] if row['model'] == self.model_name and row['source'] == self.source)
        directory = self.root / trial_config['output_dir'] / self.model_name / self.source
        for name in ('report', 'resume', 'best'):
            suffix = '.json' if name == 'report' else '.pt'
            if file_digest(directory / (name + suffix)) != record[name + '_sha256']:
                raise ValueError('Verified trial artifact changed before continuation')
        report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
        if (report['source_initial_model_sha256'] != self.metadata['source_initial_model_sha256'] or
                report['data_manifest_sha256'] != self.metadata['data_manifest_sha256']):
            raise ValueError('Trial and formal initial state or source cohort differs')
        state = torch.load(directory / 'resume.pt', map_location='cpu', weights_only=True)
        if state['fingerprint'] != record['fingerprint'] or state['epoch'] != 3:
            raise ValueError('Wrong verified trial checkpoint')
        self.model.load_state_dict(state['model_state'], strict=True)
        self.optimizer.load_state_dict(state['optimizer_state'])
        self.scheduler.load_state_dict(state['scheduler_state'])
        self.precision.scaler.load_state_dict(state['scaler_state'])
        self.history, self.best_score, self.best_epoch = state['history'], state['best_score'], state['best_epoch']
        self.start_epoch = state['epoch'] + 1
        self.metadata.update(promoted_trial_epochs=3, promoted_trial_seconds=report['seconds_this_process'],
                             promoted_trial_peak_cuda_bytes=report['peak_cuda_memory_bytes'], trial_resume_sha256=record['resume_sha256'])
        best = torch.load(directory / 'best.pt', map_location='cpu', weights_only=True)
        best.update(self.metadata)
        self._save_state(best, self.output / 'best.pt')
        self.checkpoint(3, True)
        atomic_json(self.output / 'metadata.json', self.metadata)
        del state, best
        gc.collect()

    def checkpoint(self, epoch, resumable):
        super().checkpoint(epoch, resumable)
        if resumable and epoch in self.config['checkpoints']:
            for source, destination in [('resume.pt', f'epoch{epoch:03d}.pt'), ('best.pt', f'best_upto{epoch:03d}.pt')]:
                target = self.output / destination
                temporary = target.with_suffix('.copy.tmp')
                shutil.copyfile(self.output / source, temporary)
                temporary.replace(target)

    def fit(self):
        report = super().fit()
        snapshots = {}
        for budget in self.config['checkpoints']:
            for prefix in ('epoch', 'best_upto'):
                name = f'{prefix}{budget:03d}'
                path = self.output / (name + '.pt')
                state = torch.load(path, map_location='cpu', weights_only=True)
                if state['fingerprint'] != self.fingerprint:
                    raise ValueError('Formal budget checkpoint provenance mismatch')
                self.model.load_state_dict(state['model_state'], strict=True)
                metrics, predictions = self.run_epoch(False, export_predictions=True)
                import math
                if metrics['tasks'] != state['metrics']['val']['tasks'] or not math.isclose(metrics['loss'], state['metrics']['val']['loss'], rel_tol=1e-6, abs_tol=1e-6):
                    raise ValueError('Formal budget checkpoint validation differs')
                if predictions:
                    fields = ['image_id', 'task', 'target'] + [f'probability_{i}' for i in range(max(len(t['classes']) for t in self.tasks.values()))]
                    with (self.output / (name + '_predictions.csv')).open('w', encoding='utf-8', newline='') as handle:
                        writer = csv.DictWriter(handle, fieldnames=fields)
                        writer.writeheader()
                        writer.writerows(predictions)
                snapshots[name] = {'selected_epoch': state['epoch'], 'metrics': metrics, 'checkpoint_sha256': file_digest(path)}
                del state
                gc.collect()
        report.update(snapshots=snapshots, trajectory_seconds=report['seconds_this_process'] + self.metadata.get('promoted_trial_seconds', 0),
                      trajectory_peak_cuda_memory_bytes=max(report['peak_cuda_memory_bytes'] or 0, self.metadata.get('promoted_trial_peak_cuda_bytes') or 0))
        atomic_json(self.output / 'report.json', report)
        return report
