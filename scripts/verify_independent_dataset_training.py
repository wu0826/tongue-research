"""Independent source-native validation audit of all full-length budget checkpoints."""
import argparse
import csv
import gc
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.independent_tongue import prepare_independent_data
from datasets.mixed_tongue import TONGUEXPERT
from datasets.splits import image_hashes
from datasets.tonguexpert import file_digest
from evaluators.probability_metrics import probability_metrics
from trainers.independent_formal import load_formal_config, IndependentFormalTrainer
from trainers.transfer_trainer import atomic_json, signature

METRICS = {'ACC': 'accuracy', 'AUC': 'auc', 'Precision': 'precision', 'Recall': 'recall', 'F1-score': 'macro_f1'}


def verify(path):
    config, mixed, baseline, policy, trial, audit = load_formal_config(path, ROOT)
    rows, metadata = prepare_independent_data(config, mixed, baseline, ROOT)
    for row in rows:
        if image_hashes(ROOT / row['image_path']) != (row['sha256'], row['pixel_sha256']):
            raise ValueError('An image changed after the equal source cohort was frozen')
    output = ROOT / config['output_dir']
    checks, scores = [], []
    for model in config['models']:
        pair = json.loads((output / model / 'pair_result.json').read_text(encoding='utf-8'))
        if pair['status'] != 'completed' or pair['test_evaluated']:
            raise ValueError('A formal independent source pair is incomplete')
        initial = None
        for source in config['sources']:
            directory = ROOT / pair['groups'][source]
            current, mixed, baseline, policy, _, _ = load_formal_config(path, ROOT, pair['batch_size'])
            report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
            if (report['epochs'] != 100 or report['capacity_trial_only'] or report['batch_size'] != pair['batch_size'] or
                    report['test_evaluated'] or report['image_size'] != [336, 336] or
                    [row['epoch'] for row in report['history']] != list(range(1, 101))):
                raise ValueError('Formal training did not complete the registered workload')
            identifiers = sorted(row['sample_id'] for row in rows if row['source_dataset'] == source and row['split'] == 'train')
            steps = math.ceil(1284 / pair['batch_size'])
            for entry in report['history']:
                if (entry['train']['num_samples'] != 1284 or entry['train']['unique_images'] != 1284 or
                        entry['train']['optimizer_steps'] != steps or entry['val']['num_samples'] != 143 or
                        entry['train']['exposure_sha256'] != signature(identifiers) or
                        entry['train']['source_dataset'] != source or not math.isfinite(entry['train']['loss']) or
                        not math.isfinite(entry['val']['loss'])):
                    raise ValueError('Formal source exposure, updates, or finite losses differ')
            if pair['batch_size'] == 8:
                trial_report = json.loads((ROOT / trial['output_dir'] / model / source / 'report.json').read_text(encoding='utf-8'))
                if report['promoted_trial_epochs'] != 3 or report['history'][:3] != trial_report['history']:
                    raise ValueError('The verified trial trajectory was not preserved')
            elif report['promoted_trial_epochs']:
                raise ValueError('A changed-batch fallback incorrectly reused the trial trajectory')
            trainer = IndependentFormalTrainer(current, mixed, baseline, policy, ROOT, model, source,
                                                output / 'independent_verification' / model / source)
            if (trainer.fingerprint != report['fingerprint'] or
                    trainer.metadata['source_initial_model_sha256'] != report['source_initial_model_sha256']):
                raise ValueError('Formal training implementation or configuration changed')
            if initial is not None and initial != report['source_initial_model_sha256']:
                raise ValueError('Formal source initial states differ')
            initial = report['source_initial_model_sha256']
            for budget in (20, 100):
                for prefix in ('epoch', 'best_upto'):
                    name = f'{prefix}{budget:03d}'
                    checkpoint_path = directory / (name + '.pt')
                    saved = report['snapshots'][name]
                    if file_digest(checkpoint_path) != saved['checkpoint_sha256']:
                        raise ValueError('Formal budget checkpoint changed')
                    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
                    if state['fingerprint'] != report['fingerprint'] or state['epoch'] > budget:
                        raise ValueError('Wrong checkpoint provenance or budget')
                    if prefix == 'epoch':
                        projection_id = state['optimizer_state']['param_groups'][1]['params'][0]
                        if (state['epoch'] != budget or state['scheduler_state']['last_epoch'] != budget or
                                int(state['optimizer_state']['state'][projection_id]['step']) != steps * budget):
                            raise ValueError('Actual optimizer or continuous scheduler state differs')
                    else:
                        best = max(entry['val']['macro_f1'] if source == TONGUEXPERT else -entry['val']['loss']
                                   for entry in report['history'][:budget])
                        actual = state['metrics']['val']['macro_f1'] if source == TONGUEXPERT else -state['metrics']['val']['loss']
                        if best != actual:
                            raise ValueError('Source-native best selection is incorrect')
                    if any(not torch.equal(value, state['model_state'][key]) for key, value in trainer.inactive_initial.items()):
                        raise ValueError('An inactive head was updated')
                    trainer.model.load_state_dict(state['model_state'], strict=True)
                    fresh, _ = trainer.run_epoch(False)
                    if fresh['tasks'] != saved['metrics']['tasks'] or not math.isclose(fresh['loss'], saved['metrics']['loss'], rel_tol=1e-6, abs_tol=1e-6):
                        raise ValueError('Fresh FP32 inference differs from formal budget validation')
                    if source == TONGUEXPERT:
                        with (directory / (name + '_predictions.csv')).open(encoding='utf-8') as handle:
                            predictions = list(csv.DictReader(handle))
                        known = {(row['sample_id'], task): int(row[task]) for row in rows if row['source_dataset'] == source and row['split'] == 'val'
                                 for task in baseline['tasks'] if int(row[task]) >= 0}
                        if len(predictions) != len(known) or {(row['image_id'], row['task']): int(row['target']) for row in predictions} != known:
                            raise ValueError('Frozen sparse targets were not covered exactly')
                        for task, spec in baseline['tasks'].items():
                            subset = [row for row in predictions if row['task'] == task]
                            values = probability_metrics([int(row['target']) for row in subset],
                                [[float(row[f'probability_{i}']) for i in range(len(spec['classes']))] for row in subset], spec['classes'])
                            if values != fresh['tasks'][task]:
                                raise ValueError('CSV probabilities do not reproduce formal classification metrics')
                    elif fresh['tasks'] or fresh['macro_f1'] is not None:
                        raise ValueError('Native-only source was assigned unsupported TE metrics')
                    means = {label: sum(task[key] for task in fresh['tasks'].values()) / len(fresh['tasks'])
                             if fresh['tasks'] and all(task[key] is not None for task in fresh['tasks'].values()) else None
                             for label, key in METRICS.items()}
                    scores.append({'model': model, 'source': source, 'budget': budget, 'checkpoint_type': prefix,
                                   'selected_epoch': state['epoch'], **means,
                                   'native_positive_val_loss': fresh['native_auxiliary']['mean_positive_set_loss']})
                    del state
                    gc.collect()
            checks.append({'model': model, 'source': source, 'status': 'passed', 'epochs': 100, 'batch_size': pair['batch_size'],
                           'updates_per_epoch': steps, 'equal_samples': {'train': 1284, 'val': 143},
                           'snapshots_verified': 4, 'fresh_fp32_inference_reproduced': True,
                           'trial_continuation_verified': pair['batch_size'] == 8, 'test_evaluated': False})
            del trainer
            gc.collect()
            torch.cuda.empty_cache()
    with (output / 'checkpoint_metrics.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    result = {'status': 'passed', 'checks': checks, 'scores': scores, 'data_metadata': metadata,
              'image_contents_verified_after_training': len(rows),
              'same_task_cross_dataset_ranking_available': False, 'single_seed_exploratory': True, 'test_evaluated': False}
    atomic_json(output / 'independent_verification.json', result)
    print(json.dumps({'status': 'passed', 'groups': len(checks), 'snapshots': len(scores), 'test_evaluated': False}))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/independent_formal336_v1.yaml')
    verify(parser.parse_args().config)
