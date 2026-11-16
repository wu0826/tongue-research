"""Independently audit paired exposures and reproduce every budget checkpoint on val only."""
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
from datasets.mixed_tongue import read_csv, TONGUEXPERT, SHEZHEN
from datasets.source_comparison import load_comparison_config, prepare_comparison_data, id_digest
from datasets.tonguexpert import file_digest
from evaluators.probability_metrics import probability_metrics
from trainers.source_comparison import SourceComparisonTrainer, model_digest
from trainers.transfer_trainer import atomic_json
from scripts.run_mixed_tongue_comparison import canonical_snapshot

PROFILES = {'A': ROOT / 'configs/comparison_te_only_v1.yaml', 'B': ROOT / 'configs/comparison_te_shezhen_v1.yaml'}
METRICS = {'ACC': 'accuracy', 'AUC': 'auc', 'Precision': 'precision', 'Recall': 'recall', 'F1-score': 'macro_f1'}


def mean_metrics(tasks):
    return {label: sum(values[key] for values in tasks.values()) / len(tasks)
            if all(values[key] is not None for values in tasks.values()) else None for label, key in METRICS.items()}


def verify(models=None):
    config, baseline, policy, plan = load_comparison_config(PROFILES['B'], ROOT)
    metadata = prepare_comparison_data(config, baseline, plan, ROOT)
    data_dir, output = ROOT / plan['data_dir'], ROOT / plan['output_dir']
    all_rows = read_csv(data_dir / 'B_manifest.csv')
    known = {(row['sample_id'], task): int(row[task]) for row in all_rows
             if row['source_dataset'] == TONGUEXPERT and row['split'] == 'val'
             for task in baseline['tasks'] if int(row[task]) >= 0}
    checks, scores, task_scores, pair_differences = [], [], [], []
    for model in models or plan['models']:
        for seed in plan['seeds']:
            pair_dir = output / model / f'seed{seed}'
            pair = json.loads((pair_dir / 'pair_result.json').read_text(encoding='utf-8'))
            if pair['status'] != 'completed' or pair['test_evaluated']:
                raise ValueError('Pair is incomplete or test was used')
            initial = torch.load(pair_dir / 'initialization/initial_state.pt', map_location='cpu', weights_only=True)
            initial_hash = model_digest(initial['model_state'])
            if initial_hash != initial['model_sha256']:
                raise ValueError('Common initial checkpoint changed')
            initial_auxiliary = {key: value for key, value in initial['model_state'].items()
                                 if key.startswith(('queries.', 'native_'))}
            del initial
            exposure, pair_scores = {}, {}
            for group in ('A', 'B'):
                directory = ROOT / pair['groups'][group]
                current, _, _, _ = load_comparison_config(PROFILES[group], ROOT, seed, pair['microbatch'])
                saved = json.loads((directory / 'config_snapshot.json').read_text(encoding='utf-8'))
                if saved != canonical_snapshot(current, baseline, policy):
                    raise ValueError('Paired training configuration or implementation changed')
                report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
                if (report['status'] != 'completed' or report['epochs'] != 100 or report['source_group'] != group or
                        report['common_initial_model_sha256'] != initial_hash or report['test_evaluated'] or
                        report['physical_microbatch_size'] != pair['microbatch']):
                    raise ValueError('Paired report metadata mismatch')
                if [item['epoch'] for item in report['history']] != list(range(1, 101)):
                    raise ValueError('Training did not complete every registered epoch')
                for entry in report['history']:
                    epoch = entry['epoch']
                    schedule_path = data_dir / f'seed{seed}/epoch{epoch:03d}.json'
                    schedule = json.loads(schedule_path.read_text(encoding='utf-8'))
                    te = [identifier for slot in schedule['batches'] for identifier in slot['primary']]
                    native = [identifier for slot in schedule['batches'] for identifier in slot['native']] if group == 'B' else []
                    train = entry['train']
                    if (train['optimizer_steps'] != 354 or train['primary_images'] != 1284 or
                            train['num_samples'] != len(te) + len(native) or
                            train['primary_exposure_sha256'] != id_digest(te) or train['native_exposure_sha256'] != id_digest(native) or
                            train['plan_sha256'] != file_digest(schedule_path) or train['native_auxiliary']['images'] != len(native)):
                        raise ValueError('Training exposure/update counts do not match paired schedule')
                    if entry['val']['num_samples'] != (300 if group == 'B' else 143):
                        raise ValueError('Validation omitted samples')
                    if not math.isfinite(train['loss']) or not math.isfinite(entry['val']['loss']):
                        raise FloatingPointError('Non-finite comparison history')
                exposure[group] = [item['train']['primary_exposure_sha256'] for item in report['history']]
                trainer = SourceComparisonTrainer(current, baseline, policy, ROOT, model,
                    output / 'independent_verification' / model / f'seed{seed}' / group, pair_dir / 'initialization')
                if trainer.fingerprint != report['fingerprint']:
                    raise ValueError('Fresh evaluator is not the trained experiment')
                if trainer.counts != report['train_class_counts']:
                    raise ValueError('Class weights were not derived from the frozen primary train set')
                for budget in (20, 100):
                    for prefix in ('epoch', 'best_upto'):
                        name = f'{prefix}{budget:03d}'
                        saved_result = report['snapshots'][name]
                        path = directory / (name + '.pt')
                        if file_digest(path) != saved_result['checkpoint_sha256']:
                            raise ValueError('Budget checkpoint changed')
                        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
                        if checkpoint['fingerprint'] != report['fingerprint'] or checkpoint['epoch'] > budget:
                            raise ValueError('Wrong checkpoint provenance or budget')
                        if prefix == 'epoch':
                            if checkpoint['epoch'] != budget or checkpoint['scheduler_state']['last_epoch'] != budget:
                                raise ValueError('Fixed epoch or continuous scheduler state differs')
                            projection_id = checkpoint['optimizer_state']['param_groups'][1]['params'][0]
                            if int(checkpoint['optimizer_state']['state'][projection_id]['step']) != 354 * budget:
                                raise ValueError('Actual projection optimizer updates differ from the paired budget')
                        else:
                            expected = max(item['val']['macro_f1'] for item in report['history'][:budget])
                            if checkpoint['metrics']['val']['macro_f1'] != expected:
                                raise ValueError('Best-within-budget checkpoint selection is incorrect')
                        auxiliary_changed = any(not torch.equal(value, checkpoint['model_state'][key])
                                                for key, value in initial_auxiliary.items())
                        if group == 'A' and auxiliary_changed:
                            raise ValueError('Disabled auxiliary head was updated in group A')
                        if group == 'B' and not auxiliary_changed:
                            raise ValueError('Enabled auxiliary head never learned from the new source')
                        with (directory / (name + '_predictions.csv')).open(encoding='utf-8') as handle:
                            predictions = list(csv.DictReader(handle))
                        targets = {(row['image_id'], row['task']): int(row['target']) for row in predictions}
                        if len(targets) != len(predictions) or targets != known:
                            raise ValueError('Snapshot predictions do not cover all frozen known targets')
                        for task, spec in baseline['tasks'].items():
                            subset = [row for row in predictions if row['task'] == task]
                            values = probability_metrics([int(row['target']) for row in subset],
                                [[float(row[f'probability_{index}']) for index in range(len(spec['classes']))] for row in subset], spec['classes'])
                            if values != saved_result['metrics']['tasks'][task]:
                                raise ValueError('Snapshot probabilities do not reproduce the reported metrics')
                            task_scores.append({'model': model, 'group': group, 'seed': seed, 'budget': budget,
                                                'checkpoint_type': prefix, 'task': task,
                                                **{label: values[key] for label, key in METRICS.items()}, 'known_targets': values['num_targets']})
                        trainer.model.load_state_dict(checkpoint['model_state'], strict=True)
                        fresh, _ = trainer.run_epoch(False)
                        if fresh['tasks'] != saved_result['metrics']['tasks']:
                            raise ValueError('Fresh FP32 snapshot inference differs')
                        native_loss = saved_result['metrics']['native_auxiliary']['mean_positive_set_loss']
                        if group == 'B' and not math.isclose(fresh['native_auxiliary']['mean_positive_set_loss'], native_loss, rel_tol=1e-6, abs_tol=1e-6):
                            raise ValueError('Native validation loss is not reproducible')
                        average = mean_metrics(fresh['tasks'])
                        scores.append({'model': model, 'group': group, 'seed': seed, 'budget': budget, 'checkpoint_type': prefix,
                                       'selected_epoch': checkpoint['epoch'], **average, 'native_val_loss': native_loss})
                        pair_scores[(group, budget, prefix)] = average
                        del checkpoint
                        gc.collect()
                checks.append({'model': model, 'group': group, 'seed': seed, 'status': 'passed', 'epochs': 100,
                               'updates_per_epoch': 354, 'all_exposures_verified': True, 'snapshots_verified': 4,
                               'known_primary_val_targets': len(known), 'fresh_checkpoint_inference_reproduced': True,
                               'train_only_class_counts_verified': True, 'actual_optimizer_steps_verified': True,
                               'disabled_auxiliary_unchanged': True if group == 'A' else None,
                               'enabled_auxiliary_changed': True if group == 'B' else None,
                               'initial_model_sha256': initial_hash, 'microbatch': pair['microbatch'], 'test_evaluated': False})
                del trainer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if exposure['A'] != exposure['B']:
                raise ValueError('A/B primary exposure differs')
            for budget in (20, 100):
                for prefix in ('epoch', 'best_upto'):
                    left, right = pair_scores[('A', budget, prefix)], pair_scores[('B', budget, prefix)]
                    pair_differences.append({'model': model, 'seed': seed, 'budget': budget, 'checkpoint_type': prefix,
                                             **{f'delta_{key}': right[key] - left[key] if right[key] is not None and left[key] is not None else None for key in METRICS}})
    for name, rows in [('checkpoint_metrics', scores), ('task_metrics', task_scores), ('source_differences', pair_differences)]:
        with (output / (name + '.csv')).open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    result = {'status': 'passed', 'checks': checks, 'data_manifest_sha256': metadata['parent_manifest_sha256'],
              'test_evaluated': False, 'single_seed_exploratory': True, 'scores': scores, 'source_differences': pair_differences}
    atomic_json(output / 'independent_verification.json', result)
    print(json.dumps({'status': 'passed', 'verified_groups': len(checks), 'verified_snapshots': len(scores), 'test_evaluated': False}))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+')
    verify(parser.parse_args().models)
