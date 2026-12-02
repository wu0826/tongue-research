"""Validate a locked peer-review analysis and score its holdout comparisons."""
import json
from pathlib import Path

from evaluators.tonguexpert_ensemble import (bootstrap_scores, fuse, group_weights, intervals,
                                            metrics_for)


def load_plan(path, expected_hash, manifest_hash, lock_hash, holdout, sha256, require):
    """Return the prespecified analysis after checking its cross-cohort audit."""
    path = Path(path)
    require(sha256(path) == expected_hash, 'Peer-review analysis plan SHA256 differs')
    plan = json.loads(path.read_text(encoding='utf-8'))
    require(plan['schema'] == 1 and plan['holdout_manifest_sha256'] == manifest_hash
            and plan['locked_selection_sha256'] == lock_hash, 'Peer-review analysis plan has different inputs')
    require(plan['primary'] == 'locked_ensemble_minus_baseline'
            and plan['resampling_unit'] == 'participant'
            and plan['secondary'] in ([], ['equal3_minus_locked_ensemble', 'equal3_minus_baseline']),
            'Unknown peer-review contrast or resampling unit')
    if plan['secondary']:
        require(plan['excluded_member'] == 'resnet50', 'Expected the prespecified leave-ResNet-50-out rule')

    audit_path = path.parent / plan['independence_audit']
    require(sha256(audit_path) == plan['independence_audit_sha256'], 'Independence audit SHA256 differs')
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    require(audit['holdout_manifest_sha256'] == manifest_hash
            and audit['reviewed'] is True and audit['cross_cohort_near_duplicate_count'] == 0
            and audit['prior_exposure_scope'] and audit['reference_standard_provenance'],
            'An audited prior exposure scope and reference standard are required')
    rows = holdout['rows']
    identifiers = [row.get('participant_id') for row in rows]
    require(all(isinstance(v, str) and v and v == v.strip() for v in identifiers),
            'Every holdout image requires a verified pseudonymous participant ID')
    for field in ('participant_id', 'sha256', 'pixel_sha256'):
        prior = audit['prior_exposures'][field]
        require(isinstance(prior, list) and prior and all(isinstance(v, str) and v for v in prior),
                f'Incomplete prior-exposure registry: {field}')
        require(not ({row[field] for row in rows} & set(prior)), f'Holdout overlaps prior exposure: {field}')
    participants = len(set(identifiers))
    require(participants >= 2 and audit['participant_count'] == participants and audit['image_count'] == len(rows),
            'Holdout participant or image counts differ from its audit')
    return plan


def score_locked_comparisons(probabilities, rows, tasks, config, lock, plan):
    """Compute locked contrasts from common probability tensors with shared participant draws."""
    members = lock['members']
    pools = {
        'locked_ensemble': fuse(probabilities, lock['weights']),
        'baseline': {task: values[:, members.index(config['baseline'])]
                     for task, values in probabilities.items()},
    }
    contrasts = [('locked_ensemble', 'baseline')]
    if plan['secondary']:
        indices = [i for i, name in enumerate(members) if name != plan['excluded_member']]
        if len(indices) != 3 or len(members) != 4:
            raise ValueError('The secondary contrast requires four locked and three retained members')
        pools['equal3'] = fuse({task: values[:, indices] for task, values in probabilities.items()},
                               [1 / len(indices)] * len(indices))
        contrasts.extend((('equal3', 'locked_ensemble'), ('equal3', 'baseline')))
    cohort = [{**row, 'group_id': row['participant_id']} for row in rows]
    weights = group_weights(cohort, config['bootstrap_replicates'], config['seed'])
    scores = {name: metrics_for(pool, cohort, tasks) for name, pool in pools.items()}
    boot = {name: bootstrap_scores(pool, cohort, tasks, weights) for name, pool in pools.items()}
    pairs = {}
    for candidate, baseline in contrasts:
        effects = {}
        for task in ('mean', *tasks):
            left, right = (scores[name]['mean'] if task == 'mean' else scores[name]['tasks'][task]
                           for name in (candidate, baseline))
            effects[task] = {key: left[key] - right[key] for key in scores[candidate]['mean']}
        pairs[f'{candidate}_minus_{baseline}'] = {
            'deltas': effects, 'paired_intervals': intervals(boot[candidate], boot[baseline]),
        }
    return pools, {
        'resampling_unit': 'participant', 'participants': len({row['participant_id'] for row in rows}),
        'extra_images_beyond_first_per_participant': len(rows) - len({row['participant_id'] for row in rows}),
        'scores': scores, 'intervals': {name: intervals(values) for name, values in boot.items()},
        'contrasts': pairs,
    }

