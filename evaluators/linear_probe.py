"""Frozen-representation evaluation with train-only scaling and sparse categorical heads."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .probability_metrics import probability_metrics
from trainers.source_comparison import model_digest
from trainers.transfer_trainer import masked_task_loss, seed_all


def feature_scaler(train_features, epsilon=1e-6):
    if train_features.ndim != 2 or not torch.isfinite(train_features).all():
        raise ValueError('Expected finite N x D training features')
    mean = train_features.mean(0)
    std = train_features.std(0, unbiased=False)
    # Constant training channels must not amplify a new validation value by 1/epsilon.
    scale = torch.where(std > epsilon, std, torch.ones_like(std))
    return mean, scale


def fit_probe(features, targets, tasks, config):
    features = features.detach().cpu().float()
    targets = targets.detach().cpu().long()
    if len(features) != len(targets) or targets.shape[1] != len(tasks):
        raise ValueError('Features and sparse targets differ')
    mean, scale = feature_scaler(features, config['constant_feature_epsilon'])
    normalized = (features - mean) / scale
    seed_all(config['seed'])
    heads = nn.ModuleDict({key: nn.Linear(features.shape[1], len(spec['classes'])) for key, spec in tasks.items()})
    initial = model_digest(heads.state_dict())
    weights, counts = {}, {}
    for column, (key, spec) in enumerate(tasks.items()):
        values = [int((targets[:, column] == index).sum()) for index in range(len(spec['classes']))]
        if not all(values):
            raise ValueError('A target training class is missing')
        counts[key] = values
        weights[key] = torch.tensor([sum(values) / (len(values) * value) for value in values], dtype=torch.float32)
    optimizer = torch.optim.AdamW(heads.parameters(), lr=config['head_lr'], weight_decay=config['weight_decay'])
    epochs, batch = config['head_epochs'], config['batch_size']
    minimum = config['cosine_min_ratio']
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda epoch: minimum + (1 - minimum) * .5 * (1 + math.cos(math.pi * min(epoch, epochs) / epochs)))
    history, updates = [], 0
    names = list(tasks)
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(features), generator=torch.Generator().manual_seed(config['seed'] + epoch))
        total, seen = 0., []
        for start in range(0, len(order), batch):
            indices = order[start:start + batch]
            optimizer.zero_grad(set_to_none=True)
            output = {key: head(normalized[indices]) for key, head in heads.items()}
            loss = masked_task_loss(output, targets[indices], names, weights)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite linear evaluation loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(heads.parameters(), config['grad_clip_norm'], error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            total += float(loss.detach()) * len(indices)
            seen.extend(indices.tolist())
        if sorted(seen) != list(range(len(features))):
            raise ValueError('Probe training omitted or duplicated target images')
        scheduler.step()
        history.append({'epoch': epoch, 'train_loss': total / len(features), 'images': len(seen),
                        'updates': math.ceil(len(features) / batch)})
    return {'head_state': heads.state_dict(), 'feature_mean': mean, 'feature_scale': scale,
            'feature_dim': features.shape[1], 'initial_head_sha256': initial,
            'optimizer_steps': updates, 'scheduler_last_epoch': scheduler.last_epoch, 'train_class_counts': counts,
            'class_weights': weights, 'history': history, 'head_epochs': epochs}, heads


def predict_probe(state, features, targets, identifiers, tasks, batch_size=8):
    heads = nn.ModuleDict({key: nn.Linear(state['feature_dim'], len(spec['classes'])) for key, spec in tasks.items()})
    heads.load_state_dict(state['head_state'], strict=True)
    heads.eval()
    features = (features.detach().cpu().float() - state['feature_mean']) / state['feature_scale']
    targets = targets.detach().cpu().long()
    if len(features) != len(identifiers) or len(targets) != len(features):
        raise ValueError('Probe validation IDs and features differ')
    labels, probabilities = {key: [] for key in tasks}, {key: [] for key in tasks}
    numerators, denominators = {key: 0. for key in tasks}, {key: 0. for key in tasks}
    records = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            for column, (key, head) in enumerate(heads.items()):
                output = head(features[start:start + batch_size])
                truth = targets[start:start + batch_size, column]
                valid = truth >= 0
                if not valid.any():
                    continue
                known = truth[valid]
                numerators[key] += float(F.cross_entropy(output[valid], known, weight=state['class_weights'][key], reduction='sum'))
                denominators[key] += float(state['class_weights'][key][known].sum())
                values = output[valid].softmax(-1).tolist()
                labels[key].extend(known.tolist())
                probabilities[key].extend(values)
                ids = [identifiers[start + i] for i in valid.nonzero(as_tuple=False).flatten().tolist()]
                records.extend({'image_id': identifier, 'task': key, 'target': int(target),
                                **{f'probability_{i}': value for i, value in enumerate(probability)}}
                               for identifier, target, probability in zip(ids, known.tolist(), values))
    metrics = {key: probability_metrics(labels[key], probabilities[key], spec['classes']) for key, spec in tasks.items() if labels[key]}
    if not metrics:
        raise ValueError('No known validation target for the linear probe')
    return {'num_samples': len(features), 'known_targets': len(records), 'tasks': metrics,
            'loss': sum(numerators[key] / denominators[key] for key in metrics) / len(metrics),
            'macro_f1': sum(row['macro_f1'] for row in metrics.values()) / len(metrics)}, records
