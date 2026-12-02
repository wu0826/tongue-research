"""Fit a shared convex pool of frozen member probabilities and score paired outputs."""
import numpy as np

from evaluators.probability_metrics import probability_metrics


EPSILON = np.finfo(np.float64).tiny


def fuse(probabilities, weights):
    """Pool N x member x class arrays with the same weights across tasks."""
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('Invalid ensemble weights')
    if not np.isclose(weights.sum(), 1, atol=1e-12, rtol=0):
        raise ValueError('Ensemble weights must sum to one')
    return {task: np.einsum('nmc,m->nc', values, weights) for task, values in probabilities.items()}


def fit_shared(probabilities, rows, solver):
    """Minimize the equal-task mean NLL using only the supplied rows."""
    member_count = next(iter(probabilities.values())).shape[1]
    uniform = np.full(member_count, 1 / member_count)
    likelihoods, sample_weights = [], []
    for task, values in probabilities.items():
        targets = np.array([row[task] for row in rows], dtype=int)
        indices = np.flatnonzero(targets >= 0)
        if not len(indices):
            raise ValueError(f'No known fitting labels: {task}')
        likelihoods.append(np.maximum(values[indices, :, targets[indices]], EPSILON))
        sample_weights.append(np.full(len(indices), 1 / (len(probabilities) * len(indices))))
    likelihood = np.concatenate(likelihoods)
    scale = np.concatenate(sample_weights)

    def mixture(weights):
        return np.maximum(np.sum(likelihood * weights, axis=1), EPSILON)

    weights = uniform.copy()
    for iteration in range(solver['max_iterations'] + 1):
        mixed = mixture(weights)
        gradient = -(scale[:, None] * likelihood / mixed[:, None]).sum(0)
        receive = int(gradient.argmin())
        gap = float((weights * gradient).sum() - gradient[receive])
        # The Frank–Wolfe gap upper-bounds suboptimality of this convex loss.
        if gap <= solver['tolerance']:
            break
        active = np.flatnonzero(weights > 0)
        give = active[gradient[active].argmax()]
        upper = weights[give]
        difference = likelihood[:, receive] - likelihood[:, give]

        def move(step):
            candidate = weights.copy()
            candidate[receive] += step
            candidate[give] -= step
            return candidate

        def derivative(step):
            return -(scale * difference / mixture(move(step))).sum()

        if derivative(upper) <= 0:
            weights = move(upper)
        else:
            lower = 0.0
            for _ in range(solver['line_search_steps']):
                middle = (lower + upper) / 2
                if derivative(middle) < 0:
                    lower = middle
                else:
                    upper = middle
            weights = move((lower + upper) / 2)
    else:
        raise ValueError(f'Ensemble optimizer did not converge; remaining NLL gap {gap:.4g}')

    weights /= weights.sum()
    uniform_nll = float(-(scale * np.log(mixture(uniform))).sum())
    nll = float(-(scale * np.log(mixture(weights))).sum())
    if not np.isfinite(nll) or nll > uniform_nll + solver['tolerance']:
        raise ValueError('Fitted objective is worse than its uniform starting point')
    return {'weights': weights.tolist(), 'fit_nll': nll, 'uniform_fit_nll': uniform_nll,
            'iterations': iteration, 'optimality_gap': max(0.0, gap)}


def metrics_for(probabilities, rows, tasks):
    by_task = {}
    for task, spec in tasks.items():
        targets = np.array([row[task] for row in rows], dtype=int)
        known = np.flatnonzero(targets >= 0)
        labels, values = targets[known], probabilities[task][known]
        if set(labels) != set(range(len(spec['classes']))):
            raise ValueError(f'Known labels must cover all classes: {task}')
        scores = probability_metrics(labels, values, spec['classes'])
        scores['nll'] = float(-np.log(np.maximum(values[np.arange(len(known)), labels], EPSILON)).mean())
        scores['brier'] = float(np.square(values - np.eye(values.shape[1])[labels]).sum(1).mean())
        by_task[task] = scores
    return {'tasks': by_task, 'mean': {key: float(np.mean([row[key] for row in by_task.values()]))
                                     for key in ('accuracy', 'macro_f1', 'recall', 'nll', 'brier')}}


def decision(metrics, selection):
    baseline, equal, shared = (metrics[key] for key in ('baseline', 'equal', 'shared'))
    tolerance = selection['numerical_tolerance']

    def eligibility(scores):
        accuracy = scores['mean']['accuracy'] - baseline['mean']['accuracy']
        f1 = scores['mean']['macro_f1'] - baseline['mean']['macro_f1']
        recall = {task: row['recall'] - baseline['tasks'][task]['recall'] for task, row in scores['tasks'].items()}
        checks = {'mean_accuracy_gain': accuracy + tolerance >= selection['min_accuracy_gain'],
                  'mean_macro_f1': f1 >= -tolerance,
                  'per_task_macro_recall': min(recall.values()) + tolerance >= -selection['max_macro_recall_drop']}
        return {'passed': all(checks.values()), 'checks': checks, 'accuracy_delta': accuracy,
                'macro_f1_delta': f1, 'recall_deltas': recall}

    equal_check, shared_check = eligibility(equal), eligibility(shared)
    shared_vs_equal = {'higher_mean_accuracy': shared['mean']['accuracy'] > equal['mean']['accuracy'] + tolerance,
                       'mean_nll_not_worse': shared['mean']['nll'] <= equal['mean']['nll'] + tolerance}
    selected = ('shared' if shared_check['passed'] and all(shared_vs_equal.values())
                else 'equal' if equal_check['passed'] else None)
    return {'equal': equal_check, 'shared': shared_check, 'shared_vs_equal': shared_vs_equal, 'selected': selected}


def group_weights(rows, draws, seed):
    _, groups = np.unique([row['group_id'] for row in rows], return_inverse=True)
    count = int(groups.max()) + 1
    sizes = np.random.default_rng(seed).multinomial(count, np.full(count, 1 / count), size=draws)
    return sizes[:, groups]


def bootstrap_scores(probabilities, rows, tasks, weights):
    result = {}
    for task, spec in tasks.items():
        targets = np.array([row[task] for row in rows], dtype=int)
        known = targets >= 0
        truth, predicted = targets[known], probabilities[task][known].argmax(1)
        count = len(spec['classes'])
        pairs = np.eye(count * count, dtype=int)[truth * count + predicted]
        matrices = (weights[:, known] @ pairs).reshape(-1, count, count)
        support, predicted_counts = matrices.sum(2), matrices.sum(1)
        correct = np.diagonal(matrices, axis1=1, axis2=2)
        with np.errstate(divide='ignore', invalid='ignore'):
            accuracy = correct.sum(1) / support.sum(1)
            f1 = (2 * correct / (support + predicted_counts)).mean(1)
        f1[~(support > 0).all(1)] = np.nan
        result[task] = {'accuracy': accuracy, 'macro_f1': f1}
    result['mean'] = {key: np.mean([result[task][key] for task in tasks], axis=0)
                      for key in ('accuracy', 'macro_f1')}
    return result


def intervals(scores, reference=None):
    result = {}
    for task, values in scores.items():
        result[task] = {}
        for key, samples in values.items():
            estimates = samples if reference is None else samples - reference[task][key]
            estimates = estimates[np.isfinite(estimates)]
            result[task][key] = {'valid_draws': len(estimates),
                                 'ci95': np.quantile(estimates, [.025, .975]).tolist() if len(estimates) else None}
    return result
