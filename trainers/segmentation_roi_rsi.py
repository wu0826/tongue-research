"""Paired, manual-label transfer learning for original and mask-derived ROI views."""
import copy
import math

import torch
from torch import nn

from datasets.transforms import build_basic_transform
from evaluators.probability_metrics import probability_metrics
from trainers.precision import PrecisionPolicy
from trainers.tonguexpert_rsi import masked_ce
from trainers.transfer_trainer import seed_all, task_weights


class DualViewClassifier(nn.Module):
    """Blend original and ROI logits per task, with a common backbone and heads."""

    def __init__(self, classifier, tasks, initial_logit):
        super().__init__()
        self.classifier = classifier
        self.gates = nn.ParameterDict({task: nn.Parameter(torch.tensor(float(initial_logit))) for task in tasks})

    def forward(self, original, roi):
        full, crop = self.classifier(original), self.classifier(roi)
        return {task: full[task].float().lerp(crop[task].float(), self.gates[task].sigmoid()) for task in full}

    def parameter_groups(self, backbone_lr, head_lr):
        groups = self.classifier.parameter_groups(backbone_lr, head_lr)
        groups.append({'params': list(self.gates.parameters()), 'lr': head_lr})
        return groups


def cache_views(images, rois, preprocessing):
    transform = build_basic_transform({'preprocessing': {**preprocessing, 'normalize': False}},
                                      task='classification')
    height, width = transform.image_size
    original = torch.empty((len(images), 3, height, width), dtype=torch.uint8)
    cropped = torch.empty_like(original)
    for index, (image, roi) in enumerate(zip(images, rois, strict=True)):
        original[index] = transform({'image': image})['image'].mul(255).round().to(torch.uint8)
        cropped[index] = transform({'image': roi})['image'].mul(255).round().to(torch.uint8)
    return original, cropped


def tensor_targets(rows, tasks):
    return torch.tensor([[row[task] for task in tasks] for row in rows], dtype=torch.long)


def checked_forward(model, arm, views, indices, device, preprocessing, flip=None):
    mean = torch.as_tensor(preprocessing['mean'], device=device).view(1, 3, 1, 1)
    std = torch.as_tensor(preprocessing['std'], device=device).view(1, 3, 1, 1)
    selected = views if arm == 'dual' else views[1:] if arm == 'roi' else views[:1]
    images = []
    for view in selected:
        pixels = view[indices].to(device).float().div_(255)
        if flip is not None:
            pixels = torch.where(flip, pixels.flip(-1), pixels)
        images.append(pixels.sub_(mean).div_(std))
    return model(*images)


@torch.inference_mode()
def score(model, arm, views, rows, tasks, preprocessing, settings, device, *, return_probabilities=False):
    model.eval()
    targets = tensor_targets(rows, tasks)
    scores = {task: [] for task in tasks}
    for indices in torch.arange(len(rows)).split(settings['batch_size']):
        outputs = checked_forward(model, arm, views, indices, device, preprocessing)
        for task, logits in outputs.items():
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f'Non-finite validation logits: {arm}/{task}')
            scores[task].append(logits.float().softmax(1).cpu())
    metrics, predictions = {}, {}
    for column, (task, spec) in enumerate(tasks.items()):
        probabilities = torch.cat(scores[task])
        observed = targets[:, column] >= 0
        metrics[task] = probability_metrics(targets[observed, column], probabilities[observed], spec['classes'])
        predictions[task] = (probabilities.tolist() if return_probabilities
                             else probabilities.argmax(1).tolist())
    return metrics, predictions


def paired_deltas(metrics, reference):
    return {task: value['macro_f1'] - reference[task]['macro_f1'] for task, value in metrics.items()}


def fit(initial, arm, train_views, val_views, train_rows, val_rows, tasks, preprocessing, settings, seed, device,
        original_reference, control_reference=None, *, rank_epoch=None, run_dir=None, on_epoch=None):
    seed_all(seed)
    model = copy.deepcopy(initial).to(device)
    if arm == 'dual':
        model = DualViewClassifier(model, tasks, settings['dual_view_initial_logit']).to(device)
    weights, _ = task_weights(train_rows, tasks)
    weights = {task: value.to(device) for task, value in weights.items()}
    targets = tensor_targets(train_rows, tasks)
    optimizer = torch.optim.AdamW(model.parameter_groups(settings['backbone_lr'], settings['head_lr']),
                                  weight_decay=settings['weight_decay'])
    epochs = settings['epochs']
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: settings['cosine_min_ratio'] + (1 - settings['cosine_min_ratio'])
        * (1 + math.cos(math.pi * epoch / epochs)) / 2
    )
    precision = PrecisionPolicy(settings['precision'], device)
    best, trace = None, []
    total_steps = 0
    start = 1
    resume = run_dir / 'resume.pt' if run_dir is not None else None
    if resume is not None and resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        precision.scaler.load_state_dict(state['scaler'])
        torch.set_rng_state(state['rng'])
        torch.cuda.set_rng_state(state['cuda_rng'], device=device)
        best, trace, total_steps = state['best'], state['trace'], state['total_steps']
        start = trace[-1]['epoch'] + 1
        del state
    for epoch in range(start, epochs + 1):
        model.train()
        total_loss = 0.0
        generator = torch.Generator().manual_seed(seed + epoch)
        # Private generator pairs the order and augmentation regardless of model RNG use.
        order = torch.randperm(len(train_rows), generator=generator)
        flips = torch.rand((len(train_rows), 1, 1, 1), generator=generator) < 0.5
        for indices in order.split(settings['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            with precision.autocast():
                outputs = checked_forward(model, arm, train_views, indices, device, preprocessing,
                                          flips[indices].to(device))
                loss = masked_ce(outputs, targets[indices].to(device), tasks, weights)
            precision.step(loss, optimizer, model.parameters(), settings['grad_clip_norm'])
            total_loss += loss.detach().item() * len(indices)
            total_steps += 1
        schedule.step()
        metrics, predictions = score(model, arm, val_views, val_rows, tasks, preprocessing,
                                     settings, device, return_probabilities=on_epoch is not None)
        deltas = paired_deltas(metrics, original_reference)
        order_key = (min(deltas.values()), sum(deltas.values()))
        if control_reference is not None:
            paired = paired_deltas(metrics, control_reference)
            order_key = (min(min(deltas.values()), min(paired.values())), sum(deltas.values()))
        if rank_epoch is not None:
            order_key = rank_epoch(metrics)
        trace.append({'epoch': epoch, 'loss': total_loss / len(train_rows),
                      'validation': metrics, 'delta_original': deltas})
        print(f'RSI arm={arm} seed={seed} epoch={epoch}/{epochs} selection_score={order_key[0]:+.5f}', flush=True)
        if best is None or order_key > best['order_key']:
            best = {'epoch': epoch, 'order_key': order_key, 'validation': metrics,
                    'weights': {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}}
        if on_epoch is not None:
            on_epoch(trace[-1], predictions, best['epoch'])
        if resume is not None and (epoch % settings['resume_interval'] == 0 or epoch == epochs):
            from trainers.tonguexpert_rsi import save_state

            save_state(resume, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                                'schedule': schedule.state_dict(), 'scaler': precision.scaler.state_dict(),
                                'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(device),
                                'best': best, 'trace': trace, 'total_steps': total_steps})
    return best.pop('weights'), {**best, 'trace': trace, 'optimizer_steps': total_steps}
