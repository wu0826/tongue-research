"""Source-routed losses; annotated boxes are supervised, unmatched predictions ignored."""
import math
import json
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from scipy.optimize import linear_sum_assignment
from torchvision.ops import generalized_box_iou, generalized_box_iou_loss

from datasets.mixed_tongue import TONGUEXPERT, SHEZHEN, MixedTongueDataset, mixed_collate, load_mixed_registry
from datasets.tonguexpert import file_digest
from evaluators.probability_metrics import probability_metrics
from models.mixed_tongue import MixedTongueModel
from models.tongue_transfer import create_backbone
from .precision import PrecisionPolicy
from .transfer_trainer import TransferTrainer, masked_task_loss, task_weights, seed_all, signature, atomic_json


def require_training_enabled(config, policy):
    if config.get('training_enabled') is not True or config.get('training_ready') is not True:
        raise ValueError('Formal mixed-source training is disabled; verification is available')
    if policy.get('source_dictionary_review_complete') is not True:
        raise ValueError('Formal training requires source dictionary review')
    if any(value is not None for value in policy.get('cross_source_mapping', {}).values()) and policy.get('clinical_ontology_review_complete') is not True:
        raise ValueError('Cross-source clinical mapping requires ontology review')
    if policy.get('unmatched_prediction_supervision') != 'ignore' and policy.get('annotation_completeness_confirmed') is not True:
        raise ValueError('Background/negative-label supervision requires annotation completeness review')


def positive_set_loss(logits, boxes, target, settings):
    """Bipartite positive matching, without DETR's unmatched no-object classification.

    Class CE identifies an annotated object category; it is not image-level absence BCE.
    Ignoring unmatched slots means this loss cannot calibrate false positives/objectness.
    """
    logits, boxes = logits.float(), boxes.float()
    labels = target['labels'].to(logits.device)
    truth = target['boxes'].to(boxes.device).float()
    if labels.numel() == 0 or len(labels) > len(logits):
        raise ValueError('Annotated objects must be nonempty and fit within auxiliary queries')
    if labels.ndim != 1 or truth.shape != (len(labels), 4) or boxes.shape != (len(logits), 4):
        raise ValueError('Invalid auxiliary target shapes')
    if (labels < 0).any() or (labels >= logits.shape[-1]).any():
        raise ValueError('Native category outside auxiliary head')
    for value in (boxes, truth):
        if not torch.isfinite(value).all() or (value < 0).any() or (value > 1).any() or (value[:, 2:] <= value[:, :2]).any():
            raise ValueError('Expected finite normalized nonempty xyxy boxes')
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Non-finite auxiliary logits')
    wc, wl, wg = [float(settings[key]) for key in ('class_loss_weight', 'box_l1_weight', 'box_giou_weight')]
    if not all(math.isfinite(value) and value > 0 for value in (wc, wl, wg)):
        raise ValueError('Auxiliary loss weights must be finite and positive')
    with torch.no_grad():
        cost = (-wc * logits.softmax(-1)[:, labels] + wl * torch.cdist(boxes, truth, p=1)
                - wg * generalized_box_iou(boxes, truth))
        prediction_index, target_index = linear_sum_assignment(cost.cpu().numpy())
    predicted, expected = boxes[prediction_index], truth[target_index]
    classification = F.cross_entropy(logits[prediction_index], labels[target_index])
    l1 = F.l1_loss(predicted, expected)
    giou = generalized_box_iou_loss(predicted, expected, reduction='mean')
    loss = wc * classification + wl * l1 + wg * giou
    return loss, {'objects': len(labels), 'class_loss': float(classification.detach()),
                  'box_l1': float(l1.detach()), 'giou_loss': float(giou.detach()),
                  'unmatched_supervised': 0}


def mixed_loss(outputs, batch, task_names, weights, settings):
    for key in ('phenotype_weight', 'native_weight'):
        if not math.isfinite(float(settings[key])) or float(settings[key]) <= 0:
            raise ValueError('Source loss weights must be finite and positive')
    targets = batch['targets'].to(outputs['native_logits'].device)
    if len(batch['source_dataset']) != len(targets) or len(batch['objects']) != len(targets):
        raise ValueError('Mixed batch dimensions differ')
    phenotype_indices, native_losses, details = [], [], {'phenotype_images': 0, 'native_images': 0, 'native_objects': 0}
    for index, source in enumerate(batch['source_dataset']):
        if source == TONGUEXPERT:
            if len(batch['objects'][index]['labels']) or not (targets[index] >= 0).any():
                raise ValueError('Invalid TonguExpert source targets')
            phenotype_indices.append(index)
        elif source == SHEZHEN:
            if (targets[index] != -100).any():
                raise ValueError('Cross-source target imputation is forbidden')
            loss, values = positive_set_loss(outputs['native_logits'][index], outputs['native_boxes'][index], batch['objects'][index], settings)
            native_losses.append(loss)
            details['native_objects'] += values['objects']
        else:
            raise ValueError('Unknown source dataset')
    losses = []
    if phenotype_indices:
        selected = {name: outputs['phenotype'][name][phenotype_indices] for name in task_names}
        source_loss = masked_task_loss(selected, targets[phenotype_indices], task_names, weights)
        losses.append(float(settings['phenotype_weight']) * source_loss)
        details.update(phenotype_images=len(phenotype_indices), phenotype_loss=float(source_loss.detach()))
    if native_losses:
        source_loss = torch.stack(native_losses).mean()
        losses.append(float(settings['native_weight']) * source_loss)
        details.update(native_images=len(native_losses), native_loss=float(source_loss.detach()))
    if not losses:
        raise ValueError('No source supervision in batch')
    # Source-wise means avoid interpreting number of boxes as extra independent images.
    total = torch.stack(losses).sum()
    if not torch.isfinite(total):
        raise FloatingPointError('Non-finite mixed-source loss')
    return total, details


def build_mixed_model(config, baseline, policy, model_name, root):
    if model_name not in baseline['models']:
        raise ValueError('Unknown mixed-source backbone')
    weights_path = Path(root) / baseline['models'][model_name]
    backbone = create_backbone(model_name, weights_path, baseline['feature_dim'], pretrained=True)
    adapter = config['adapter']
    return MixedTongueModel(backbone, {key: len(spec['classes']) for key, spec in baseline['tasks'].items()},
                            len(policy['native_classes']), adapter['num_queries'], adapter['hidden_dim'], baseline['dropout'])


class MixedTrainer(TransferTrainer):
    """Reuse atomic checkpoints/resume and best-validation selection, without legacy label pooling."""
    def __init__(self, config, baseline, policy, root, model_name, output, batch_size=None, device=None):
        require_training_enabled(config, policy)
        self.config, self.policy, self.root = config, policy, Path(root)
        self.model_name, self.stage, self.output = model_name, 'mixed_features', Path(output)
        self.training, self.smoke = config['training'], False
        self.batch_size = int(batch_size or self.training['batch_size'])
        self.epochs = int(self.training['epochs'])
        if self.batch_size < 1 or self.epochs < 1:
            raise ValueError('Epochs and batch size must be positive')
        seed_all(config['seed'])
        torch.set_num_threads(1)
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        rows, metadata = load_mixed_registry(config, baseline, root)
        rows = self.select_rows(rows)
        self.tasks, self.task_names = baseline['tasks'], list(baseline['tasks'])
        self.train_rows = [row for row in rows if row['split'] == 'train']
        self.val_rows = [row for row in rows if row['split'] == 'val']
        self.weights, self.counts = task_weights([row for row in self.train_rows if row['source_dataset'] == TONGUEXPERT], self.tasks)
        self.weights = {key: value.to(self.device) for key, value in self.weights.items()}
        self.model = build_mixed_model(config, baseline, policy, model_name, root).to(self.device)
        self.precision = PrecisionPolicy(self.training['precision'], self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameter_groups(self.training['backbone_lr'], self.training['head_lr']),
                                          weight_decay=self.training['weight_decay'])
        minimum = float(self.training['cosine_min_ratio'])
        if not 0 <= minimum <= 1:
            raise ValueError('cosine_min_ratio must be in [0, 1]')
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer,
            lambda epoch: minimum + (1 - minimum) * .5 * (1 + math.cos(math.pi * min(epoch, self.epochs) / self.epochs)))
        self.train_dataset, self.val_dataset = [MixedTongueDataset(
            records, self.task_names, config['preprocessing'], root, policy['native_classes'], policy['ignored_native_ids'],
            config['adapter']['num_queries'], training) for records, training in [(self.train_rows, True), (self.val_rows, False)]]
        self.fingerprint = signature({'config': config, 'baseline': baseline, 'policy': policy, 'data': metadata,
                                      'model': model_name, 'imagenet_sha256': file_digest(self.root / baseline['models'][model_name])})
        self.metadata = {'model_name': model_name, 'stage': self.stage, 'fingerprint': self.fingerprint,
                         'experiment_kind': config.get('experiment_kind', 'research'), 'planned_epochs': self.epochs,
                         'task_definitions': self.tasks, 'train_samples': len(self.train_rows), 'val_samples': len(self.val_rows),
                         'train_class_counts': self.counts, 'class_weight_source': 'tonguexpert_train_only',
                         'data_manifest_sha256': metadata['manifest_sha256'], 'smoke_test': False,
                         'initialization': 'fresh_imagenet_with_new_source_specific_heads',
                         'precision_training': self.precision.mode, 'precision_validation': 'fp32',
                         'warmup_epochs': int(self.training['warmup_epochs']), 'test_evaluated': False,
                         'input_pipeline': 'original_image', 'primary_metric_source': TONGUEXPERT,
                         'native_metric_scope': 'positive_annotation_loss_only_not_detection_mAP_or_presence_accuracy',
                         'annotation_policy': policy}
        self.metadata['source_counts'] = dict(Counter(row['source_dataset'] + '/' + row['split'] for row in rows))
        self.history, self.best_score, self.best_epoch, self.start_epoch = [], -1., 0, 1
        self.output.mkdir(parents=True, exist_ok=True)
        metadata_path = self.output / 'metadata.json'
        if metadata_path.exists() and json.loads(metadata_path.read_text(encoding='utf-8'))['fingerprint'] != self.fingerprint:
            raise ValueError('Existing output belongs to another experiment')
        atomic_json(metadata_path, self.metadata)

    def select_rows(self, rows):
        return rows

    def fit(self):
        require_training_enabled(self.config, self.policy)
        report = super().fit()
        digest = file_digest(self.output / 'best.pt')
        report['checkpoint_sha256'] = digest
        atomic_json(self.output / 'report.json', report)
        evaluation = json.loads((self.output / 'evaluation.json').read_text(encoding='utf-8'))
        atomic_json(self.output / 'evaluation.json', {**evaluation, 'checkpoint_sha256': digest})
        return report

    def run_epoch(self, training, max_batches=None, export_predictions=False):
        if training:
            require_training_enabled(self.config, self.policy)
        dataset = self.train_dataset if training else self.val_dataset
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=training,
                            num_workers=self.training['num_workers'], collate_fn=mixed_collate)
        self.model.train(training)
        if training:
            self.model.set_warmup(self.current_epoch <= self.metadata['warmup_epochs'])
        labels, probabilities = {key: [] for key in self.task_names}, {key: [] for key in self.task_names}
        native_sum, native_count, samples, records = 0., 0, 0, []
        phenotype_sums, phenotype_denominators = dict.fromkeys(self.task_names, 0.), dict.fromkeys(self.task_names, 0.)
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            image = batch['image'].to(self.device)
            if training:
                self.optimizer.zero_grad(set_to_none=True)
                with self.precision.autocast():
                    output = self.model(image)
                    loss, detail = mixed_loss(output, batch, self.task_names, self.weights, self.config['adapter'])
                self.precision.step(loss, self.optimizer, self.model.parameters(), self.training['grad_clip_norm'])
            else:
                with torch.no_grad():
                    output = self.model(image)
                    _, detail = mixed_loss(output, batch, self.task_names, self.weights, self.config['adapter'])
            samples += len(image)
            native_count += detail['native_images']
            native_sum += detail.get('native_loss', 0.) * detail['native_images']
            with torch.no_grad():
                target = batch['targets'].to(self.device)
                for column, task in enumerate(self.task_names):
                    valid = target[:, column] >= 0
                    logits = output['phenotype'][task].detach().float()
                    if not torch.isfinite(logits).all():
                        raise FloatingPointError('Non-finite phenotype logits')
                    if valid.any():
                        phenotype_sums[task] += float(F.cross_entropy(logits[valid], target[valid, column], weight=self.weights[task], reduction='sum'))
                        phenotype_denominators[task] += float(self.weights[task][target[valid, column]].sum())
                    probability = logits.softmax(-1).cpu().tolist()
                    for index in valid.nonzero(as_tuple=False).flatten().tolist():
                        value = int(target[index, column])
                        labels[task].append(value)
                        probabilities[task].append(probability[index])
                        if export_predictions:
                            records.append({'image_id': batch['image_id'][index], 'task': task, 'target': value,
                                            'prediction': max(range(len(probability[index])), key=probability[index].__getitem__),
                                            **{f'probability_{j}': p for j, p in enumerate(probability[index])}})
        metrics = {task: probability_metrics(labels[task], probabilities[task], self.tasks[task]['classes'])
                   for task in self.task_names if labels[task]}
        if not metrics:
            raise ValueError('Epoch must include TonguExpert targets for the primary validation metric')
        loss = sum(phenotype_sums[key] / phenotype_denominators[key] for key in metrics) / len(metrics)
        loss *= float(self.config['adapter']['phenotype_weight'])
        if native_count:
            loss += float(self.config['adapter']['native_weight']) * native_sum / native_count
        return {'num_samples': samples, 'loss': loss, 'macro_f1': sum(item['macro_f1'] for item in metrics.values()) / len(metrics),
                'tasks': metrics, 'primary_metric_source': TONGUEXPERT,
                'native_auxiliary': {'images': native_count, 'mean_positive_set_loss': native_sum / native_count if native_count else None,
                                     'scope': 'annotation_only_not_complete_detection_metrics'}}, records
