"""Load only the four expert-phenotype heads, with their training protocol checked."""
import copy
import json
from pathlib import Path

import torch

from .tongue_transfer import TongueTransferModel, create_backbone

TASK_NAMES = {'coating_color', 'body_color', 'fissure', 'toothmark'}
TASK_LABELS = {'coating_color': '苔色', 'body_color': '舌色',
               'fissure': '裂紋嚴重度', 'toothmark': '齒痕嚴重度'}


def phenotype_protocol(config, model_name):
    training = {key: value for key, value in config['training'].items()
                if not key.startswith('constitution_')}
    return {**{key: copy.deepcopy(config[key]) for key in
               ('seed', 'source', 'tasks', 'preprocessing', 'feature_dim', 'dropout')},
            'training': training, 'imagenet_weights': config['models'][model_name]}


def validate_feature_checkpoint(state, config, model_name, allow_smoke=False):
    if state.get('stage') != 'phenotype' or state.get('model_name') != model_name:
        raise ValueError('A matching phenotype checkpoint is required')
    if set(config['tasks']) != TASK_NAMES or state['task_definitions'] != config['tasks']:
        raise ValueError('Checkpoint must contain exactly the four configured tongue-feature tasks')
    if bool(state['smoke_test']) != bool(allow_smoke):
        raise ValueError('Formal and smoke tongue-feature checkpoints cannot be mixed')


def resolve_feature_checkpoint(config, project_root, model_name):
    root = Path(project_root)
    stage_dir = root / config['output_dir'] / model_name / 'phenotype'
    if (stage_dir / 'best.pt').is_file():
        return stage_dir / 'best.pt'
    report_path = stage_dir / 'report.json'
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding='utf-8'))
        if report.get('checkpoint_path'):
            return Path(report['checkpoint_path'])
    previous = config.get('reuse_run_dir')
    if previous:
        checkpoint = root / previous / model_name / 'phenotype/best.pt'
        if checkpoint.is_file():
            return checkpoint
    if config.get('training_enabled') is False:
        raise FileNotFoundError('The new holdout has no eligible checkpoint and training is disabled during planning; use the legacy config only for historical inference')
    raise FileNotFoundError('No completed tongue-feature checkpoint; run the feature comparison first')


def load_feature_model(config, model_name, checkpoint_path, device='cpu', allow_smoke=False):
    torch.set_num_threads(1)
    checkpoint_path = Path(checkpoint_path).resolve()
    profile_path = checkpoint_path.parents[2] / 'config_snapshot.json'
    trained = json.loads(profile_path.read_text(encoding='utf-8'))
    if phenotype_protocol(config, model_name) != phenotype_protocol(trained, model_name):
        raise ValueError('Tongue-feature preprocessing or training protocol differs from the checkpoint')
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    validate_feature_checkpoint(state, config, model_name, allow_smoke)
    backbone = create_backbone(model_name, None, int(config['feature_dim']), pretrained=False)
    model = TongueTransferModel(backbone, {name: len(spec['classes']) for name, spec in config['tasks'].items()},
                                config['dropout'])
    model.load_state_dict(state['model_state'], strict=True)
    model.to(device).eval()
    return model, {key: value for key, value in state.items()
                   if key not in {'model_state', 'backbone_state', 'history'}}


def describe_predictions(outputs, config):
    result = {}
    for task, specification in config['tasks'].items():
        logits = outputs[task].detach().float()
        if logits.shape != (1, len(specification['classes'])) or not torch.isfinite(logits).all():
            raise ValueError(f'Invalid logits for {task}')
        probabilities = torch.softmax(logits, 1)[0].cpu().tolist()
        index = max(range(len(probabilities)), key=probabilities.__getitem__)
        label = specification['classes'][index]
        result[task] = {'task_name': TASK_LABELS[task], 'prediction': label,
                        'probability': probabilities[index],
                        'probabilities': dict(zip(specification['classes'], probabilities))}
    return result
