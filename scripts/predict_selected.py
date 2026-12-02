"""Load a retained RSI checkpoint without original data or ImageNet weights."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.transforms import build_basic_transform
from models.independent_tongue import adapt_vit_resolution
from models.tongue_transfer import TongueTransferModel, create_backbone


def load_selected(model_name, device='cpu', *, include_reference=False):
    manifest = json.loads((ROOT / 'checkpoints/manifest.json').read_text('utf-8'))
    record = next(row for row in manifest['checkpoints'] if row['model'] == model_name)
    checkpoint = ROOT / record['file']
    with checkpoint.open('rb') as handle:
        actual = hashlib.file_digest(handle, 'sha256').hexdigest()
    if actual != record['sha256']:
        raise ValueError('Checkpoint SHA256 differs from the retained selection')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['model'] != model_name or state['seed'] != 42 or state['epoch'] != 100:
        raise ValueError('Checkpoint identity differs from the retained selection')
    baseline = yaml.safe_load((ROOT / 'configs/tongue_features.yaml').read_text('utf-8'))
    config = state['config']
    backbone = create_backbone(model_name, None, baseline['feature_dim'], pretrained=False)
    if model_name == 'vit_b_16':
        adapt_vit_resolution(backbone, config['preprocessing']['image_size'][0])
    model = TongueTransferModel(backbone, {key: len(spec['classes']) for key, spec in baseline['tasks'].items()},
                               dropout=config['training']['dropout'])
    model.load_state_dict(state['model_state'], strict=True)
    loaded = (model.to(device).eval(), config, baseline['tasks'])
    if include_reference:
        return (*loaded, {
            'checkpoint_sha256': actual,
            'evaluation_kind': state['evaluation_kind'],
            'validation': state['history'][-1]['val'],
        })
    return loaded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='convnext_tiny',
                        choices=['vit_b_16', 'resnet50', 'efficientnet_v2_s', 'convnext_tiny'])
    parser.add_argument('--image', type=Path)
    parser.add_argument('--verify-only', action='store_true', help='Synthetic forward pass; no research evaluation')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if not args.verify_only and args.image is None:
        parser.error('--image is required unless --verify-only is selected')
    torch.set_num_threads(1)
    model, config, tasks = load_selected(args.model, args.device)
    if args.verify_only:
        height, width = config['preprocessing']['image_size']
        sample = torch.zeros(1, 3, height, width, device=args.device)
    else:
        transform = build_basic_transform({'preprocessing': config['preprocessing']}, training=False, task='classification')
        with Image.open(args.image) as handle:
            sample = transform({'image': handle.convert('RGB')})['image'].unsqueeze(0).to(args.device)
    with torch.inference_mode():
        outputs = model(sample)
    result = {}
    for task, specification in tasks.items():
        logits = outputs[task]
        if tuple(logits.shape) != (1, len(specification['classes'])) or not torch.isfinite(logits).all():
            raise ValueError('Invalid model outputs: ' + task)
        if not args.verify_only:
            probabilities = logits.softmax(-1)[0].cpu().tolist()
            result[task] = {'class': specification['classes'][max(range(len(probabilities)), key=probabilities.__getitem__)],
                            'probabilities': dict(zip(specification['classes'], probabilities))}
    print(json.dumps({'model': args.model, 'status': 'synthetic_forward_passed' if args.verify_only else 'predicted',
                      'features': result}, ensure_ascii=False))


if __name__ == '__main__':
    main()
