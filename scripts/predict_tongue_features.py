"""Predict tongue features from one image; no constitution outputs."""
import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.tongue_dataset import load_project_config
from datasets.tonguexpert import file_digest
from datasets.transforms import build_basic_transform
from models.tongue_features import describe_predictions, load_feature_model, resolve_feature_checkpoint
from trainers.transfer_trainer import atomic_json


def predict(config, image_path, model_name, checkpoint, output_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, metadata = load_feature_model(config, model_name, checkpoint, device)
    transform = build_basic_transform({'preprocessing': config['preprocessing']}, training=False, task='classification')
    with Image.open(image_path) as handle:
        sample = transform({'image': handle.convert('RGB')})
    with torch.no_grad():
        result = describe_predictions(model(sample['image'].unsqueeze(0).to(device)), config)
    payload = {'scope': 'phenotype', 'model': model_name, 'image_path': str(Path(image_path).resolve()),
               'checkpoint_path': str(Path(checkpoint).resolve()), 'checkpoint_sha256': file_digest(checkpoint),
               'input_pipeline': 'original_image', 'features': result,
               'limitations': ['fissure/toothmark classify light vs severe only; absence is not an annotated class',
                               'softmax probabilities are not calibrated clinical confidence']}
    atomic_json(output_path, payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/tongue_features.yaml')
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--model')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    config = load_project_config(args.config)
    model_name = args.model or config['inference_model']
    checkpoint = args.checkpoint or resolve_feature_checkpoint(config, ROOT, model_name)
    result = predict(config, args.image, model_name, checkpoint, args.output or ROOT / config['output_dir'] / 'prediction.json')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
