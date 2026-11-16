"""Prepare expert-only phenotype data; never use model-predicted labels as gold."""
import argparse
import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.tongue_dataset import load_project_config
from datasets.tonguexpert import prepare_feature_registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/transfer_comparison.yaml')
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = prepare_feature_registry(load_project_config(args.config), ROOT)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
