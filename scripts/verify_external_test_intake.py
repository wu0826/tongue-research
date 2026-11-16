import argparse
import json
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.external_test_intake import verify_quarantine

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/external_test_intake_v1.yaml')
    parser.add_argument('--labels', required=True)
    parser.add_argument('--evidence', required=True)
    args = parser.parse_args()
    result = verify_quarantine(yaml.safe_load((ROOT / args.config).read_text(encoding='utf-8')),
                               ROOT, args.labels, args.evidence)
    print(json.dumps({k: result[k] for k in ('status', 'images', 'patients', 'test_adopted', 'model_inference_performed')}))
