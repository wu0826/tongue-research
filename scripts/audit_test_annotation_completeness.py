"""Read-only source audit; never reads test pixels or changes any experiment input."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import ssl
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import yaml

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def profile(rows, tasks):
    hist = Counter(sum(int(row[task]) >= 0 for task in tasks) for row in rows)
    return {'images': len(rows), 'known_features_per_image': {str(n): hist[n] for n in range(len(tasks) + 1)},
            'at_least_one_known': len(rows) - hist[0], 'complete_all_four': hist[len(tasks)],
            'complete_sample_ids': [row['sid'] for row in rows if all(int(row[t]) >= 0 for t in tasks)]}


def eligible_candidate(item):
    """Missing evidence and unknown compatibility fail closed, not inferred as approval."""
    return (item.get('physician_annotation_verified_from_primary') is True
            and item.get('exact_four_task_compatibility') is True
            and item.get('local_files_verified') is True
            and item.get('no_train_val_overlap_verified') is True
            and item.get('all_four_manual_targets_observed') is True)


def fetch_record(record_id, output):
    url = f'https://zenodo.org/api/records/{record_id}'
    try:
        request = urllib.request.Request(url, headers={'User-Agent': 'TongueResearchEvidenceAudit/1.0', 'Accept': 'application/json'})
        with urllib.request.urlopen(request, timeout=15, context=ssl.create_default_context()) as response:
            body = response.read(8 * 1024 * 1024)
        payload = json.loads(body)
        if str(payload.get('id')) != str(record_id):
            raise ValueError('Unexpected record identity')
        path = output / f'zenodo_{record_id}_metadata.json'
        path.write_bytes(body)
        files = payload.get('files', [])
        return {'url': url, 'status': 'metadata_retrieved', 'record_id': record_id, 'sha256': sha(path),
                'access_right': payload.get('metadata', {}).get('access_right'),
                'title': payload.get('metadata', {}).get('title'),
                'files': [{'key': item.get('key'), 'size': item.get('size'),
                           'checksum': item.get('checksum'), 'download': item.get('links', {}).get('self')}
                          for item in files]}
    except Exception as error:
        return {'url': url, 'record_id': record_id, 'status': 'not_retrieved', 'error': str(error),
                'interpretation': 'Network/access failure does not prove absence of annotations or restricted license'}


def audit(config, root=ROOT, fetch=False):
    root = Path(root)
    output = root / config['output_dir']
    output.mkdir(parents=True, exist_ok=True)
    baseline = yaml.safe_load((root / config['baseline_config']).read_text(encoding='utf-8'))
    tasks = list(baseline['tasks'])
    sources = [root / config['holdout_manifest'], root / config['holdout_metadata'],
               root / config['cohort_manifest'], root / config['current_rsi_protocol'],
               root / baseline['source']['dataset_dir'] / baseline['source']['manual_labels']]
    before = {str(path.relative_to(root)): sha(path) for path in sources}
    metadata = json.loads((root / config['holdout_metadata']).read_text(encoding='utf-8'))
    if sha(root / config['holdout_manifest']) != metadata['full_manifest_sha256']:
        raise ValueError('Original holdout manifest hash mismatch')
    if before[str(sources[-1].relative_to(root))] != metadata['manual_labels_sha256']:
        raise ValueError('Original manual labels hash mismatch')
    rows = read_csv(root / config['holdout_manifest'])
    profiles = {split: profile([r for r in rows if r['split'] == split], tasks) for split in ('train', 'val', 'test')}
    complete = [r for r in rows if all(int(r[t]) >= 0 for t in tasks)]
    with (output / 'fully_labelled_existing.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['sid', 'split', 'image_path', *tasks])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in complete)
    eligible = [item['id'] for item in config['candidates'] if eligible_candidate(item)]
    record_results = []
    if fetch:
        ids = [item['record_id'] for item in config['candidates'] if item.get('record_id')]
        with ThreadPoolExecutor(max_workers=2) as pool:
            record_results = list(pool.map(lambda record_id: fetch_record(record_id, output), ids))
    unchanged = all(sha(root / name) == value for name, value in before.items())
    if not unchanged:
        raise ValueError('An original training/test/protocol source changed during the audit')
    result = {'audited_at': datetime.now(timezone.utc).isoformat(), 'strategy': config['selected_strategy'],
              'status': 'no_eligible_replacement_verified' if not eligible else 'eligible_candidates_found',
              'profiles': profiles, 'requirements': config['requirements'],
              'eligible_candidates': eligible, 'candidates': config['candidates'],
              'remote_metadata_checks': record_results,
              'source_sha256': before, 'original_sources_unchanged': unchanged,
              'model_inference_performed': False, 'test_image_pixels_opened': False,
              'raw_labels_modified': False, 'test_replacement_performed': False,
              'running_training_modified_or_stopped': False,
              'selection_uses_model_test_predictions': False}
    (output / 'audit.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'status': result['status'], 'profiles': profiles, 'eligible_candidates': eligible,
                      'remote_metadata_checks': record_results, 'original_sources_unchanged': unchanged}, ensure_ascii=False))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/test_dataset_reassessment_v1.yaml')
    parser.add_argument('--fetch-records', action='store_true')
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / args.config).read_text(encoding='utf-8'))
    audit(config, fetch=args.fetch_records)
