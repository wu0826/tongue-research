"""Quarantine-only manual-label validation. Never calls a model or edits current test."""
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path

from PIL import Image

from .holdout import near_pairs, perceptual_hashes
from .splits import image_hashes


def physician_evidence_ready(evidence):
    # This consumes a documented primary-source review; it does not establish credentials from a keyword.
    return bool(evidence.get('review_status') == 'approved_for_current_four_tasks'
            and evidence.get('annotated_by_TCM_physicians') is True
            and evidence.get('all_four_are_observed_manual_targets') is True
            and evidence.get('schema_matches_current_tasks') is True
            and evidence.get('primary_source_url') and evidence.get('source_snapshot_path')
            and evidence.get('source_snapshot_sha256') and evidence.get('review_rationale')
            and evidence.get('source_id') and evidence.get('labels_sha256') and evidence.get('task_schema'))


def validate_rows(rows, tasks):
    if not rows:
        raise ValueError('A template or an empty file is not an external test dataset')
    for key in ('sample_id', 'image_path'):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError('Duplicated ' + key)
    for row in rows:
        if row['annotation_kind'] != 'manual':
            raise ValueError('Predictions/pseudo-labels are not test ground truth')
        if not row.get('source_id') or not row.get('patient_id'):
            raise ValueError('Source and validated patient mapping required for this external benchmark')
        for task, spec in tasks.items():
            if row.get(task) not in spec['classes']:
                raise ValueError('Missing or incompatible original manual category: ' + task)


def verify_quarantine(config, root, labels_path, evidence_path):
    root = Path(root).resolve()
    quarantine = (root / config['quarantine_dir']).resolve()
    def contained(path):
        absolute = Path(path).resolve()
        if not absolute.is_relative_to(quarantine):
            raise ValueError('Intake paths must stay inside the quarantine directory')
        return absolute
    labels_path, evidence_path = contained(labels_path), contained(evidence_path)
    evidence = json.loads(evidence_path.read_text(encoding='utf-8'))
    if not physician_evidence_ready(evidence):
        raise ValueError('Primary physician/annotation/schema evidence has not passed review')
    snapshot = (root / evidence['source_snapshot_path']).resolve()
    if not snapshot.is_relative_to(root) or hashlib.sha256(snapshot.read_bytes()).hexdigest() != evidence['source_snapshot_sha256']:
        raise ValueError('Primary source evidence snapshot missing or changed')
    import yaml
    baseline = yaml.safe_load((root / config['baseline_config']).read_text(encoding='utf-8'))
    with labels_path.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    labels_sha = hashlib.sha256(labels_path.read_bytes()).hexdigest()
    if labels_sha != evidence['labels_sha256']:
        raise ValueError('Label file differs from the physician/provenance review')
    if evidence['task_schema'] != {task: spec['classes'] for task, spec in baseline['tasks'].items()}:
        raise ValueError('Reviewed task definitions differ from current categories')
    if any(r.get('source_id') != evidence['source_id'] for r in rows):
        raise ValueError('Another source entered the reviewed annotation file')
    validate_rows(rows, baseline['tasks'])
    metadata = json.loads((root / config['protected_metadata']).read_text(encoding='utf-8'))
    protected_path = root / config['protected_manifest']
    if hashlib.sha256(protected_path.read_bytes()).hexdigest() != metadata['full_manifest_sha256']:
        raise ValueError('Protected TonguExpert registry changed')
    with protected_path.open(encoding='utf-8-sig', newline='') as handle:
        protected = list(csv.DictReader(handle))
    forbidden = {r[key] for r in protected for key in ('sha256', 'pixel_sha256')}
    protected_hashes = [(int(r['phash'], 16), int(r['dhash'], 16)) for r in protected]
    hashes, verified = [], []
    seen_pixels = set()
    for row in rows:
        image_path = contained(quarantine / row['image_path'])
        file_hash, pixel_hash = image_hashes(image_path)
        if file_hash in forbidden or pixel_hash in forbidden or pixel_hash in seen_pixels:
            raise ValueError('Exact overlap with protected data or duplicate external pixels')
        seen_pixels.add(pixel_hash)
        with Image.open(image_path) as handle:
            hashes.append(perceptual_hashes(handle.convert('RGB')))
        verified.append({**row, 'sha256': file_hash, 'pixel_sha256': pixel_hash})
    cross_near = list(near_pairs(hashes, protected_hashes, config['near_hash_threshold']))
    if cross_near:
        raise ValueError('Known near-duplicate candidate overlaps protected data; quarantine for adjudication')
    within_near = list(near_pairs(hashes, threshold=config['near_hash_threshold']))
    if any(rows[a]['patient_id'] != rows[b]['patient_id'] for a, b, _, _ in within_near):
        raise ValueError('Near-duplicate external images have conflicting patient identities')
    counts = {task: dict(Counter(r[task] for r in rows)) for task in baseline['tasks']}
    if any(set(counts[t]) != set(spec['classes']) for t, spec in baseline['tasks'].items()):
        raise ValueError('External candidate does not cover all original task classes')
    output = root / config['output_dir']
    output.mkdir(parents=True, exist_ok=True)
    # Frozen candidate is still not a test manifest. Only plan adoption after this data-only audit.
    fingerprint = hashlib.sha256(labels_path.read_bytes() + evidence_path.read_bytes()).hexdigest()
    destination = output / f'verified_candidate_{fingerprint[:12]}.json'
    if hashlib.sha256(protected_path.read_bytes()).hexdigest() != metadata['full_manifest_sha256']:
        raise ValueError('Protected registry changed during intake')
    result = {'status': 'data_checks_passed_for_integration_planning', 'images': len(rows),
              'patients': len({(r['source_id'], r['patient_id']) for r in rows}), 'class_counts': counts,
              'rows': verified, 'labels_sha256': hashlib.sha256(labels_path.read_bytes()).hexdigest(),
              'evidence_sha256': hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
              'protected_manifest_sha256': metadata['full_manifest_sha256'], 'cross_near': cross_near,
              'patient_id_scope': 'External within-source mapping reviewed; no claim of cross-institution identity linkage',
              'within_patient_near_pairs': len(within_near), 'test_adopted': False, 'model_inference_performed': False}
    if destination.exists() and json.loads(destination.read_text(encoding='utf-8')) != result:
        raise ValueError('Existing candidate audit differs; retain old evidence and create a new intake version')
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    return result
