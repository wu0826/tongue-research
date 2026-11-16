"""Export existing native feature labels; never predicts labels or changes image membership."""
import csv
import json
from collections import Counter
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.mixed_tongue import load_mixed_config, read_csv, SHEZHEN
from datasets.shezhen import read_yolo
from datasets.tonguexpert import file_digest


def native_presence_labels(objects, names):
    observed = {category for category, _ in objects}
    if not observed <= set(names):
        raise ValueError('Undeclared category in YOLO namespace')
    return {name: 1 if category in observed else -100 for category, name in sorted(names.items())}


def export(config_path=ROOT / 'configs/mixed_tongue_3000.yaml'):
    config, _, policy = load_mixed_config(config_path, ROOT)
    directory = ROOT / config['manifest_dir']
    cohort_path = directory / config['manifest']
    cohort_metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
    if file_digest(cohort_path) != cohort_metadata['manifest_sha256']:
        raise ValueError('Frozen candidate cohort changed')
    records, counts, boxes = [], Counter(), 0
    for row in read_csv(cohort_path):
        if row['source_dataset'] != SHEZHEN:
            continue
        annotation = ROOT / row['yolo_annotation_path']
        if file_digest(annotation) != row['yolo_sha256']:
            raise ValueError('Native annotation file changed')
        with Image.open(ROOT / row['image_path']) as handle:
            width, height = handle.size
        objects = read_yolo(annotation, width, height)
        presence = native_presence_labels(objects, policy['native_classes'])
        positive_ids = sorted({category for category, _ in objects})
        counts.update(name for name, value in presence.items() if value == 1)
        boxes += len(objects)
        records.append({'sample_id': row['sample_id'], 'split': row['split'], 'label_namespace': 'yolo_txt',
                        'image_path': row['image_path'], 'annotation_path': row['yolo_annotation_path'],
                        'annotation_sha256': row['yolo_sha256'], 'native_positive_ids': json.dumps(positive_ids),
                        'native_positive_names': json.dumps([policy['native_classes'][key] for key in positive_ids]),
                        **presence})
    destination = ROOT / config['source_feature_manifest']
    if destination.exists():
        raise FileExistsError('Native feature export is versioned; do not overwrite')
    with destination.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    metadata = {'manifest_sha256': file_digest(destination), 'cohort_manifest_sha256': file_digest(cohort_path),
                'native_classes': policy['native_classes'], 'native_dictionary_sha256': file_digest(ROOT / policy['native_dictionary']),
                'source_images': len(records), 'native_objects': boxes, 'positive_feature_image_counts': dict(counts),
                'label_values': {'positive_annotated_feature': 1, 'not_recorded': -100},
                'clinical_negatives_inferred': False, 'labels_newly_annotated': False,
                'cohort_membership_changed': False, 'training_started': False}
    destination.with_suffix('.metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(metadata), flush=True)
    return metadata


if __name__ == '__main__':
    export()
