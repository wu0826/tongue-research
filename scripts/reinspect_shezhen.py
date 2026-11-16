"""Read every source file, decode every image copy, and inventory native feature labels.

This independent reinspection never changes the frozen cohort or trains a model.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.shezhen import compare_objects, read_voc, read_yolo, valid_bbox


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def object_summary(objects_by_key):
    image_counts, box_counts = Counter(), Counter()
    for objects in objects_by_key.values():
        image_counts.update({category for category, _ in objects})
        box_counts.update(category for category, _ in objects)
    return {'images': len(objects_by_key), 'nonempty_images': sum(bool(items) for items in objects_by_key.values()),
            'objects': sum(map(len, objects_by_key.values())), 'category_image_counts': dict(sorted(image_counts.items())),
            'category_object_counts': dict(sorted(box_counts.items()))}


def reinspect(config_path, output):
    config = yaml.safe_load(Path(config_path).read_text(encoding='utf-8'))
    source = ROOT / config['dataset_dir']
    folders = {kind: source / config[key] for kind, key in [('coco', 'coco_dir'), ('yolo', 'yolo_dir'), ('voc', 'xml_dir')]}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths = sorted(path for path in source.rglob('*') if path.is_file())
    inventory, extensions, images, problems, text_payloads = [], Counter(), {}, defaultdict(list), {}
    for index, path in enumerate(paths):
        relative = path.relative_to(ROOT).as_posix()
        suffix = path.suffix.lower()
        data = path.read_bytes()
        record = {'path': relative, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'decoded_or_parsed': ''}
        extensions[suffix] += 1
        try:
            if suffix in {'.jpg', '.jpeg', '.png', '.bmp'}:
                with Image.open(path) as handle:
                    rgb = handle.convert('RGB')
                    rgb.load()
                    pixel = hashlib.sha256(f'{rgb.size[0]}x{rgb.size[1]}'.encode() + rgb.tobytes()).hexdigest()
                    images[path] = {'size': rgb.size, 'pixel': pixel, 'sha256': record['sha256']}
                record['decoded_or_parsed'] = 'image_decoded'
            elif suffix in {'.yaml', '.yml'}:
                text_payloads[path] = yaml.safe_load(data.decode('utf-8-sig'))
                record['decoded_or_parsed'] = 'yaml_parsed'
            elif suffix == '.json':
                text_payloads[path] = json.loads(data.decode('utf-8-sig'))
                record['decoded_or_parsed'] = 'json_parsed'
            elif suffix == '.xml':
                text_payloads[path] = read_voc(path, include_size=True)
                record['decoded_or_parsed'] = 'xml_parsed'
            elif suffix == '.txt':
                text_payloads[path] = data.decode('utf-8-sig')
                record['decoded_or_parsed'] = 'txt_read'
            else:
                problems['unrecognized_file_type'].append(relative)
                record['decoded_or_parsed'] = 'raw_bytes_read'
        except Exception as error:
            problems['file_read_or_decode_error'].append({'path': relative, 'error': str(error)})
            record['decoded_or_parsed'] = 'error'
        inventory.append(record)
        if (index + 1) % 10000 == 0:
            print(json.dumps({'files_read': index + 1, 'of': len(paths)}), flush=True)
    objects = {kind: {} for kind in ('coco_json', 'coco_txt', 'yolo_txt', 'voc_xml')}
    dictionaries, image_count, duplicate_copy_disagreement = {}, Counter(), []
    yolo_dictionary = text_payloads[source / config['yolo_config']]
    dictionaries['yolo_yaml'] = {int(key): value for key, value in yolo_dictionary['names'].items()}
    evidence_rows = []
    for split in ('train', 'val', 'test'):
        payload = text_payloads[folders['coco'] / split / 'annotations' / (split + '.json')]
        dictionaries[split + '_coco_json'] = {int(item['id']): item['name'] for item in payload['categories']}
        names = text_payloads[folders['coco'] / split / 'classes.txt'].splitlines()
        dictionaries[split + '_classes_txt'] = dict(enumerate(names))
        annotations = defaultdict(list)
        for annotation in payload['annotations']:
            annotations[annotation['image_id']].append((int(annotation['category_id']), annotation['bbox']))
        for item in payload['images']:
            key = split + '/' + item['file_name']
            stem = Path(item['file_name']).stem
            copies = [folders['coco'] / split / 'images' / item['file_name'], folders['yolo'] / split / 'images' / item['file_name'],
                      folders['voc'] / split / item['file_name']]
            if not all(path in images for path in copies):
                problems['missing_or_broken_image_copy'].append(key)
                continue
            if len({images[path]['pixel'] for path in copies}) != 1:
                duplicate_copy_disagreement.append(key)
            width, height = images[copies[0]]['size']
            paths_for_labels = {'coco_txt': folders['coco'] / split / 'labels' / (stem + '.txt'),
                               'yolo_txt': folders['yolo'] / split / 'labels' / (stem + '.txt'),
                               'voc_xml': folders['voc'] / split / (stem + '.xml')}
            per_image = {'coco_json': annotations[item['id']]}
            for kind, label_path in paths_for_labels.items():
                try:
                    parsed = text_payloads[label_path][1] if kind == 'voc_xml' else read_yolo(label_path, width, height)
                    per_image[kind] = parsed
                    if kind != 'voc_xml':
                        next_record = 'yolo_detection_rows_parsed'
                        # All source TXT labels, including the previously omitted COCO-side copies, are parsed.
                        text_payloads[label_path] = next_record
                    if not parsed:
                        problems[kind + '_empty'].append(key)
                    if any(not valid_bbox(box, width, height) for _, box in parsed):
                        problems[kind + '_invalid_geometry'].append(key)
                except Exception as error:
                    problems[kind + '_parse_error'].append({'image': key, 'error': str(error)})
            for kind, values in per_image.items():
                objects[kind][key] = values
            for left, right in [('coco_txt', 'yolo_txt'), ('coco_txt', 'voc_xml'), ('coco_json', 'coco_txt')]:
                if left in per_image and right in per_image and not compare_objects(per_image[left], per_image[right]):
                    problems[left + '_vs_' + right + '_disagreement'].append(key)
            image_count[split] += 1
            yolo_ids = sorted({category for category, _ in per_image.get('yolo_txt', [])})
            evidence_rows.append({'source_split': split, 'image_path': copies[1].relative_to(ROOT).as_posix(),
                                  'yolo_annotation_path': paths_for_labels['yolo_txt'].relative_to(ROOT).as_posix(),
                                  'xml_annotation_path': paths_for_labels['voc_xml'].relative_to(ROOT).as_posix(),
                                  'native_positive_ids': json.dumps(yolo_ids),
                                  'native_positive_names': json.dumps([dictionaries['yolo_yaml'].get(category, f'UNDECLARED_ID_{category}') for category in yolo_ids]),
                                  'absent_from_file_means': 'not_recorded; not a clinical absence assertion'})
    unparsed_txt = [path.relative_to(ROOT).as_posix() for path, value in text_payloads.items()
                    if path.suffix.lower() == '.txt' and path.name != 'classes.txt' and value != 'yolo_detection_rows_parsed']
    if unparsed_txt:
        problems['txt_labels_not_paired_to_json_image'].extend(unparsed_txt)
    summaries = {kind: object_summary(values) for kind, values in objects.items()}
    native_counts = summaries['yolo_txt']['category_image_counts']
    selected_path = ROOT / 'data/mixed_tongue_3000_v1/candidate_manifest.csv'
    with selected_path.open(encoding='utf-8-sig') as handle:
        selected = {row['yolo_annotation_path'] for row in csv.DictReader(handle) if row['source_dataset'] == 'shezhen_datasets1'}
    selected_counts = Counter()
    for row in evidence_rows:
        if row['yolo_annotation_path'] in selected:
            selected_counts.update(json.loads(row['native_positive_ids']))
    categories = [{'native_id': index, 'yolo_name': dictionaries['yolo_yaml'].get(index, 'UNDECLARED'),
                   'all_source_positive_images': count, 'selected_1573_positive_images': selected_counts[index]}
                  for index, count in native_counts.items()]
    result = {'files_read': len(paths), 'file_extensions': dict(extensions), 'image_copies_decoded': len(images),
              'source_unique_image_entries': dict(image_count), 'three_image_copies_pixel_disagree': duplicate_copy_disagreement,
              'local_readme_or_annotation_guideline': [str(path) for path in paths if path.suffix.lower() in {'.md', '.pdf', '.docx'}],
              'native_dictionaries': dictionaries, 'annotation_formats': summaries, 'native_feature_positive_image_counts': categories,
              'problems': {key: {'count': len(values), 'examples': values[:10]} for key, values in problems.items()},
              'conclusion': 'Native tongue-feature category labels and boxes exist. They are not constitution labels or TonguExpert severity categories.',
              'clinical_label_accuracy_verified': False, 'formal_training_started': False, 'frozen_cohort_modified': False}
    (output / 'full_reinspection.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    write_csv(output / 'file_inventory.csv', inventory)
    write_csv(output / 'native_feature_evidence.csv', evidence_rows)
    write_csv(output / 'native_feature_counts.csv', categories)
    print(json.dumps({'files_read': len(paths), 'images_decoded': len(images), 'formats': summaries,
                      'issue_counts': {key: len(value) for key, value in problems.items()}}), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/shezhen_audit.yaml')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/shezhen_reinspection')
    args = parser.parse_args()
    reinspect(args.config, args.output_dir)
