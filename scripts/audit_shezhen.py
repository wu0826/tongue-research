"""Audit all released formats and cross-dataset image leakage without training."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.holdout import UnionFind, near_pairs, perceptual_hashes
from datasets.shezhen import compare_objects, positive_class_names, read_voc, read_yolo, valid_bbox
from datasets.splits import image_hashes
from datasets.tonguexpert import file_digest


def save_csv(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(settings, root):
    root = Path(root)
    source = root / settings['dataset_dir']
    coco, yolo, voc = [source / settings[key] for key in ('coco_dir', 'yolo_dir', 'xml_dir')]
    out = root / settings['output_dir']
    out.mkdir(parents=True, exist_ok=True)
    yolo_config = yaml.safe_load((source / settings['yolo_config']).read_text(encoding='utf-8'))
    rows, all_hashes, split_summaries, category_versions = [], [], {}, {}
    issues, annotation_sources, class_lists = defaultdict(list), [], {}
    category_objects, category_images = Counter(), Counter()
    category_map = None
    for split in ('train', 'val', 'test'):
        annotation_path = coco / split / 'annotations' / (split + '.json')
        payload = json.loads(annotation_path.read_text(encoding='utf-8'))
        categories = {int(item['id']): item['name'] for item in payload['categories']}
        category_versions[split] = categories
        if category_map is None:
            category_map = categories
        if category_map != categories:
            issues['coco_category_disagreement'].append(split)
        class_path = coco / split / 'classes.txt'
        class_lists[split] = class_path.read_text(encoding='utf-8-sig').splitlines() if class_path.exists() else []
        annotation_sources.append({'path': annotation_path.relative_to(root).as_posix(), 'sha256': file_digest(annotation_path)})
        objects_by_image = defaultdict(list)
        identifiers = [item['id'] for item in payload['images']]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError('Duplicate COCO image ID within a split')
        identifier_set = set(identifiers)
        for item in payload['annotations']:
            if item['image_id'] not in identifier_set:
                issues['orphan_annotation'].append(item['id'])
            objects_by_image[item['image_id']].append((int(item['category_id']), item['bbox']))
        totals = Counter(images=len(payload['images']), annotations=len(payload['annotations']))
        json_names = {item['file_name'] for item in payload['images']}
        json_folded = {value.casefold() for value in json_names}
        for format_name, directory in [('coco', coco / split / 'images'), ('yolo', yolo / split / 'images'), ('voc', voc / split)]:
            actual = {path.name for path in directory.iterdir() if path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}}
            issues['unregistered_' + format_name].extend(f'{split}/{name}' for name in actual if name.casefold() not in json_folded)
        for item in payload['images']:
            name = item['file_name']
            image_path = coco / split / 'images' / name
            key = f'{split}/{name}'
            valid = True
            try:
                file_hash, pixel_hash = image_hashes(image_path)
                with Image.open(image_path) as handle:
                    rgb = handle.convert('RGB')
                    width, height = rgb.size
                    phash, dhash = perceptual_hashes(rgb)
                if (width, height) != (item['width'], item['height']):
                    issues['image_dimension_mismatch'].append(key)
                    valid = False
                objects = objects_by_image[item['id']]
                if not objects:
                    issues['no_annotation'].append(key)
                    valid = False
                if any(category not in categories or not valid_bbox(box, width, height, settings['bbox_tolerance_pixels'])
                       for category, box in objects):
                    issues['invalid_coco_object'].append(key)
                    valid = False
                for category, box in objects:
                    category_objects[category] += 1
                category_images.update(set(category for category, box in objects))
                copies_agree = True
                for format_name, other_path in [('yolo', yolo / split / 'images' / name), ('voc', voc / split / name)]:
                    if file_digest(other_path) != file_hash:
                        _, other_pixel = image_hashes(other_path)
                        issues[format_name + '_file_differs'].append(key)
                        if other_pixel != pixel_hash:
                            issues[format_name + '_pixels_differ'].append(key)
                            valid = False
                            copies_agree = False
                yolo_path = yolo / split / 'labels' / (Path(name).stem + '.txt')
                voc_path = voc / split / (Path(name).stem + '.xml')
                yolo_objects = read_yolo(yolo_path, width, height)
                voc_filename, voc_objects, voc_size = read_voc(voc_path, include_size=True)
                totals['images_with_yolo_annotation'] += bool(yolo_objects)
                totals['images_with_voc_annotation'] += bool(voc_objects)
                if voc_size != (width, height):
                    issues['voc_size_mismatch'].append(key)
                if any(category >= yolo_config['nc'] for category, box in yolo_objects):
                    issues['yolo_nc_out_of_range'].append(key)
                consensus = (copies_agree and bool(yolo_objects) and bool(voc_objects) and voc_size == (width, height) and
                             compare_objects(yolo_objects, voc_objects, settings['bbox_tolerance_pixels']) and
                             all(category in categories and valid_bbox(box, width, height, settings['bbox_tolerance_pixels'])
                                 for category, box in yolo_objects + voc_objects))
                totals['consensus_valid_images'] += consensus
                if voc_filename != name:
                    issues['voc_filename_mismatch'].append(key)
                if not compare_objects(objects, yolo_objects, settings['bbox_tolerance_pixels']):
                    issues['yolo_object_mismatch'].append(key)
                if not compare_objects(objects, voc_objects, settings['bbox_tolerance_pixels']):
                    issues['voc_object_mismatch'].append(key)
                # Format disagreement is retained for review; COCO annotations remain canonical.
                label_ids = sorted(set(category for category, box in objects))
                safe_names = positive_class_names(objects, categories, range(18))
                rows.append({'sample_id': f'shezhen:{split}:{Path(name).stem}', 'source_split': split,
                             'image_path': image_path.relative_to(root).as_posix(), 'annotation_path': annotation_path.relative_to(root).as_posix(),
                             'coco_image_id': item['id'], 'sha256': file_hash, 'pixel_sha256': pixel_hash,
                             'width': width, 'height': height, 'phash': f'{phash:016x}', 'dhash': f'{dhash:016x}',
                             'annotation_count': len(objects), 'native_category_ids': json.dumps(label_ids),
                             'safe_positive_names': json.dumps(safe_names), 'structurally_valid': int(valid),
                             'consensus_valid': int(consensus), 'consensus_annotation_count': len(yolo_objects),
                             'consensus_category_ids': json.dumps(sorted({category for category, box in yolo_objects})),
                             'consensus_positive_names': json.dumps(positive_class_names(yolo_objects, categories, range(18))),
                             'yolo_annotation_path': yolo_path.relative_to(root).as_posix(), 'yolo_sha256': file_digest(yolo_path),
                             'xml_annotation_path': voc_path.relative_to(root).as_posix(), 'xml_sha256': file_digest(voc_path),
                             'group_id': '', 'cross_dataset_excluded': 0})
                all_hashes.append((phash, dhash))
                totals['images_with_annotation'] += bool(objects)
            except Exception as error:
                issues['unreadable_or_unpaired'].append({'image': key, 'error': str(error)})
        split_summaries[split] = dict(totals)
        print(json.dumps({'audit_split_finished': split, 'images': totals['images']}), flush=True)
    union = UnionFind(len(rows))
    seen_file, seen_pixel, exact_edges = {}, {}, []
    for index, row in enumerate(rows):
        for table, value in [(seen_file, row['sha256']), (seen_pixel, row['pixel_sha256'])]:
            if value in table:
                left = table[value]
                union.union(left, index)
                exact_edges.append((left, index))
            table[value] = index
    near = list(near_pairs(all_hashes, threshold=settings['near_hash_threshold']))
    for left, right, *_ in near:
        union.union(left, right)
    for index, row in enumerate(rows):
        row['group_id'] = rows[union.find(index)]['sample_id']
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row['group_id']].append(index)
    split_crossing_groups = [group for group, indices in groups.items() if len({rows[i]['source_split'] for i in indices}) > 1]
    external, overlap_pairs = {}, []
    for label, manifest in [('tonguexpert', settings['tonguexpert_manifest']), ('old_dataset', settings['old_manifest'])]:
        with (root / manifest).open(encoding='utf-8-sig') as handle:
            other = list(csv.DictReader(handle))
        other_hashes = []
        for row in other:
            if row.get('phash') and row.get('dhash'):
                other_hashes.append((int(row['phash'], 16), int(row['dhash'], 16)))
            else:
                with Image.open(root / row['image_path']) as handle:
                    other_hashes.append(perceptual_hashes(handle.convert('RGB')))
        exact_lookup = defaultdict(list)
        for row in other:
            exact_lookup[row['pixel_sha256']].append(row)
        exact_hits, near_hits = [], []
        for index, row in enumerate(rows):
            for match in exact_lookup.get(row['pixel_sha256'], []):
                exact_hits.append({'left': index, 'other_image': match['image_path'], 'other_split': match['split']})
        for left, right, phash, dhash in near_pairs(all_hashes, other_hashes, settings['near_hash_threshold']):
            near_hits.append({'left': left, 'other_image': other[right]['image_path'], 'other_split': other[right]['split'],
                              'phash_distance': phash, 'dhash_distance': dhash})
        excluded_groups = {rows[item['left']]['group_id'] for item in exact_hits + near_hits}
        for row in rows:
            if row['group_id'] in excluded_groups:
                row['cross_dataset_excluded'] = 1
        external[label] = {'other_images': len(other), 'exact_hits': len(exact_hits), 'near_candidate_hits': len(near_hits),
                           'matched_images': len({item['left'] for item in exact_hits + near_hits})}
        overlap_pairs.extend({'dataset': label, 'sample_id': rows[item['left']]['sample_id'], **{key: value for key, value in item.items() if key != 'left'}}
                             for item in exact_hits + near_hits)
    yaml_names = {int(key): value for key, value in yolo_config['names'].items()}
    dictionary_conflicts = []
    for category, name in category_map.items():
        if yaml_names.get(category) != name:
            dictionary_conflicts.append({'id': category, 'coco': name, 'yaml': yaml_names.get(category)})
    for split, names in class_lists.items():
        for category, name in category_map.items():
            observed = names[category] if category < len(names) else None
            if observed != name:
                dictionary_conflicts.append({'split': split, 'id': category, 'coco': name, 'classes_txt': observed})
    report = {'canonical_images': len(rows), 'format_count': 3, 'unique_pixels': len(seen_pixel),
              'splits': split_summaries, 'categories': category_map, 'category_object_counts': dict(category_objects),
              'category_image_counts': dict(category_images), 'issues': {key: {'count': len(values), 'examples': values[:10]} for key, values in issues.items()},
              'dictionary_conflicts': dictionary_conflicts, 'yaml_nc': yolo_config['nc'],
              'active_categories': len(category_objects), 'exact_edges': len(set(exact_edges)),
              'near_candidate_edges': len(near), 'groups': len(groups), 'largest_group': max(map(len, groups.values())),
              'groups_crossing_original_splits': len(split_crossing_groups), 'external_overlap': external,
              'annotation_sources': annotation_sources, 'source_dataset_url': settings['source_dataset_url'],
              'source_paper_url': settings['source_paper_url'],
              'human_provenance': 'Release authors state doctor-guided labels and paper states licensed-practitioner verification; no per-image annotator identity in local files',
              'subject_identity_verified': False, 'training_started': False,
              'safe_image_level_labels': 'positive presence only for unambiguous native IDs 0..17; unlisted classes unknown, not negative',
              'four_tonguexpert_heads_directly_compatible': False}
    save_csv(out / 'image_registry.csv', rows)
    (out / 'audit_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    (out / 'cross_dataset_matches.json').write_text(json.dumps(overlap_pairs, indent=2, ensure_ascii=False), encoding='utf-8')
    (out / 'near_pairs.json').write_text(json.dumps([{'left': rows[l]['sample_id'], 'right': rows[r]['sample_id'], 'phash': p, 'dhash': d} for l, r, p, d in near], indent=2), encoding='utf-8')
    print(json.dumps({'status': 'audited', 'images': len(rows), 'unique_pixels': len(seen_pixel), 'cross_dataset': external}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/shezhen_audit.yaml')
    args = parser.parse_args()
    audit(yaml.safe_load(args.config.read_text(encoding='utf-8')), ROOT)


if __name__ == '__main__':
    main()
