"""Retrieve public evidence only; do not submit forms, infer labels or download unqualified image data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import ssl
import urllib.request
import xml.etree.ElementTree as ET

import yaml

ROOT = Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def analyze_source(body, kind):
    if kind == 'json':
        item = json.loads(body)
        metadata = item.get('metadata', {})
        return {'title': metadata.get('title'), 'record_id': item.get('id'),
                'access_right': metadata.get('access_right'), 'license': metadata.get('license'),
                'description': metadata.get('description'),
                'files': [{'name': f.get('key'), 'size': f.get('size'), 'checksum': f.get('checksum'),
                           'url': f.get('links', {}).get('self')} for f in item.get('files', [])]}
    document = ET.fromstring(body)
    text = ' '.join(document.itertext())
    links = sorted({value for element in document.iter() for key, value in element.attrib.items()
                    if key.endswith('href') and value.startswith(('http://', 'https://'))})
    evidence = []
    for element in document.iter('p'):
        paragraph = ' '.join(element.itertext())
        if re.search(r'physician|annotat|data availab|code availab|github|zenodo|correspond', paragraph, re.I):
            evidence.append(paragraph)
    return {'title': ' '.join(document.findtext('.//article-title', default='').split()),
            'characters': len(text), 'relevant_paragraphs': evidence,
            'links': links, 'correspondence_emails': sorted(set(re.findall(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}', text))),
            'interpretation': 'Retrieved original source text, not automatic proof of complete labels or physician credentials'}


def fetch(item, directory):
    try:
        request = urllib.request.Request(item['url'], headers={'User-Agent': 'TongueResearchDataIntake/1.0'})
        with urllib.request.urlopen(request, timeout=20, context=ssl.create_default_context()) as response:
            body = response.read(12 * 1024 * 1024)
        result = analyze_source(body, item['format'])
        fingerprint = sha(body)
        path = directory / f"{item['id']}_{fingerprint[:12]}.{item['format']}"
        if not path.exists():
            path.write_bytes(body)
        return {'id': item['id'], 'url': item['url'], 'status': 'retrieved',
                'sha256': fingerprint, 'snapshot': path.name, 'analysis': result}
    except Exception as error:
        return {'id': item['id'], 'url': item['url'], 'status': 'not_retrieved', 'error': str(error)}


def prepare(config, root=ROOT):
    root = Path(root)
    if config['model_evaluation_enabled'] or config['training_enabled'] or config['adoption_enabled']:
        raise ValueError('This stage is evidence acquisition and an integration plan only')
    output, quarantine = root / config['output_dir'], root / config['quarantine_dir']
    evidence = output / 'evidence'
    evidence.mkdir(parents=True, exist_ok=True)
    quarantine.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda item: fetch(item, evidence), config['source_fetch']))
    summary = {'retrieved_at': datetime.now(timezone.utc).isoformat(), 'sources': results,
               'source_review': config['source_review'], 'raw_dataset_images_downloaded': False,
               'test_adopted': False, 'messages_or_access_forms_submitted': False}
    snapshot = output / ('source_acquisition_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.json')
    snapshot.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    (output / 'source_acquisition_latest.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    template = quarantine / 'labels.template.csv'
    if not template.exists():
        template.write_text('sample_id,image_path,patient_id,source_id,annotation_kind,coating_color,body_color,fissure,toothmark\n', encoding='utf-8')
    print(json.dumps({'sources': [{k: value[k] for k in ('id', 'status')} for value in results],
                      'raw_images_downloaded': False, 'test_adopted': False}))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/external_test_intake_v1.yaml')
    args = parser.parse_args()
    prepare(yaml.safe_load((ROOT / args.config).read_text(encoding='utf-8')))
