"""Assemble and validate the crop-ensemble workbook inputs and export."""
import argparse
import json
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree
from zipfile import ZipFile

SCORES = ('accuracy', 'auc', 'precision', 'recall', 'macro_f1')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def assemble(output):
    report = read(output / 'development_methods.json')
    config = report['config']
    if report['status'] != 'development_complete' or report['test_model_inference']:
        raise ValueError('Expected validated development results with no test inference')
    seeds = list(report['seeds'].values())
    avg = lambda arm, key: mean(seed['development_selected']['arms'][arm]['ensemble']['metrics']['mean'][key]
                               for seed in seeds)
    delta = avg('roi', 'macro_f1') - avg('original', 'macro_f1')
    summary = [
        ['資料', 'TonguExpert', None, '訓練 1284 張，開發 143 張'],
        ['裁切', 'YOLO11s-seg 黑底遮罩裁切', None, '訓練三折折外，開發採鎖定分割權重'],
        ['訓練', '24 條完整微調軌跡', None, '兩種輸入 × 四個成員 × 三個 seeds，每條 100 epochs'],
        ['原圖集成', '四項平均 Macro-F1', avg('original', 'macro_f1'), '三 seeds 平均'],
        ['裁切集成', '四項平均 Macro-F1', avg('roi', 'macro_f1'), '三 seeds 平均'],
        ['配對差值', '裁切集成減原圖集成', delta, '三 seeds 平均 Macro-F1 差值'],
        ['封存 test', '未推論', None, '本次一律使用開發集報告'],
        ['資料來源', '開發結果與逐 epoch 證據', None, 'development_methods.json、protocol.json、runs/'],
    ]
    metrics, contrasts, traces = [], [], []
    for seed, data in report['seeds'].items():
        for endpoint, result in data.items():
            for arm, members in result['arms'].items():
                for model, member in members.items():
                    epoch = member['epoch']
                    if isinstance(epoch, dict):
                        epoch = ', '.join(f'{m} {e}' for m, e in epoch.items())
                    scores = member['metrics']
                    for task, values in {**scores['tasks'], 'mean': scores['mean']}.items():
                        metrics.append([seed, endpoint, arm, model, epoch, task, values.get('num_targets'),
                                        *(values[key] for key in SCORES)])
            diffs = [('crop_minus_original', model, 'roi', values)
                     for model, values in result['crop_minus_original'].items()]
            diffs.extend(('ensemble_minus_member', model, arm, values)
                         for arm, models in result['ensemble_minus_member'].items() for model, values in models.items())
            for comparison, model, arm, values in diffs:
                for task, scores in values.items():
                    for metric, sample in scores.items():
                        lower, upper = sample['ci95'] if sample['ci95'] is not None else (None, None)
                        contrasts.append([seed, endpoint, arm, comparison, model, task, metric, sample['delta'],
                                          lower, upper, sample['valid_draws']])
    for model in config['models']:
        for seed in config['seeds']:
            for arm in ('original', 'roi'):
                directory = output / 'runs' / model / str(seed) / arm
                selected = read(directory / 'result.json')['best_epoch']
                for epoch in range(1, config['training']['epochs'] + 1):
                    item = read(directory / f'epoch_{epoch:03d}.json')
                    if item['epoch'] != epoch:
                        raise ValueError(f'Unexpected epoch within {directory}')
                    for task, values in item['validation'].items():
                        traces.append([model, seed, arm, epoch, epoch == selected, task, values['num_targets'],
                                       item['loss'], *(values[key] for key in SCORES)])
    return [
        {'name': '摘要', 'headers': ['項目', '條件', '分數／差值', '說明'], 'rows': summary, 'percent_columns': [2]},
        {'name': '開發指標', 'headers': ['seed', 'endpoint', '輸入', '模型', 'epoch', '任務', 'n', *SCORES],
         'rows': metrics, 'percent_columns': list(range(7, 12))},
        {'name': '配對差值', 'headers': ['seed', 'endpoint', '輸入', '比較', '模型', '任務', '指標',
                                     '差值', '95% CI 下限', '95% CI 上限', '有效抽樣數'],
         'rows': contrasts, 'percent_columns': [7, 8, 9]},
        {'name': '逐 epoch', 'headers': ['模型', 'seed', '輸入', 'epoch', '開發選定', '任務', 'n', 'loss', *SCORES],
         'rows': traces, 'percent_columns': list(range(8, 13))},
    ]


def verify(output):
    tables = read(output / 'report_tables.json')
    workbook = output / 'DL_result.xlsx'
    ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with ZipFile(workbook) as archive:
        if archive.testzip() is not None:
            raise ValueError('Corrupted workbook')
        root = ElementTree.fromstring(archive.read('xl/workbook.xml'))
        if [sheet.attrib['name'] for sheet in root.findall('m:sheets/m:sheet', ns)] != [t['name'] for t in tables]:
            raise ValueError('Workbook sheet mismatch')
        for index, table in enumerate(tables, 1):
            rows = ElementTree.fromstring(archive.read(f'xl/worksheets/sheet{index}.xml')).findall('m:sheetData/m:row', ns)
            if len(rows) != len(table['rows']) + 1:
                raise ValueError(f"Unexpected row count: {table['name']}")
    return {'workbook': str(workbook), 'sheets': {t['name']: len(t['rows']) for t in tables}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['assemble', 'verify'])
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.action == 'assemble':
        path = args.output / 'report_tables.json'
        payload = assemble(args.output)
    else:
        path = args.output / 'report_verified.json'
        payload = verify(args.output)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


if __name__ == '__main__':
    main()
