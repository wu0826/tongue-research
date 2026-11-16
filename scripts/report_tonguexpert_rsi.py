"""Stdlib-only RSI report: all candidates/seeds, fixed-budget metrics and limitations."""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
NAMES = {'vit_b_16': 'ViT-B/16', 'resnet50': 'ResNet50', 'efficientnet_v2_s': 'EfficientNetV2-S', 'convnext_tiny': 'ConvNeXt-Tiny'}
METRICS = ['ACC', 'AUC', 'Precision', 'Recall', 'F1-score']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def pct(value):
    return 'undefined' if value is None else f'{100 * value:.2f}'


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def report(output):
    output = Path(output)
    protocol = read(output / 'protocol.json')
    search = read(output / 'search_selection.json')
    final = read(output / 'final_test.json')
    session = read(output / 'sealed_test_session.json')
    if (session['status'] != 'completed' or session['frozen'] != final['frozen']
            or session['final_report_sha'] != hashlib.sha256((output / 'final_test.json').read_bytes()).hexdigest()):
        raise ValueError('Sealed test report does not match its completed immutable session')
    rows, csv_records, resource_rows = [], [], []
    for model in final['selection']['confirmation']:
        for group, paths in [('baseline', model['baseline_cases']), ('candidate', model['candidate_cases'])]:
            if group == 'candidate' and paths == model['baseline_cases']:
                continue
            reports = [read(ROOT / path / 'report.json') for path in paths]
            for value in reports:
                csv_records.append({'model': model['model'], 'group': group, 'candidate': value['config']['candidate_id'],
                                    'seed': value['seed'], **value['metrics']})
            means = []
            for metric in METRICS:
                numbers = [r['metrics'][metric] for r in reports]
                means.append(f'{pct(statistics.mean(numbers))} ± {100 * statistics.stdev(numbers):.2f}'
                             if all(v is not None for v in numbers) else 'undefined')
            rows.append([NAMES[model['model']], reports[0]['config']['candidate_id'], *means])
            resource_rows.append([NAMES[model['model']], reports[0]['config']['candidate_id'],
                                  f"{max(r['peak_allocated'] for r in reports)/2**30:.2f}",
                                  f"{max(r['peak_reserved'] for r in reports)/2**30:.2f}",
                                  f"{sum(r['recorded_seconds'] for r in reports)/3600:.2f}"])
    with (output / 'confirmation_metrics.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_records[0]))
        writer.writeheader()
        writer.writerows(csv_records)
    inner_rows = [[r['proposal']['id'], str(r['proposal']['overrides']),
                   f"{100*r['decision']['mean_accuracy_gain']:+.2f}",
                   f"{100*r['decision']['mean_f1_gain']:+.2f}", r['decision']['winning_pairs'], r['decision']['accepted']]
                  for r in search['results']]
    test_rows = [[label, *[pct(value['metrics'][m]) for m in METRICS], value['images'], value['known_targets']]
                 for label, value in final['results'].items()]
    chosen = final['results']['selected_pipeline']
    ci = chosen['uncertainty']['ACC_95pct']
    checks = [read(path) for path in (output / 'runs').rglob('verification.json')]
    status = '已達到預先指定的90%點估計目標' if final['target_reached'] else '未達到預先指定的90%目標；如實保留結果，不依test重選模型'
    lines = ['# TonguExpert RSI 實驗結果', '', status + '。', '',
             f"協定建立於 {protocol['created_at']}；protocol SHA256：`{protocol['protocol_sha']}`。", '',
             '## 評估定義與誠信控制', '',
             '主要指標為四項舌象任務的已知標籤ACC等權平均；不是四項同時正確率，也不表示每項均>=90%。Precision／Recall／F1為macro，AUC為macro OvR。unknown不當陰性。', '',
             '只使用TonguExpert，原1284 train／143開發val不變；搜尋限train內三folds。143 val已用於歷史研究，多seed確認及最終模型選擇仍屬開發程序；test直到final_selection鎖定後才推論。無patient_id，不能保證受試者層級獨立。', '',
             '## 內層完整候選與第二輪決策', '',
             table(['候選', '唯一變更／組合', 'ACC增益(pp)', 'F1增益(pp)', '正增益folds', '通過'], inner_rows), '',
             f"內層鎖定候選：`{search['proposal']['id']}`。完整文獻對照見 ../../RSI_EXPERIMENT.md；每案例candidate_review.json在訓練前記錄方法及限制。", '',
             '## 四模型三seed確認：固定epoch100', '',
             '數字為seed42／43／44平均 ± 樣本標準差，單位%。未只選最高seed。各模型按固定規則決定是否採用候選。', '',
             table(['模型', '設定', *METRICS], rows), '',
             '### 確認階段資源成本', '',
             table(['模型', '設定', '已記錄最大allocated(GiB)', '已記錄最大reserved(GiB)', '三seed已記錄fit時間(h)'], resource_rows), '',
             '顯存是PyTorch統計，不包含其他程序。時間涵蓋各worker已回報的訓練／驗證／儲存，排除初始化、獨立驗證與中斷程序未回報部分；逐案例原始值保留在report.json。', '',
             '## 最終鎖定模型與一次test session', '',
             f"模型：{NAMES[final['selection']['model']]}，設定：`{final['selection']['proposal']['id']}`，固定seed42／epoch100。選擇依三seed開發val平均ACC、其次F1，再model_name；test不參與選擇。", '',
             table(['預先指定管線', *[m+' (%)' for m in METRICS], '標註影像', '已知targets'], test_rows), '',
             f"選定管線ACC的群組bootstrap 95%區間為 {pct(ci[0])}%～{pct(ci[1])}%。區間描述此固定模型的test抽樣不確定性，不涵蓋訓練seed變異；點估計達標不代表下界也達標或臨床有效。", '',
             '### 選定管線逐任務結果', '',
             table(['任務', 'support', *[m+' (%)' for m in METRICS]],
                   [[task, value['num_targets'], *[pct(value[key]) for key in ['accuracy','auc','precision','recall','macro_f1']]]
                    for task, value in chosen['tasks'].items()]), '',
             '## 驗證與重現', '',
             f'- {len(checks)} 個實際訓練案例保存獨立FP32重載／CSV／手動標籤coverage／實際AdamW更新數／scheduler／初始化與class weights核對；全部通過：{all(v["status"] == "passed" for v in checks)}。',
             '- protocol.json、固定folds、每案例proposal／metadata／history／predictions／best與固定100／resume權重全部保存。失敗attempt及中斷不刪除。',
             '- sealed_test_session.json鎖定模型及權重hash；final_test.json與機率CSV保存最終結果。沒有依test改標籤、排除難例、選seed、選epoch或調推論門檻。',
             '- 非candidate的程式修正、資料問題或協定變更須保留原因並新立版本，不能覆蓋已產生結果。ROI／Mask Adapter未自動加入本輪預算。', '',
             '```powershell',
             '& C:/Users/abc09/miniforge3/Scripts/conda.exe run -n tongue-research python -B -m unittest discover -s tests',
             '& C:/Users/abc09/miniforge3/Scripts/conda.exe run -n tongue-research python -B scripts/report_tonguexpert_rsi.py',
             '```', '']
    (output / 'RSI_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(str(output / 'RSI_REPORT.md'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/tonguexpert_rsi_v1.yaml')
    parser.add_argument('--output', default='outputs/tonguexpert_rsi_v1')
    args = parser.parse_args()
    # --output exists for standalone reporting without importing torch / triggering OpenMP conflicts.
    report(ROOT / args.output)
