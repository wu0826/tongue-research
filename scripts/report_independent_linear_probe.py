"""Publish matched-target frozen-encoder results separately from native-task training."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.report_dataset_comparison import NAMES, METRICS, table, percentage

TE, SZ = 'TonguExpertDatabase', 'shezhen_datasets1'


def report(output):
    audit = json.loads((output / 'independent_verification.json').read_text(encoding='utf-8'))
    results = json.loads((output / 'results.json').read_text(encoding='utf-8'))
    protocol = json.loads((output / 'protocol_snapshot.json').read_text(encoding='utf-8'))
    if audit['status'] != 'passed' or len(audit['checks']) != 8 or results['test_evaluated']:
        raise ValueError('All eight frozen-encoder evaluations must pass fresh verification')
    with (output / 'metrics.csv').open(encoding='utf-8-sig') as handle:
        metrics = {(row['model'], row['source']): row for row in csv.DictReader(handle)}
    rows, differences = [], []
    for model, name in NAMES.items():
        for source, label in [(TE, 'TonguExpert'), (SZ, 'shezhen')]:
            values = metrics[(model, source)]
            rows.append([name, label] + [percentage(float(values[key])) if values[key] else 'NA' for key in METRICS])
        a, b = [float(metrics[(model, source)]['F1-score']) for source in (TE, SZ)]
        differences.append([name, percentage(a), percentage(b), f'{100 * (b - a):+.2f}'])
    wins = sum(float(metrics[(model, SZ)]['F1-score']) > float(metrics[(model, TE)]['F1-score']) for model in NAMES)
    lines = ['# 同一 TonguExpert 任務的 frozen-encoder 比較', '',
        '**本報告比較獨立預訓練後的 encoder，對 TonguExpert 四項目標的適用程度。**'
        '兩個來源仍各自完成原生任務 100 epochs；本階段固定 encoder，另以相同 TE 標註訓練新線性頭。它是額外的共同目標評估，不與原生任務成績混用。', '',
        f'此固定規格下，shezhen encoder 的平均 Macro-F1 在 {wins}/4 個模型高於 TE encoder。'
        '只有 seed42、143 張 validation；此結果不能直接代表整體資料集品質、臨床效能或跨來源普遍優劣。', '',
        '## 相同評估任務的五項指標', '',
        '兩邊均以同一 TE 1,284 train 訓練新評估頭，同一 143 val 評估；已知 targets 共 174（34／31／51／58），unknown 不入分母。'
        '下表為四任務等權平均，Precision／Recall／F1 為 macro、AUC 為 macro OvR。', '',
        table(['模型', 'encoder 預訓練來源'] + [key + ' (%)' for key in METRICS], rows), '',
        table(['模型', 'TE encoder F1 (%)', 'SZ encoder F1 (%)', 'SZ−TE (pp)'], differences), '',
        '差值以未四捨五入的原始數值計算。', '',
        '## 預先固定的評估協定', '',
        f'- 協定記錄時間：{protocol["prespecified_at_utc"]}；數值規格及實作 hash 存 protocol_snapshot.json，未按共同 val 成績調參。',
        '- 一律使用固定 epoch100.pt，未以來源各自最佳 checkpoint 作不一致的模型挑選。',
        '- 使用 encoder 倒數特徵、排除原 128-dimensional projection 與原任務 heads。特徵維度因架構而異；同一架構兩來源相同。',
        '- Encoder 保持 eval、全部 requires_grad=false；BN 統計與參數不得更新。FP32／batch8 擷取 TE features，前後 model-state hash 完全一致。',
        '- 特徵均值／標準差只從 TE train 計算，val 套用同一轉換；常數 channel 的 scale=1，不以極小數放大。',
        '- 新的四個線性 heads 採相同 seed42 初始化；同架構兩來源 initial-head hash 相同，訓練樣本順序與 class weights 也相同。',
        '- Head 在 CPU 以 FP32 訓練固定 20 epochs、batch_size=8、AdamW lr=1e-3、weight_decay=1e-4、grad_clip=1，cosine horizon=20／minimum ratio=0.1；每案例 3,220 次更新。',
        '- 不用 val 挑輪次、不早停，僅回報固定第 20 輪新 head。Encoder 的原生訓練仍是 100 epochs，沒有被本階段額外更新。', '',
        '## 可解讀與不可解讀的範圍', '',
        '這回答「哪個來源的原生預訓練 encoder，在此共同目標與固定線性評估規格下較好」。'
        'TE encoder 先前已用相同 TE train 的四項真值訓練，因此有目標領域／任務對齊優勢；SZ encoder 的來源任務是原生 20 類正框。'
        '不能把差值單獨歸因於標註品質，也不能據此宣稱跨來源臨床泛化較佳。', '',
        'SZ encoder 本身沒有使用 TE 反向更新，但它的新評估頭明確使用了 TE train 標註；不將此結果稱為 SZ 完整模型從未接觸 TE 標註。'
        '兩來源原生模型、標註與結果均另行保留；test 持續封存。', '',
        '## 驗證與檔案', '',
        '- 135 項回歸測試通過；新增測試保護 train-only 標準化、常數 channel、同初始化／同更新預算、稀疏未知遮罩與不回傳 feature gradient。',
        '- 八個案例另以新程序重新擷取 val features、重載 head、重算 174 個已知 targets 的概率與指標；encoder 及源 checkpoint hash、normalizer 與更新預算均核對通過。',
        '- weight_update_verification.json 另核對八個 head 的初始 seed 狀態可重現、訓練後參數確實變更，並確認每案例 3,220 次更新紀錄。',
        '- metrics.csv：八組完整五項指標。各模型／來源另有 features.pt、probe.pt、val_predictions.csv、result.json；independent_verification.json 保存八組獨立核對結果。', '',
        '```powershell',
        '& C:/Users/abc09/miniforge3/Scripts/conda.exe run -n tongue-research python -B scripts/run_independent_linear_probe.py --verify-only',
        '& C:/Users/abc09/miniforge3/Scripts/conda.exe run -n tongue-research python -B scripts/report_independent_linear_probe.py',
        '```', '',
        '理論依據採用凍結 encoder 後訓練線性分類器的評估概念，參見 [SimCLR §2.3](https://proceedings.mlr.press/v119/chen20j/chen20j.pdf)。'
        '本案的四個稀疏任務 heads、20-epoch AdamW、train-only 標準化是預先固定的專案協定，不宣稱重現 SimCLR 的自監督訓練或其原始超參數。', '']
    destination = output / 'LINEAR_PROBE_REPORT.md'
    destination.write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'report': str(destination), 'SZ_higher_models': wins, 'test_evaluated': False}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/independent_linear_probe_v1')
    report(parser.parse_args().output_dir)
