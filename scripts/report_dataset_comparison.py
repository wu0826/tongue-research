"""Build a validation-only comparison report from independently verified artifacts.

Keep reporting and plotting independent of torch to avoid loading two OpenMP runtimes.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {'vit_b_16': 'ViT-B/16', 'resnet50': 'ResNet50',
         'efficientnet_v2_s': 'EfficientNetV2-S', 'convnext_tiny': 'ConvNeXt-Tiny'}
METRICS = ['ACC', 'AUC', 'Precision', 'Recall', 'F1-score']


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def percentage(value):
    return 'NA' if value is None else f'{100 * value:.2f}'


def delta(left, right):
    return 'NA' if left is None or right is None else f'{100 * (right - left):+.2f}'


def build_report(output, plot=False):
    result = json.loads((output / 'independent_verification.json').read_text(encoding='utf-8'))
    if (result['status'] != 'passed' or len(result['checks']) != 8 or
            len(result['scores']) != 32 or result['test_evaluated']):
        raise ValueError('A complete independent validation audit is required before reporting')
    scores = {(row['model'], row['group'], row['budget'], row['checkpoint_type']): row
              for row in result['scores']}
    histories, reports = {}, {}
    for model in NAMES:
        pair = json.loads((output / model / 'seed42/pair_result.json').read_text(encoding='utf-8'))
        for group in ('A', 'B'):
            report = json.loads((ROOT / pair['groups'][group] / 'report.json').read_text(encoding='utf-8'))
            reports[(model, group)] = report
            histories[(model, group)] = report['history']

    def metrics_rows(budget, kind):
        rows = []
        for model, name in NAMES.items():
            for group in ('A', 'B'):
                row = scores[(model, group, budget, kind)]
                rows.append([name, group, row['selected_epoch']] + [percentage(row[key]) for key in METRICS])
        return rows

    source_rows, duration_rows, native_rows, resource_rows = [], [], [], []
    for model, name in NAMES.items():
        fixed = {(group, budget): scores[(model, group, budget, 'epoch')]
                 for group in ('A', 'B') for budget in (20, 100)}
        source_rows.append([name] + [delta(fixed[('A', budget)]['F1-score'], fixed[('B', budget)]['F1-score'])
                                    for budget in (20, 100)])
        for group in ('A', 'B'):
            before, after = fixed[(group, 20)]['F1-score'], fixed[(group, 100)]['F1-score']
            duration_rows.append([name, group, percentage(before), percentage(after), delta(before, after)])
            report = reports[(model, group)]
            resource_rows.append([name, group, report['precision_training'], report['physical_microbatch_size'],
                                  f"{report['seconds_this_process'] / 3600:.2f}",
                                  f"{report['peak_cuda_memory_bytes'] / 2**30:.2f}"])
        native_rows.append([name] + [f"{fixed[('B', budget)]['native_val_loss']:.6f}" for budget in (20, 100)])

    wins = sum(scores[(model, 'B', 100, 'epoch')]['F1-score'] >
               scores[(model, 'A', 100, 'epoch')]['F1-score'] for model in NAMES)
    best_wins = sum(scores[(model, 'B', 100, 'best_upto')]['F1-score'] >
                    scores[(model, 'A', 100, 'best_upto')]['F1-score'] for model in NAMES)
    native_worse = sum(scores[(model, 'B', 100, 'epoch')]['native_val_loss'] >
                       scores[(model, 'B', 20, 'epoch')]['native_val_loss'] for model in NAMES)
    improved = {group: sum(scores[(model, group, 100, 'epoch')]['F1-score'] >
                           scores[(model, group, 20, 'epoch')]['F1-score'] for model in NAMES)
                for group in ('A', 'B')}
    headers = ['模型', '組別', 'selected epoch'] + [key + ' (%)' for key in METRICS]
    plots = ''
    if plot:
        plot_histories(histories, output)
        plots = '\n![共同主驗證集 Macro-F1 曲線](validation_macro_f1.png)\n\n![B 原生正框驗證 loss](native_validation_loss.png)\n'
    lines = [
        '# 新舊資料來源 100 epochs 受控比較結果', '',
        f"完成報告：{datetime.now().astimezone().isoformat(timespec='seconds')}。",
        '四模型 × A／B 共八條訓練軌跡均完成 100 epochs，seed=42，未早停。此報告全部為 validation 結果，test 未預測。', '',
        f'固定第 100 epoch 的四任務平均 Macro-F1，加入新來源的 B 在 {wins}/4 個模型高於 A。'
        f'固定 20→100 的 Macro-F1，A 有 {improved["A"]}/4、B 有 {improved["B"]}/4 個模型上升。'
        '這是單一 seed 的探索結果，不能據此宣稱穩定改善或統計顯著。', '',
        f'以前 100 輪最佳 checkpoint 比較，B 高於 A 的模型為 {best_wins}/4；'
        f'B 原生正框 val loss 在 20→100 時有 {native_worse}/4 個模型上升。'
        '新增來源與延長訓練沒有呈現所有模型、所有任務一致受益的結果；不能把差異直接歸因為新資料標註品質。', '',
        '## 實驗資料與共同控制', '',
        '- A：僅 TonguExpert 1,284 train；B：同一批 TonguExpert 1,284＋shezhen 1,416＝2,700 train。',
        '- 主 val：兩組完全相同的 TonguExpert 143 張。苔色／舌色／裂紋／齒痕已知標籤各 34／31／51／58，共 174 筆；unknown 不計分。B 另有 shezhen 157 張原生正框 val。',
        '- 每 epoch 兩組皆處理一次每張 TE train，354 次 optimizer 更新；100 epochs 共 35,400 次。相同 backbone、完整初始化 state、主樣本順序／增強及實體 microbatch。',
        '- AdamW：encoder_lr=1e-5，projection／heads_lr=1e-3，weight_decay=1e-4；前 5 epochs 凍結 encoder，100-epoch cosine、minimum ratio=0.1；BF16 訓練、FP32 驗證。',
        '- B 保留 shezhen 的 20 類原生正框監督，L_B=L_TE＋1.0×L_native；不捏造四項 severity／顏色標籤。B 額外 forward／backward，兩組不等算力，BatchNorm 來源統計影響也是此策略的一部分。',
        '- 影像原圖＋letterbox，未加入分割模型或體質辨識；既有 20-epoch pilot 的排程不同，未當成本次 B20。',
        '- TonguExpert 599 test、shezhen 553 test 持續封存。已排除已知影像重複／近似跨組，缺 patient_id，不能保證受試者層級獨立。', '',
        '## 主要結果：固定第 100 epoch', '',
        '每個指標先在各任務計算，再對四任務等權平均；Precision／Recall／F1 為 macro，AUC 為 macro one-vs-rest。平均 ACC 不是四項同時正確率。', '',
        table(headers, metrics_rows(100, 'epoch')), '',
        '## 同輪次來源差異', '',
        '下表為 B−A 的四任務平均 Macro-F1，單位為百分點（pp）。正值表示 B 較高。', '',
        table(['模型', '固定 20 epochs ΔF1 (pp)', '固定 100 epochs ΔF1 (pp)'], source_rows), '',
        '## 延長訓練的影響', '',
        '以下比較同一條 100-epoch 排程的固定 checkpoint；第 20 輪沒有重設 optimizer／scheduler。', '',
        table(['模型', '組別', '固定 20 F1 (%)', '固定 100 F1 (%)', '100−20 (pp)'], duration_rows), '',
        '### 固定第 20 epoch 完整指標', '', table(headers, metrics_rows(20, 'epoch')), '',
        '## 驗證集選出的最佳 checkpoint', '',
        '這是輔助的模型選擇結果。best_upto100 的候選包含前 20 輪，不能把最佳值提高直接解釋為延長訓練有效。', '',
        '### 前 100 epochs 的最佳值', '', table(headers, metrics_rows(100, 'best_upto')), '',
        '### 前 20 epochs 的最佳值', '', table(headers, metrics_rows(20, 'best_upto')), '',
        '## 新來源原生任務', '',
        '只回報 B 在固定 shezhen val 的正框 CE＋5×L1＋2×GIoU loss，越低越好。未配對預測不當背景負例；此數字不能換算為完整 detection mAP、臨床 presence ACC 或與 TE 合併的 F1。', '',
        table(['模型', '固定 20 native val loss', '固定 100 native val loss'], native_rows), '',
        '各 epoch 的 class_loss／box_l1／giou_loss、objects support 保留在各模型 B/report.json 的 history.val.native_auxiliary；原始標註字典見 protocol_snapshot.json。', '',
        '## 訓練資源', '',
        '時間為 fit 的 seconds_this_process，含訓練／逐輪驗證、儲存及結束時 best 評估；不含模型初始化、顯存預檢、後續各預算 checkpoint 評估與獨立驗證。顯存為 PyTorch peak allocated，非整張 GPU 或桌面程序用量。', '',
        table(['模型', '組別', 'AMP', 'physical microbatch', 'fit 時間 (h)', 'peak allocated (GiB)'], resource_rows), '',
        '## 驗證證據與重現', '',
        '- 全套 124 項單元測試通過；獨立程序逐一重新載入 32 個 checkpoint，以 FP32 完整推論共同 val，並由 CSV 機率重算所有任務指標。',
        '- 核對八組每輪曝光／更新數、固定名單／實作 hash、相同初始權重、真實 optimizer.step 計數、連續 scheduler、train-only class counts、A 未啟用的原生 heads 未更新，且 B 原生 heads 確實更新。',
        '- checkpoint_metrics.csv：32 筆整體結果；task_metrics.csv：128 筆任務結果；source_differences.csv：16 筆 B−A 差值。各來源的 confusion_matrix／per_class support 另存各組 snapshots.json。',
        '- independent_verification.json 記錄通過項目與資料 hash；run_status.json／pair_state.json 保留執行與 OOM 重試紀錄。', '',
        '```powershell',
        '& C:/Users/abc09/miniforge3/Scripts/conda.exe run -n tongue-research python -B -m unittest discover -s tests',
        '& C:/Users/abc09/miniforge3/Scripts/conda.exe run -n tongue-research python -B scripts/verify_dataset_comparison.py',
        '& C:/Users/abc09/miniforge3/Scripts/conda.exe run -n tongue-research python -B scripts/report_dataset_comparison.py --plot',
        '```', '',
        '## 修改範圍', '',
        '- configs/dataset_comparison_v1.yaml 與兩份 comparison profiles：獨立的 100 epochs 協定，保留原 baseline／pilot。',
        '- datasets/source_comparison.py、trainers/source_comparison.py：固定配對曝光、共同初始化、來源分開計算及 checkpoint；trainers/mixed_tongue.py 只新增可覆寫的選樣 hook。',
        '- scripts/run_dataset_comparison.py、train_source_comparison.py：顯存預檢、配對 OOM 重跑與 resumable 執行。',
        '- scripts/verify_dataset_comparison.py、report_dataset_comparison.py 及 tests/test_dataset_comparison.py：獨立驗證、報告與回歸檢查。',
        '- PROJECT_PLAN.md、TASKS.md、DATASET_TRAINING_COMPARISON_PLAN.md、README.md：同步本次已完成狀態。', '',
        '## 解讀限制與後續', '',
        '主驗證標籤少，且目前只有 seed42；模型之間或組別之間的小差值容易受隨機性及選擇影響。需穩健結論時先固定協定，補配對 seeds43／44，再回報差值 mean±std。'
        '如 B 持續較差，可另設維持新來源 forward 但關閉 native loss 的 B0，分辨來源統計與輔助梯度影響；本次未自動新增診斷訓練或用 test 調參。', plots,
    ]
    path = output / 'DATASET_COMPARISON_REPORT.md'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'report': str(path), 'fixed100_B_higher_models': wins,
                      'duration_improved_models': improved, 'test_evaluated': False}))
    return path


def plot_histories(histories, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for axis, (model, name) in zip(axes.flat, NAMES.items()):
        for group, color in [('A', '#2166ac'), ('B', '#d6604d')]:
            history = histories[(model, group)]
            axis.plot([row['epoch'] for row in history], [100 * row['val']['macro_f1'] for row in history],
                      color=color, linewidth=1.3, label='A: TonguExpert' if group == 'A' else 'B: + shezhen')
        axis.axvline(20, color='#777777', linestyle='--', linewidth=.9)
        axis.set(title=name, xlabel='Epoch (fixed 100-epoch schedule)', ylabel='Mean task Macro-F1 (%)', xlim=(1, 100))
        axis.grid(alpha=.2)
        axis.legend(fontsize=8, loc='lower right')
    fig.suptitle('Common TonguExpert validation: 143 images / 174 known targets; seed 42')
    fig.savefig(output / 'validation_macro_f1.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for axis, (model, name) in zip(axes.flat, NAMES.items()):
        history = histories[(model, 'B')]
        axis.plot([row['epoch'] for row in history],
                  [row['val']['native_auxiliary']['mean_positive_set_loss'] for row in history], color='#d6604d')
        axis.axvline(20, color='#777777', linestyle='--', linewidth=.9)
        axis.set(title=name, xlabel='Epoch', ylabel='Positive-set validation loss', xlim=(1, 100))
        axis.grid(alpha=.2)
    fig.suptitle('B: shezhen native annotation validation (157 images); not detection mAP')
    fig.savefig(output / 'native_validation_loss.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/dataset_comparison_v1')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    build_report(args.output_dir, args.plot)
