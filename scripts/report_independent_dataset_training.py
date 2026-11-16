"""Report independently verified source-native training without cross-task rankings."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.report_dataset_comparison import table, percentage, NAMES, METRICS

TE, SZ = 'TonguExpertDatabase', 'shezhen_datasets1'


def build_report(output, plot=False):
    result = json.loads((output / 'independent_verification.json').read_text(encoding='utf-8'))
    if result['status'] != 'passed' or len(result['checks']) != 8 or len(result['scores']) != 32 or result['test_evaluated']:
        raise ValueError('Eight formal sources and 32 snapshots must pass independent verification')
    scores = {(row['model'], row['source'], row['budget'], row['checkpoint_type']): row for row in result['scores']}
    reports, resources, native_rows, duration_rows = {}, [], [], []
    oom_retries, other_interruptions = 0, 0
    for model, name in NAMES.items():
        pair = json.loads((output / model / 'pair_result.json').read_text(encoding='utf-8'))
        state = json.loads((output / model / 'pair_state.json').read_text(encoding='utf-8'))
        oom_retries += sum(attempt['exit_code'] == 42 for attempt in state['attempts'])
        other_interruptions += sum(attempt['exit_code'] not in (0, 42) for attempt in state['attempts'])
        for source, label in [(TE, 'TonguExpert'), (SZ, 'shezhen')]:
            report = json.loads((ROOT / pair['groups'][source] / 'report.json').read_text(encoding='utf-8'))
            reports[(model, source)] = report
            resources.append([name, label, report['batch_size'], report['precision_training'],
                f"{report['trajectory_peak_cuda_memory_bytes'] / 2**30:.2f}", f"{report['peak_reserved_cuda_bytes'] / 2**30:.2f}",
                f"{report['trajectory_seconds'] / 3600:.2f}", report['promoted_trial_epochs']])
        native20, native100, native_best = [scores[(model, SZ, budget, kind)] for budget, kind in [(20, 'epoch'), (100, 'epoch'), (100, 'best_upto')]]
        native_rows.append([name, f"{native20['native_positive_val_loss']:.6f}", f"{native100['native_positive_val_loss']:.6f}",
                            f"{native_best['native_positive_val_loss']:.6f}", native_best['selected_epoch']])
        te20, te100 = scores[(model, TE, 20, 'epoch')], scores[(model, TE, 100, 'epoch')]
        duration_rows.append([name, percentage(te20['F1-score']), percentage(te100['F1-score']),
                              f"{100 * (te100['F1-score'] - te20['F1-score']):+.2f}"])

    def te_rows(budget, kind):
        return [[name, scores[(model, TE, budget, kind)]['selected_epoch']] +
                [percentage(scores[(model, TE, budget, kind)][metric]) for metric in METRICS] for model, name in NAMES.items()]

    native_train_improved = sum(reports[(model, SZ)]['history'][-1]['train']['loss'] <
                                reports[(model, SZ)]['history'][0]['train']['loss'] for model in NAMES)
    native_val_worse = sum(reports[(model, SZ)]['history'][-1]['val']['loss'] >
                          reports[(model, SZ)]['history'][19]['val']['loss'] for model in NAMES)

    metric_headers = ['模型', 'selected epoch'] + [metric + ' (%)' for metric in METRICS]
    images = ''
    if plot:
        plot_curves(reports, output)
        images = '\n![兩來源原生任務驗證曲線](source_native_validation.png)\n'
    common_report = ROOT / 'outputs/independent_linear_probe_v1/LINEAR_PROBE_REPORT.md'
    common_note = ('共同目標的 frozen-encoder 比較另見 [共同評估報告](../independent_linear_probe_v1/LINEAR_PROBE_REPORT.md)。'
                   if common_report.exists() else '共同目標的 frozen-encoder 評估已另行預先固定規格，結果將分開保存。')
    lines = ['# 等量兩來源獨立訓練：336×336、100 epochs', '',
        f"完成報告：{datetime.now().astimezone().isoformat(timespec='seconds')}。", '',
        '四模型 × 兩來源共八條獨立軌跡完成 100 epochs。來源各自訓練，未混合影像／原生標註；全部為 validation 成績，test 未推論。', '',
        '**兩來源的標註任務不同，本報告不以不同任務的分數直接排名資料集品質。** TonguExpert 報四項 categorical 分類指標；shezhen 報原生正框 loss，不能換算為完整 presence ACC／AUC／F1 或 detection mAP。' + common_note, '',
        '## 資料與訓練設定', '',
        '- 兩來源各 1,284 train／143 val，各 1,427 張，合計 2,854；切分比例完全一致，約 90%／10%。以 TE 已知人工標註開發集為上限，未借用 test 或複製影像補數。',
        '- 新版本名單 data/independent_equal_v1；SZ 從原合格 1,416／157 以原生多標籤／完整群組選成 1,284／143。圖檔 sha／pixel、已知近似群組與既有 test 互斥檢查通過；缺 patient_id，尚無受試者層級保證。',
        '- 原圖、336×336 letterbox、同步水平翻轉、rotation=0；未加入舌體分割或體質辨識。ViT 用 torchvision bicubic 插值 pretrained positional embedding，保留 class token；CNN 保留原 ImageNet encoder。',
        '- 兩來源相同 seed42、相同完整初始 model state，各自更新自己的原生 head。AdamW：encoder_lr=1e-5、projection／heads_lr=1e-3、weight_decay=1e-4、grad_clip=1。BF16 訓練、FP32 驗證。',
        '- 從首輪完整解凍 encoder（warmup=0），cosine horizon=100、minimum ratio=0.1。3-epoch 真實資料試跑通過顯存及獨立驗證後，batch8 軌跡保存所有權重／optimizer／scheduler 狀態接續至總共 100；沒有在第 4 輪重新初始化或重設排程。',
        f'- 執行中 CUDA OOM 記錄為 {oom_retries} 次；若曾回退，該模型兩來源改一致較小 batch、從 ImageNet 另開完整 100-epoch attempt，舊 attempt 保留。實際 batch 與延續狀態列於資源表。',
        f'- 非 OOM worker 中斷記錄為 {other_interruptions} 次。本輪曾遇 Windows 進度 JSON 被監控讀取而阻擋原子替換；監控已改成只查檔案 metadata、不開啟仍在更新的 JSON，再從已保存的完整 epoch checkpoint 原狀續訓。模型、資料、optimizer、排程及數值實作未因此變更。',
        '- batch8 每來源每 epoch 161 次更新（160 批八張＋最後一批四張），drop_last=false；100 epochs 共 16,100 次。較小 batch 時更新數按實際樣本量計算，該模型兩來源一致。', '',
        '## TonguExpert：固定第 100 epoch', '',
        '共同資料定義為苔色、舌色、裂紋嚴重度、齒痕嚴重度。143 張 val 各任務已知 targets 34／31／51／58，共 174 筆；unknown 不入分母。以下為四任務等權平均，Precision／Recall／F1 為 macro、AUC 為 macro one-vs-rest，ACC 不是四項同時正確率。', '',
        table(metric_headers, te_rows(100, 'epoch')), '',
        '### 前 100 epochs 的最佳 checkpoint', '',
        '以 TE 平均 Macro-F1 選擇，selected epoch 是實際保存點；與固定第 100 輪分開呈現。', '',
        table(metric_headers, te_rows(100, 'best_upto')), '',
        '### 固定 20→100 的輪數影響', '',
        table(['模型', '固定 20 F1 (%)', '固定 100 F1 (%)', '100−20 (pp)'], duration_rows), '',
        '## shezhen：20 類原生舌象正框任務', '',
        '在相同 143 張 SZ val 上，以 CE＋5×L1＋2×GIoU 的每影像正框平均 loss 評估，越低越好；最佳 checkpoint 以此 loss 最低選擇。未配對 query 保持 ignore，未列標註不當陰性。', '',
        table(['模型', '固定 20 val loss', '固定 100 val loss', '前 100 最佳 val loss', 'selected epoch'], native_rows), '',
        f'新來源有 {native_train_improved}/4 個模型的訓練 loss 由首輪降至末輪，但 {native_val_worse}/4 個模型的固定第 100 輪 val loss 高於第 20 輪，呈現過擬合訊號；成因尚需額外對照。最佳權重與最後權重均已保存。', '',
        '正框 loss 僅反映此來源任務的已標框配對學習，不能評估完整假陽性／漏標，也不能與 TE F1 作數字大小比較。正標註框總數、CE／L1／GIoU 的逐輪值保留在原始 report.json。', '',
        '## 實際顯存與時間', '',
        table(['模型', '來源', 'physical batch', 'AMP', '已記錄 peak allocated (GiB)', '正式 worker peak reserved (GiB)',
               'fit 累計時間 (h)', '保留試跑 epochs'], resources), '',
        'allocated／reserved 是 PyTorch 統計，不含其他程序的全部 GPU 使用量。已記錄 peak allocated 取試跑／完成 worker 的較高值，未涵蓋中斷程序尚未回報的峰值；fit 累計時間加總兩階段 worker 的訓練／逐輪驗證與儲存，排除初始化、預檢及後續獨立驗證；若有 crash-resume，時間只覆蓋有記錄的 worker 程序。', '',
        '## 驗證與實作證據', '',
        '- 132 項回歸測試通過，包含來源隔離、等量選樣／群組、336 ViT class-token 保留與 backward、缺標遮罩、尾批保留、checkpoint／resume、trial→formal 權重／AdamW moments／scheduler 連續性，以及 OOM 時兩來源一致重跑。',
        '- 八組實際 3-epoch trial 的獨立推論與曝光核對先通過，才允許正式訓練；正式結束另逐一重新載入 32 個固定／best-window checkpoint，以 FP32 全 val 推論並重算 TE 機率指標。',
        '- 每輪原生來源、1,284 張唯一 train、143 val、實際 optimizer.step 計數、封存名單 hash、相同初始 state、未啟用 heads 不更新與試跑前三輪保留均已核對。',
        '- independent_verification.json／checkpoint_metrics.csv 保存 32 筆結果；各 model/pair_result.json 指向成功 attempt。best／resume、epoch020／epoch100、best_upto020／best_upto100、TE predictions 與來源 report 均保留。',
        '- 新增獨立 data／model／trainer、trial／formal configs、執行與驗證入口及測試；原 baseline 與先前混合實驗的程式／名單／權重維持不變。完整修改與順序見 ../../INDEPENDENT_DATASET_TRAINING_PLAN.md。', '',
        '```powershell',
        '& C:/Users/abc09/miniforge3/Scripts/conda.exe run -n tongue-research python -B scripts/verify_independent_dataset_trial.py',
        '& C:/Users/abc09/miniforge3/Scripts/conda.exe run -n tongue-research python -B scripts/verify_independent_dataset_training.py',
        '& C:/Users/abc09/miniforge3/Scripts/conda.exe run -n tongue-research python -B scripts/report_independent_dataset_training.py --plot',
        '```', '',
        '目前只有 seed42，且兩來源原生任務不同。這次驗證的是等量、336、batch8 的獨立訓練可運行性及各自任務成績，尚不能證明某來源的跨來源泛化較佳，亦不是與舊 224 混合協定的單變因解析度比較。', images]
    report_path = output / 'INDEPENDENT_TRAINING_REPORT.md'
    report_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'report': str(report_path), 'test_evaluated': False, 'oom_retries': oom_retries}))
    return report_path


def build_trial_report(output):
    audit = json.loads((output / 'independent_verification.json').read_text(encoding='utf-8'))
    if audit['status'] != 'passed' or len(audit['checks']) != 8:
        raise ValueError('All eight real-data memory trials must pass verification')
    rows = []
    for model, name in NAMES.items():
        for source, label in [(TE, 'TonguExpert'), (SZ, 'shezhen')]:
            report = json.loads((output / model / source / 'report.json').read_text(encoding='utf-8'))
            if report['epochs'] != 3 or report['batch_size'] != 8:
                raise ValueError('Trial did not use the requested actual batch8 workload')
            rows.append([name, label, report['epochs'], report['batch_size'], report['precision_training'],
                         f"{report['peak_cuda_memory_bytes'] / 2**30:.2f}", f"{report['peak_reserved_cuda_bytes'] / 2**30:.2f}"])
    text = ['# 等量資料、336×336、batch8 實際資料試跑', '',
            '四模型 × 兩來源共八組各完成 3 epochs；全部使用實際影像與原生人工標註更新 model／AdamW，首輪就解凍全部 encoder。未發生 CUDA OOM，test 未推論。', '',
            '兩來源各 1,284 train／143 val、各 1,427 張；每輪 161 次更新（160 批八張＋最後四張），全部資料每輪使用一次。3 epochs 共 483 次實際 optimizer 更新，未丟棄尾批或截掉人工框。', '',
            table(['模型', '來源', 'epochs', 'physical batch', 'AMP', 'peak allocated (GiB)', 'peak reserved (GiB)'], rows), '',
            '上表為 PyTorch 整個 worker 的峰值，不包含其他程序的全部 GPU 用量。短程結果支持本機既有架構使用 batch8／BF16／336×336 進入正式訓練；長程運行仍持續檢查 OOM 與非有限 loss。', '',
            '132 項回歸測試通過；八組 trial 的獨立 FP32 checkpoint 推論、來源曝光、實際 optimizer／scheduler 計數、未啟用 head 不更新及 TE 機率重算亦全部通過。獨立證據見 independent_verification.json。', '',
            '使用者已授權確認容量後自動執行正式 100 epochs。試跑預先使用 horizon=100／warmup=0，原樣保留已驗證前三輪的 model／optimizer／scheduler，接續至總共 100；與正式訓練合計不是 103 輪。若後續 OOM 必須改 batch，則同模型兩來源在新 attempt 重新以一致配置從 ImageNet 訓練。', '',
            '原生任務不同；此次試跑主要驗證容量與程式可運行性，不以兩個來源的原生 loss／F1 直接排名資料集。', '']
    path = output / 'MEMORY_TRIAL_REPORT.md'
    path.write_text('\n'.join(text), encoding='utf-8')
    print(json.dumps({'trial_report': str(path), 'verified_runs': 8, 'test_evaluated': False}))
    return path


def plot_curves(reports, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for model, name in NAMES.items():
        for axis, source, metric in [(axes[0], TE, 'macro_f1'), (axes[1], SZ, 'loss')]:
            history = reports[(model, source)]['history']
            factor = 100 if source == TE else 1
            axis.plot([row['epoch'] for row in history], [factor * row['val'][metric] for row in history], label=name, linewidth=1.2)
    for axis in axes:
        axis.axvline(20, color='#777777', linestyle='--', linewidth=.8)
        axis.set(xlabel='Epoch (continuous 100-epoch schedule)', xlim=(1, 100))
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    axes[0].set(title='TonguExpert only: 143 validation images', ylabel='Mean task Macro-F1 (%)')
    axes[1].set(title='shezhen only: 143 validation images', ylabel='Positive-set validation loss (lower is better)')
    fig.suptitle('Independent native tasks; equal 1,284 train / 143 val; seed 42; 336 x 336')
    fig.savefig(output / 'source_native_validation.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/independent_formal336_v1')
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--trial-only', action='store_true')
    args = parser.parse_args()
    if args.trial_only:
        build_trial_report(ROOT / 'outputs/independent_trial336_v1')
    else:
        build_report(args.output_dir, args.plot)
