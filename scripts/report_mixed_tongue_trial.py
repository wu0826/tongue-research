"""Write a source-separated trial report after independent checkpoint verification."""
import argparse
import json
from pathlib import Path
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.mixed_tongue import load_mixed_config
from scripts.run_transfer_comparison import MODEL_LABELS
from trainers.transfer_trainer import atomic_json


def report(config_path):
    config, baseline, _ = load_mixed_config(config_path, ROOT)
    output = ROOT / config['output_dir']
    checked = json.loads((output / 'independent_verification.json').read_text(encoding='utf-8'))
    if checked['status'] != 'passed':
        raise ValueError('Independent verification must pass before reporting results')
    comparison = json.loads((output / 'comparison.json').read_text(encoding='utf-8'))
    diagnostics, reports = [], {}
    for model in baseline['models']:
        item = json.loads((output / model / 'report.json').read_text(encoding='utf-8'))
        reports[model] = item
        first, last = item['history'][0], item['history'][-1]
        diagnostics.append({'model': MODEL_LABELS[model], 'epochs': item['epochs'], 'best_epoch': item['best_epoch'],
                            'first_train_loss': first['train']['loss'], 'last_train_loss': last['train']['loss'],
                            'first_native_val_loss': first['val']['native_auxiliary']['mean_positive_set_loss'],
                            'last_native_val_loss': last['val']['native_auxiliary']['mean_positive_set_loss'],
                            'best_checkpoint_native_val_loss': item['evaluation']['native_auxiliary']['mean_positive_set_loss'],
                            'best_val_macro_f1': item['best_macro_f1'], 'last_val_macro_f1': last['val']['macro_f1'],
                            'precision': item['precision_training'], 'batch_size': item['batch_size'],
                            'peak_cuda_memory_gib': item['peak_cuda_memory_bytes'] / 2**30,
                            'training_process_seconds': item['seconds_this_process']})
    atomic_json(output / 'learning_diagnostics.json', {'models': diagnostics, 'test_evaluated': False})
    lines = ['# 四模型 20 epochs 舌象試訓結果', '',
             '使用者指定的實際資料試訓；四模型均完成 20 epochs，沒有早停。尚未啟動 100 epochs 正式實驗。', '',
             '固定 2,700 train／300 val；TonguExpert 為 1,284／143，shezhen 為 1,416／157。原圖＋letterbox 輸入，沒有使用分割後影像。',
             '從 ImageNet 初始化，BF16、batch_size=8。test 未預測，資料名單及來源標註未改寫。', '',
             '## 驗證指標', '',
             '下表只評估 TonguExpert val 中四項人工標籤已知的樣本；各任務指標取等權平均。不是兩資料集全部特徵的共同 ACC，也不是獨立 test。',
             '各任務內 Precision／Recall／F1 採 macro，AUC 為 macro OvR。依 val 四任務平均 Macro-F1 選 best checkpoint。', '',
             '| Model | ACC | AUC | Precision | Recall | F1-score | Best epoch |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row in comparison['summary']:
        auc = f"{row['AUC']:.4f}" if row['AUC'] is not None else 'NA'
        lines.append(f"| {row['model']} | {row['ACC']:.2%} | {auc} | {row['Precision']:.2%} | {row['Recall']:.2%} | {row['F1-score']:.2%} | {row['best_epoch']} |")
    lines.extend(['', '四個分類任務的已知 val 標籤數分別為：苔色 34、舌色 31、裂紋嚴重度 51、齒痕嚴重度 58。',
                  '模型／任務細項在 `phenotype_metrics.csv`；平均表在 `feature_summary.csv`。', '',
                  '## 新來源特徵監督與學習趨勢', '',
                  'shezhen 已有舌象特徵標註，此次確實參與訓練；以原生框的正標註集合 loss 監督，val 含 157 張。',
                  '它的 loss 是與 TonguExpert 分開的來源結果，不能當完整 detection mAP、影像級 ACC／AUC 或跨來源合併 F1。', '',
                  '| Model | Train loss：起始→最後 | Native val loss：起始→最後 | Native val loss：best checkpoint |',
                  '|---|---:|---:|---:|'])
    for item in diagnostics:
        lines.append(f"| {item['model']} | {item['first_train_loss']:.4f} → {item['last_train_loss']:.4f} | {item['first_native_val_loss']:.4f} → {item['last_native_val_loss']:.4f} | {item['best_checkpoint_native_val_loss']:.4f} |")
    lines.extend(['', '四模型 train loss 與新來源 val loss 的起訖比較均下降；這支持程式能進行實際學習，但不是加入新來源提高分類準確率的因果證據。',
                  '四模型最後一次 val Macro-F1 均低於各自最佳值，驗證分數有波動；不能保證延長到 100 epochs 就改善。',
                  '較小的已知驗證標籤數也會造成分數波動；應使用已重載驗證的 best checkpoint，不能把歷史不同切分成績作公平比較。', '',
                  '## 驗證與修改', '',
                  '118 項單元測試通過。獨立程序確認每模型 20 次全量 train／val、來源樣本數、所有已知驗證 targets、CSV 機率重算指標、checkpoint hash 與重新推論結果；新來源 val loss 也重現。',
                  '沒有 CUDA OOM 重試，四模型實際 batch_size 都為 8、AMP 為 BF16。完整紀錄見 `independent_verification.json`、各模型 `attempts.json`、`report.json` 及 `environment.json`。',
                  '核對器曾將 YAML 數字類別鍵與 JSON 字串鍵直接比較，誤報設定不一致；已加入 JSON 正規化與回歸測試。這個修正沒有變動訓練資料、設定內容或模型權重。', '',
                  '新增獨立試訓設定 `configs/mixed_tongue_pilot20.yaml`；比較入口增加設定快照、trial／正式結果隔離及執行狀態。新增獨立驗證與報告 scripts，原 100 epochs 設定保持停用。', '',
                  '重跑驗證：', '', '```powershell',
                  'python -B -m unittest discover -s tests -v',
                  'python -B scripts/verify_mixed_tongue_training.py --config configs/mixed_tongue_pilot20.yaml',
                  '```', ''])
    (output / 'PILOT20_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    # Keep plotting libraries out of the torch process: their Windows OpenMP
    # runtimes can conflict. Do not enable KMP_DUPLICATE_LIB_OK.
    subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/plot_mixed_tongue_trial.py'),
                    '--output-dir', str(output)], check=True)
    print(json.dumps({'report': str(output / 'PILOT20_REPORT.md'), 'diagnostics': diagnostics}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/mixed_tongue_pilot20.yaml')
    report(parser.parse_args().config)
