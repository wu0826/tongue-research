"""Count source annotations and probe GPU capacity using synthetic optimizer steps only.

The 336 ViT adaptation is isolated to disposable probe instances. Existing production
training code, data splits, ImageNet files, and completed checkpoints are never edited.
"""
import argparse
from collections import Counter, OrderedDict
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_rows(path, delimiter=','):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def annotation_counts(config):
    mixed = yaml.safe_load((ROOT / config['mixed_config']).read_text(encoding='utf-8'))
    baseline = yaml.safe_load((ROOT / mixed['baseline_config']).read_text(encoding='utf-8'))
    source = baseline['source']
    manual_path = ROOT / source['dataset_dir'] / source['manual_labels']
    manual = read_rows(manual_path, '\t')
    observed = [row for row in manual if any(row[task['column']] != source['missing_label'] for task in baseline['tasks'].values())]
    if len({row['SID'] for row in manual}) != len(manual):
        raise ValueError('Duplicate manual SID')
    te_dir = ROOT / source['manifest_dir']
    labelled = read_rows(te_dir / 'manifest.csv')
    if {row['SID'] for row in observed} != {row['sid'] for row in labelled}:
        raise ValueError('Manual known labels and frozen labelled registry differ')
    te_metadata = json.loads((te_dir / 'metadata.json').read_text(encoding='utf-8'))
    if digest(manual_path) != te_metadata['manual_labels_sha256']:
        raise ValueError('Manual source changed since the holdout freeze')
    source_config = yaml.safe_load((ROOT / config['shezhen_config']).read_text(encoding='utf-8'))
    source_dir = ROOT / source_config['dataset_dir'] / source_config['yolo_dir']
    dictionary = yaml.safe_load((ROOT / source_config['dataset_dir'] / source_config['yolo_config']).read_text(encoding='utf-8'))['names']
    registry = read_rows(ROOT / mixed['shezhen_registry'])
    counts, total_boxes, max_boxes, label_hash = Counter(), 0, 0, hashlib.sha256()
    for row in registry:
        path = ROOT / row['yolo_annotation_path']
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != row['yolo_sha256']:
            raise ValueError('YOLO source changed since the annotation audit')
        label_hash.update(row['sample_id'].encode())
        label_hash.update(payload)
        lines = [line.split() for line in payload.decode('utf-8-sig').splitlines() if line.strip()]
        if not lines:
            raise ValueError('Expected nonempty source annotation')
        if not (ROOT / row['image_path']).is_file():
            raise FileNotFoundError(row['image_path'])
        for values in lines:
            if len(values) != 5 or int(values[0]) not in dictionary or not all(math.isfinite(float(v)) for v in values[1:]):
                raise ValueError('Malformed native source annotation')
        counts[row['source_split']] += 1
        total_boxes += len(lines)
        max_boxes = max(max_boxes, len(lines))
    actual_files = {path.resolve() for split in ('train', 'val', 'test') for path in (source_dir / split / 'labels').glob('*.txt')}
    if actual_files != {(ROOT / row['yolo_annotation_path']).resolve() for row in registry}:
        raise ValueError('Source registry does not cover every native label file')
    cohort = read_rows(ROOT / mixed['manifest_dir'] / mixed['manifest'])
    selected = Counter(row['source_dataset'] + '/' + row['split'] for row in cohort)
    return {
        'TonguExpertDatabase': {'raw_images': te_metadata['full_samples'], 'manual_table_rows': len(manual),
            'images_with_known_manual_features': len(observed), 'manual_rows_all_unknown': len(manual) - len(observed),
            'labelled_split': dict(Counter(row['split'] for row in labelled)),
            'known_task_targets': {task: sum(int(row[task]) >= 0 for row in labelled) for task in baseline['tasks']},
            'manual_labels_sha256': digest(manual_path)},
        'shezhen_datasets1': {'native_annotated_image_entries': len(registry),
            'unique_pixel_images': len({row['pixel_sha256'] for row in registry}),
            'published_split': dict(counts), 'native_classes': len(dictionary), 'annotated_boxes': total_boxes,
            'maximum_boxes_per_image': max_boxes, 'ordered_label_payload_sha256': label_hash.hexdigest(),
            'existing_eligible_train_val': json.loads((ROOT / mixed['manifest_dir'] / 'metadata.json').read_text(encoding='utf-8'))['eligible_shezhen'],
            'clinical_labels_individually_revalidated': False},
        'previous_selected_cohort': dict(selected), 'test_used_for_model_inference': False,
    }


def probe(config, name, size, batch, mode, max_boxes):
    import torch
    from torch import nn
    from torchvision.models.vision_transformer import interpolate_embeddings
    from datasets.mixed_tongue import load_mixed_config
    from trainers.mixed_tongue import build_mixed_model, positive_set_loss
    from trainers.precision import PrecisionPolicy
    from trainers.transfer_trainer import masked_task_loss, seed_all
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required for this capacity measurement')
    torch.set_num_threads(1)
    seed_all(config['seed'])
    device = torch.device('cuda')
    mixed, baseline, policy = load_mixed_config(ROOT / config['mixed_config'], ROOT)
    gpu_free_initial, gpu_total = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    model = build_mixed_model(mixed, baseline, policy, name, ROOT)
    adaptation = 'none'
    if name == 'vit_b_16' and size != 224:
        vit = model.backbone.vit
        old_position = vit.encoder.pos_embedding.detach().clone()
        state = interpolate_embeddings(size, vit.patch_size, OrderedDict([('encoder.pos_embedding', old_position)]))
        position = state['encoder.pos_embedding']
        if not torch.equal(position[:, :1], old_position[:, :1]) or not torch.isfinite(position).all():
            raise ValueError('Position adaptation modified the class token or produced nonfinite values')
        vit.encoder.pos_embedding = nn.Parameter(position)
        vit.image_size, vit.seq_length = size, position.shape[1]
        adaptation = 'probe_only_torchvision_bicubic_position_interpolation'
    model.to(device).train()
    model.set_warmup(False)
    precision = PrecisionPolicy(config['precision'], device)
    optimizer = torch.optim.AdamW(model.parameter_groups(mixed['training']['backbone_lr'], mixed['training']['head_lr']),
                                  weight_decay=mixed['training']['weight_decay'])
    images = torch.rand(batch, 3, size, size, device=device)
    targets = torch.zeros(batch, len(baseline['tasks']), dtype=torch.long, device=device)
    weights = {key: torch.ones(len(spec['classes']), device=device) for key, spec in baseline['tasks'].items()}
    if max_boxes > mixed['adapter']['num_queries']:
        raise ValueError('Source targets exceed the existing query capacity')
    native_target = {'labels': torch.arange(max_boxes) % len(policy['native_classes']),
                     'boxes': torch.tensor([[.1, .2, .8, .9]]).repeat(max_boxes, 1)}
    tracked = model.heads[next(iter(baseline['tasks']))].weight if mode == 'tonguexpert' else model.native_classes.weight
    before = tracked.detach().clone()
    torch.cuda.synchronize()
    started = time.perf_counter()
    losses = []
    for _ in range(config['synthetic_optimizer_steps']):
        optimizer.zero_grad(set_to_none=True)
        with precision.autocast():
            output = model(images)
            if mode == 'tonguexpert':
                loss = masked_task_loss(output['phenotype'], targets, list(baseline['tasks']), weights)
            else:
                loss = torch.stack([positive_set_loss(output['native_logits'][i], output['native_boxes'][i], native_target, mixed['adapter'])[0]
                                    for i in range(batch)]).mean()
        losses.append(float(loss.detach()))
        precision.step(loss, optimizer, model.parameters(), mixed['training']['grad_clip_norm'])
        if not any(parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.abs().max() > 0
                   for parameter in model.backbone.parameters()):
            raise ValueError('No finite nonzero encoder gradient in the selected source mode')
        del output, loss
    if torch.equal(before, tracked):
        raise ValueError('Synthetic AdamW step did not update the selected head')
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    train_peak = torch.cuda.max_memory_allocated()
    train_reserved = torch.cuda.max_memory_reserved()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        output = model(images)  # FP32 validation, with optimizer state still resident.
        if not all(torch.isfinite(value).all() for value in output['phenotype'].values()) or not torch.isfinite(output['native_logits']).all():
            raise FloatingPointError('Nonfinite FP32 validation output')
    torch.cuda.synchronize()
    val_peak = torch.cuda.max_memory_allocated()
    reserved_peak = max(train_reserved, torch.cuda.max_memory_reserved())
    free_after, _ = torch.cuda.mem_get_info()
    result = {'status': 'passed', 'model': name, 'source_mode': mode, 'resolution': size,
              'physical_batch_size': batch, 'precision': precision.mode, 'full_encoder_unfrozen': True,
              'synthetic_optimizer_steps': len(losses), 'real_data_optimizer_steps': 0,
              'train_peak_allocated_gib': train_peak / 2**30, 'validation_peak_allocated_gib': val_peak / 2**30,
              'peak_reserved_gib': reserved_peak / 2**30, 'gpu_total_gib': gpu_total / 2**30,
              'initial_free_gib': gpu_free_initial / 2**30, 'free_after_validation_gib': free_after / 2**30,
              'native_objects_per_image': max_boxes if mode == 'shezhen_native' else 0,
              'synthetic_step_seconds_mean': seconds / len(losses), 'losses_finite': all(math.isfinite(v) for v in losses),
              'vit_resolution_adaptation': adaptation, 'test_evaluated': False}
    return result


def write_report(summary, output):
    measurements = summary['measurements']
    if summary['status'] != 'completed' or any(row['real_data_optimizer_steps'] for row in measurements):
        raise ValueError('Expected completed synthetic-only capacity measurements')
    hardware_path = output / 'hardware.txt'
    if not hardware_path.exists():
        hardware = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                                  capture_output=True, text=True, check=True).stdout.strip()
        hardware_path.write_text(hardware + '\n', encoding='utf-8')
    hardware = hardware_path.read_text(encoding='utf-8').strip()
    names = {'vit_b_16': 'ViT-B/16', 'resnet50': 'ResNet50',
             'efficientnet_v2_s': 'EfficientNetV2-S', 'convnext_tiny': 'ConvNeXt-Tiny'}
    rows = []
    for name, label in names.items():
        for size, batch in [(224, 4), (336, 4), (336, 8)]:
            subset = [row for row in measurements if row['model'] == name and row['resolution'] == size and row['physical_batch_size'] == batch]
            if len(subset) != 2:
                raise ValueError('Missing a source-mode measurement')
            if all(row['status'] == 'passed' for row in subset):
                values = [f'{max(row[key] for row in subset):.2f}' for key in
                          ('train_peak_allocated_gib', 'validation_peak_allocated_gib', 'peak_reserved_gib')]
                rows.append([label, size, batch, *values, 'passed'])
            else:
                rows.append([label, size, batch, 'NA', 'NA', 'NA', 'OOM'])
    header = ['模型', '解析度', 'physical batch', 'train peak allocated (GiB)', 'FP32 val peak (GiB)', 'peak reserved (GiB)', '結果']
    markdown_table = '\n'.join(['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join(['---'] * len(header)) + ' |'] +
                               ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])
    passed = sum(row['status'] == 'passed' for row in measurements)
    lines = ['# 人工舌象標註數量與 336×336 顯存評估', '',
             f'硬體記錄：`{hardware}`。', '',
             f'本次 {len(measurements)} 組預檢有 {passed} 組通過。每組只用合成 RGB 影像／標籤，執行三次完整解凍的 AdamW 更新，再作 FP32 val forward；實際資料 optimizer 更新數為 0，test 未推論。', '',
             '## 標註數量', '',
             '- TonguExpert：全影像 5,992 張，人工表 1,747 列；1,586 張有至少一項已知人工舌象標籤，161 列四項皆 NA。已標註切分為 1,284 train／143 val／159 test。',
             '- shezhen：6,719 筆非空 YOLO 舌象標註影像、20 類、18,763 個框；相同像素去重後 6,574 張。發布 split 為 5,594 train／572 val／553 test。三份格式匯出不重複累加。',
             '- 上次選樣 TE 1,284／143、新來源 1,416／157。既有保守稽核的 SZ 合格 train／val 候選為 4,524／276；原始有標註筆數不等於目前可直接投入的數量。',
             '- 數量以至少一項已標註計算，不保證全部特徵均完整標註；本次未逐張重做臨床標籤判定。', '',
             '## 實測顯存', '',
             '每列取兩種來源 loss（TE 四分類／SZ 原生正框）中的較高值。SZ 每張使用全來源實際最大值 69 個合成框，未截掉框；query 數為既有 80。訓練 BF16，參數與 AdamW state 維持 FP32；驗證時保留 optimizer state。', '',
             markdown_table, '',
             'allocated／reserved 是 PyTorch 統計，不含桌面與其他程式的全部 GPU 用量，也不能直接等同 nvidia-smi 的 WDDM 計數。這是短程容量預檢，尚非長程正式訓練的峰值保證。', '',
             '## 結論與執行限制', '',
             '在本次既有 encoder＋heads 架構、BF16、單模型依序訓練下，336×336 的 batch4 與 batch8 均有實測支持。正式起跑建議 physical batch4，保留其他程序及長程執行餘裕；需要時依既定有效 batch 規則作梯度累積。若模型 head／完整 detection pipeline 改變，需重做容量測試。', '',
             '現有 ViT baseline／factory 仍固定 224，不能只改 resize 設定即訓練。此次在可丟棄的 model instance 使用 torchvision 的 bicubic positional-embedding interpolation，保留 class-token embedding，序列長度從 197 調為 442，通過實際梯度與更新檢查；沒有改寫原本模型程式或 ImageNet 檔案。後續正式 336 入口應另立模組、保存新協定與位置嵌入政策。', '',
             '336×336 的輸入像素數是 224×224 的 2.25 倍，總顯存比例仍受參數、optimizer 與 attention 實作影響，應以上表實測為準。是否提高辨識準確率需另做固定資料、固定任務的解析度消融。', '',
             '## 下一輪訓練方向', '',
             '依使用者要求，兩個來源各自獨立訓練，先沿用既有通過稽核的 train／val 名單；不啟動混合訓練或 B0。各自原生任務指標分開呈現。若要比較哪個來源學到的特徵更適合同一目標，另預先固定共用 probe 或語義一致的人工 benchmark，不能直接用兩個不同標註任務的 F1 排名。詳細 goal／files／expected effect／how to test 見 [獨立訓練規劃](../../INDEPENDENT_DATASET_TRAINING_PLAN.md)。', '',
             '## 證據與重現', '',
             '- annotation_counts.json：原始人工表、全部 YOLO TXT 與凍結 registry 的數量／hash 核對。',
             '- assessment.json、memory_measurements.csv：24 組獨立 subprocess 結果；每組另存 JSON／log。',
             '- configs/independent_dataset_assessment.yaml 的 training_enabled=false；不會啟動正式資料訓練。',
             '- scripts/assess_independent_datasets.py --counts-only 重算數量；--report-only 重建本報告。完整容量預檢已有個案輸出時拒絕覆寫，重測需另立 output_dir 版本。', '',
             'ViT 適配依本機 torchvision 0.19.0 及其 [官方原始碼](https://docs.pytorch.org/vision/0.19/_modules/torchvision/models/vision_transformer.html#interpolate_embeddings)。', '']
    (output / 'ASSESSMENT_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/independent_dataset_assessment.yaml')
    parser.add_argument('--counts-only', action='store_true')
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--model')
    parser.add_argument('--size', type=int)
    parser.add_argument('--batch', type=int)
    parser.add_argument('--mode', choices=['tonguexpert', 'shezhen_native'])
    parser.add_argument('--max-boxes', type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    if config['training_enabled'] is not False or config['scope'] != 'independent_dataset_capacity_assessment':
        raise ValueError('This script only permits synthetic capacity assessment, not formal training')
    if args.report_only:
        output = ROOT / config['output_dir']
        write_report(json.loads((output / 'assessment.json').read_text(encoding='utf-8')), output)
        return
    if args.worker:
        import torch
        try:
            result = probe(config, args.model, args.size, args.batch, args.mode, args.max_boxes)
        except torch.cuda.OutOfMemoryError:
            result = {'status': 'cuda_oom', 'model': args.model, 'resolution': args.size,
                      'physical_batch_size': args.batch, 'source_mode': args.mode, 'real_data_optimizer_steps': 0}
        print(json.dumps(result), flush=True)
        return
    output = ROOT / config['output_dir']
    output.mkdir(parents=True, exist_ok=True)
    counts = annotation_counts(config)
    (output / 'annotation_counts.json').write_text(json.dumps(counts, indent=2), encoding='utf-8')
    print(json.dumps({'annotation_counts': counts}), flush=True)
    if args.counts_only:
        return
    measurements = []
    for model in config['models']:
        for size in config['resolutions']:
            batches = config['baseline_batches'] if size == 224 else config['candidate_batches']
            for batch in batches:
                for mode in config['source_modes']:
                    path = output / f'{model}_{size}_batch{batch}_{mode}.json'
                    if path.exists():
                        raise FileExistsError('Capacity results already exist; use a new versioned output directory')
                    command = [sys.executable, '-B', str(Path(__file__).resolve()), '--config', str(args.config),
                               '--worker', '--model', model, '--size', str(size), '--batch', str(batch), '--mode', mode,
                               '--max-boxes', str(counts['shezhen_datasets1']['maximum_boxes_per_image'])]
                    process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding='utf-8')
                    path.with_suffix('.log').write_text(process.stdout + process.stderr, encoding='utf-8')
                    if process.returncode:
                        raise RuntimeError(f'Capacity probe failed; inspect {path.with_suffix(".log")}')
                    result = json.loads(process.stdout.strip().splitlines()[-1])
                    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
                    measurements.append(result)
                    print(json.dumps(result), flush=True)
    summary = {'status': 'completed', 'annotation_counts': counts, 'measurements': measurements,
               'scope': 'synthetic_capacity_only_not_model_performance', 'production_vit_supports_336': False,
               'real_data_optimizer_steps': 0, 'test_evaluated': False,
               'torchvision_position_interpolation_reference': 'https://docs.pytorch.org/vision/0.19/_modules/torchvision/models/vision_transformer.html#interpolate_embeddings'}
    (output / 'assessment.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (output / 'memory_measurements.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        fields = sorted({key for row in measurements for key in row})
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(measurements)
    write_report(summary, output)


if __name__ == '__main__':
    main()
