"""Train fresh RSI segmenters on the historical development split."""
import argparse
import os
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_config(path):
    override = yaml.safe_load(path.read_text(encoding='utf-8'))
    base = yaml.safe_load((ROOT / override['base_config']).read_text(encoding='utf-8'))
    return {
        **base,
        **override,
        'segmentation': {**base['segmentation'], **override['segmentation']},
    }


def run(config):
    runtime = config['runtime']
    threads = str(runtime['cpu_threads'])
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = threads
    os.environ['OMP_WAIT_POLICY'] = 'PASSIVE'
    os.environ['KMP_BLOCKTIME'] = '0'

    import torch

    from datasets.tonguexpert import file_digest
    from datasets.tonguexpert_rsi import atomic_json, digest
    from scripts.audit_segmentation_rsi_inputs import recover_source
    from scripts.run_segmentation_rsi import prepare_dependencies
    from trainers.segmentation_rsi import cache_samples, fit_segmenter
    from trainers.tonguexpert_rsi import save_state

    if not torch.cuda.is_available():
        raise RuntimeError('The segmentation RSI training run requires CUDA')
    if config['split'] != 'historical_tonguexpert_holdout':
        raise ValueError('Expected the verified historical holdout')
    torch.set_num_threads(runtime['cpu_threads'])
    torch.set_num_interop_threads(runtime['interop_threads'])
    torch.set_float32_matmul_precision('high')
    prepare_dependencies(config)
    output = ROOT / config['output_dir']
    output.mkdir(parents=True, exist_ok=False)

    source_config = yaml.safe_load((ROOT / config['source_config']).read_text(encoding='utf-8'))
    splits, labelled, audit = recover_source(ROOT, source_config)
    del splits['test'], labelled
    settings = config['segmentation']
    device = torch.device('cuda')
    report = {
        'status': 'running',
        'config': config,
        'config_sha256': digest(config),
        'audit': audit,
        'data_use': {'training': 'historical train', 'model_selection': 'historical val'},
        'torch': str(torch.__version__),
        'device': torch.cuda.get_device_name(device),
        'test_model_inference': False,
        'classification_model_inference': False,
        'segmentation': {},
    }
    report_path = output / 'segmentation_methods.json'
    print(f"Verified historical split. Caching {len(splits['train'])} train and "
          f"{len(splits['val'])} val images in memory.", flush=True)
    train = cache_samples(ROOT, splits['train'], settings)
    validation = cache_samples(ROOT, splits['val'], settings)
    for name in settings['models']:
        print(f"Starting {name} from initialization for {settings['epochs']} epochs.", flush=True)
        model, outcome = fit_segmenter(ROOT, name, train, validation, settings, config['seed'], device)
        if len(outcome['epochs']) != settings['epochs']:
            raise RuntimeError(f'Incomplete segmentation training: {name}')
        filename = f'{name}_best.pt'
        path = output / filename
        save_state(path, model.cpu().state_dict())
        del model
        report['segmentation'][name] = {
            **outcome,
            'initialization': settings['yolo_initialization'] if name == 'yolo11s_seg' else 'random',
            'weight_file': filename,
            'weight_sha256': file_digest(path),
        }
        report['status'] = 'complete' if len(report['segmentation']) == len(settings['models']) else 'running'
        atomic_json(report_path, report)
        print(f"{name} complete: best epoch {outcome['best_epoch']}, "
              f"validation Dice {outcome['development_mask_dice']:.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/segmentation_rsi_20epochs.yaml')
    run(load_config(parser.parse_args().config))


if __name__ == '__main__':
    main()
