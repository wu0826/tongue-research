"""Run the VS Code experiment and publish a local notification after export."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'outputs/crop_ensemble_100'


def write_status(**status):
    path = OUTPUT / 'launcher_status.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(status, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def completion_message():
    report = json.loads((OUTPUT / 'development_methods.json').read_text(encoding='utf-8'))
    members = report['config']['models']
    lines = []
    averages = {}
    for arm, label in (('original', '原圖'), ('roi', '裁切')):
        results = [seed['development_selected']['arms'][arm] for seed in report['seeds'].values()]
        f1 = mean(result['ensemble']['metrics']['mean']['macro_f1'] for result in results)
        accuracy = mean(result['ensemble']['metrics']['mean']['accuracy'] for result in results)
        averages[arm] = f1
        lines.append(f'{label}集成：平均 Macro-F1 {f1:.2%}，Accuracy {accuracy:.2%}')
        for seed, result in zip(report['seeds'], results, strict=True):
            epochs = '/'.join(str(result[member]['epoch']) for member in members)
            lines.append(f'  seed {seed}：最佳 epochs {epochs}')
    lines.insert(0, 'epoch 順序：ConvNeXt-Tiny／ViT-B/16／ResNet-50／EfficientNetV2-S')
    lines.append(f"裁切集成減原圖集成：{100 * (averages['roi'] - averages['original']):+.2f} 個百分點")
    lines.append('封存 test 未推論。逐任務指標與配對區間請見報表。')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--node')
    parser.add_argument('--artifact-runtime')
    parser.add_argument('--notify', choices=['complete', 'failed'])
    args = parser.parse_args()
    if args.notify:
        from notify_training_completion import show

        if args.notify == 'complete':
            show('舌象裁切集成訓練完成', completion_message(), OUTPUT / 'DL_result.xlsx')
        else:
            status = json.loads((OUTPUT / 'launcher_status.json').read_text(encoding='utf-8'))
            progress_path = OUTPUT / 'progress.json'
            progress = json.loads(progress_path.read_text(encoding='utf-8')) if progress_path.exists() else {}
            details = progress.get('error', status.get('error', '')).strip().splitlines()
            message = '\n'.join(details[-3:])
            show('舌象裁切集成實驗未完成', message + '\n請查看 VS Code 訓練輸出。', OUTPUT)
        return 0
    if not args.node or not args.artifact_runtime:
        parser.error('--node and --artifact-runtime are required')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    python = (sys.executable, '-B', '-u')
    code = 0
    try:
        write_status(status='running', stage='training', pid=os.getpid())
        with (OUTPUT / 'vscode_training.log').open('a', encoding='utf-8') as log:
            def run_step(*command):
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)

            run_step(*python, 'scripts/run_crop_ensemble_100.py')
            write_status(status='running', stage='report', pid=os.getpid())
            run_step(*python, 'scripts/report_crop_ensemble_100.py', 'assemble', str(OUTPUT))
            run_step(args.node, 'scripts/export_constitution_ensemble.mjs', str(OUTPUT), args.artifact_runtime)
            run_step(*python, 'scripts/report_crop_ensemble_100.py', 'verify', str(OUTPUT))
        write_status(status='complete', stage='verified_workbook', pid=os.getpid())
    except BaseException:
        code = 1
        write_status(status='failed', error=traceback.format_exc(), pid=os.getpid())
        traceback.print_exc()
    subprocess.Popen([*python, str(Path(__file__).resolve()), '--notify', 'failed' if code else 'complete'],
                     cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
    return code


if __name__ == '__main__':
    sys.exit(main())
