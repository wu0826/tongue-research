"""Plot saved trial histories in a process that never imports torch or torchvision."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(output):
    output = Path(output)
    snapshot = json.loads((output / 'config_snapshot.json').read_text(encoding='utf-8'))
    labels = {'vit_b_16': 'ViT-B/16', 'resnet50': 'ResNet50',
              'efficientnet_v2_s': 'EfficientNetV2-S', 'convnext_tiny': 'ConvNeXt-Tiny'}
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for model in snapshot['baseline']['models']:
        report = json.loads((output / model / 'report.json').read_text(encoding='utf-8'))
        epochs = [entry['epoch'] for entry in report['history']]
        axes[0].plot(epochs, [entry['val']['macro_f1'] for entry in report['history']], label=labels[model])
        axes[1].plot(epochs, [entry['val']['native_auxiliary']['mean_positive_set_loss'] for entry in report['history']], label=labels[model])
    axes[0].set(title='TonguExpert validation', ylabel='Mean task Macro-F1', ylim=(0, 1))
    axes[1].set(title='shezhen validation', ylabel='Native positive-annotation loss')
    for axis in axes:
        axis.set_xlabel('Epoch')
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    figure.savefig(output / 'learning_curves.png', dpi=180)
    plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    plot(parser.parse_args().output_dir)
