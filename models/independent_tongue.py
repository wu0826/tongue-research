"""Resolution-aware instance construction, preserving the original 224 baseline code."""
from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn
from torchvision.models.vision_transformer import interpolate_embeddings

from .mixed_tongue import MixedTongueModel
from .tongue_transfer import create_backbone


def adapt_vit_resolution(backbone, size):
    vit = backbone.vit
    if size <= 0 or size % vit.patch_size:
        raise ValueError('ViT resolution must be a positive multiple of the patch size')
    if size == vit.image_size:
        return
    old = vit.encoder.pos_embedding.detach().clone()
    state = interpolate_embeddings(size, vit.patch_size, OrderedDict([('encoder.pos_embedding', old)]))
    position = state['encoder.pos_embedding']
    if not torch.equal(position[:, :1], old[:, :1]) or not torch.isfinite(position).all():
        raise ValueError('Invalid pretrained positional embedding adaptation')
    vit.encoder.pos_embedding = nn.Parameter(position)
    vit.image_size, vit.seq_length = size, position.shape[1]


def build_independent_model(config, mixed, baseline, policy, name, root):
    height, width = mixed['preprocessing']['image_size']
    if height != width:
        raise ValueError('Independent trial requires square image input')
    backbone = create_backbone(name, Path(root) / baseline['models'][name], baseline['feature_dim'], pretrained=True)
    settings = mixed['adapter']
    model = MixedTongueModel(backbone, {key: len(spec['classes']) for key, spec in baseline['tasks'].items()},
                             len(policy['native_classes']), settings['num_queries'], settings['hidden_dim'], baseline['dropout'])
    if name == 'vit_b_16':
        adapt_vit_resolution(model.backbone, height)
    return model
