"""Train the RSI segmenters with common raster targets and in-memory selection."""
from contextlib import nullcontext
import time

from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from datasets.tonguexpert import file_digest
from datasets.transforms import build_basic_transform
from models.segmentation.transunet import TransUNet


def build_segmenter(name, root, settings, *, initialize=True):
    if name == 'yolo11s_seg':
        from ultralytics import YOLO
        from ultralytics.nn.tasks import SegmentationModel
        from ultralytics.utils import DEFAULT_CFG_DICT, IterableSimpleNamespace

        model = SegmentationModel('yolo11s-seg.yaml', nc=1, verbose=False)
        model.args = IterableSimpleNamespace(**{**DEFAULT_CFG_DICT, 'overlap_mask': False})
        if initialize:
            source = settings['yolo_initialization']
            path = root / source['path']
            if file_digest(path) != source['sha256']:
                raise ValueError('YOLO11 initialization differs from the official release')
            model.load(YOLO(str(path), task='segment').model, verbose=False)
        return model
    if name == 'deeplabv3_resnet50':
        from torchvision.models.segmentation import deeplabv3_resnet50

        return deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=1, aux_loss=False)
    if name == 'segformer_b0':
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        return SegformerForSemanticSegmentation(SegformerConfig(num_labels=1))
    if name == 'transunet':
        return TransUNet()
    raise ValueError(f'Unknown segmentation model: {name}')


def cache_samples(root, rows, settings):
    transform = build_basic_transform(settings, task='segmentation')
    height, width = transform.image_size
    images = torch.empty((len(rows), 3, height, width), dtype=torch.uint8)
    masks = torch.empty((len(rows), 1, height, width), dtype=torch.uint8)
    for index, row in enumerate(rows):
        with Image.open(root / row['image_path']) as image, Image.open(root / row['mask_path']) as mask:
            sample = transform({'image': image.convert('RGB'), 'mask': mask.convert('L')})
        images[index] = sample['image'].mul(255).round().to(torch.uint8)
        masks[index] = sample['mask'].to(torch.uint8)
        if not masks[index].any():
            raise ValueError(f"Empty segmentation target after resizing: {row['sid']}")
    return TensorDataset(images, masks)


def semantic_logits(model, name, images):
    output = model(images)
    if name == 'segformer_b0':
        return F.interpolate(output.logits, images.shape[-2:], mode='bilinear', align_corners=False)
    return output['out' if name == 'deeplabv3_resnet50' else 'logits']


def yolo_targets(images, masks):
    batch_size, _, height, width = masks.shape
    bitmap = masks[:, 0] > 0
    x, y = bitmap.any(dim=1), bitmap.any(dim=2)
    xx = torch.arange(width, device=images.device)
    yy = torch.arange(height, device=images.device)
    x0, x1 = torch.where(x, xx, width).amin(1), torch.where(x, xx + 1, 0).amax(1)
    y0, y1 = torch.where(y, yy, height).amin(1), torch.where(y, yy + 1, 0).amax(1)
    boxes = torch.stack(((x0 + x1) / (2 * width), (y0 + y1) / (2 * height),
                         (x1 - x0) / width, (y1 - y0) / height), dim=1)
    return {'img': images, 'masks': masks[:, 0], 'bboxes': boxes,
            'batch_idx': torch.arange(batch_size, device=images.device),
            'cls': images.new_zeros((batch_size, 1))}


def training_loss(model, name, images, masks):
    if name == 'yolo11s_seg':
        loss, _ = model(yolo_targets(images, masks))
        return loss.sum() / len(images)
    logits = semantic_logits(model, name, images).float()
    probabilities = logits.sigmoid()
    match = (probabilities * masks).sum(dim=(1, 2, 3))
    total = (probabilities + masks).sum(dim=(1, 2, 3))
    dice_loss = 1 - ((2 * match + 1e-6) / (total + 1e-6)).mean()
    return F.binary_cross_entropy_with_logits(logits, masks) + dice_loss


def predict_mask_batch(model, name, images, settings):
    if name != 'yolo11s_seg':
        return semantic_logits(model, name, images).sigmoid() >= settings['mask_threshold']
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import process_mask

    output, auxiliary = model(images)
    detections = non_max_suppression(output, conf_thres=settings['detection_confidence'], max_det=1, nc=1)
    prototypes = auxiliary[-1]
    masks = torch.zeros_like(images[:, :1], dtype=torch.bool)
    for index, detections_for_image in enumerate(detections):
        if len(detections_for_image):
            masks[index] = process_mask(prototypes[index], detections_for_image[:, 6:],
                                        detections_for_image[:, :4], images.shape[-2:], upsample=True)
    return masks


@torch.inference_mode()
def validation_dice(model, name, loader, settings, device):
    model.eval()
    score, count = 0.0, 0
    for images, truth in loader:
        images = images.to(device).float().div_(255)
        target = truth.to(device).bool().flatten(1)
        predictions = predict_mask_batch(model, name, images, settings).flatten(1)
        score += (2 * (predictions & target).sum(1) / (predictions.sum(1) + target.sum(1))).sum().item()
        count += len(images)
    return score / count


def fit_segmenter(root, name, train, validation, settings, seed, device):
    torch.manual_seed(seed)
    model = build_segmenter(name, root, settings).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'],
                                  weight_decay=settings['weight_decay'])
    batch_size = settings['batch_size']
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(validation, batch_size=batch_size)
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    best, trace = None, []
    for epoch in range(1, settings['epochs'] + 1):
        start = time.perf_counter()
        model.train()
        total_loss = torch.zeros((), device=device)
        for inputs, target in train_loader:
            images = inputs.to(device).float().div_(255)
            masks = target.to(device).float()
            if settings['preprocessing']['augmentations'].get('flip'):
                flip = torch.rand((len(images), 1, 1, 1), device=device) < 0.5
                images = torch.where(flip, images.flip(-1), images)
                masks = torch.where(flip, masks.flip(-1), masks)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16) if amp else nullcontext():
                loss = training_loss(model, name, images, masks)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.detach() * len(images)
        dice = validation_dice(model, name, val_loader, settings, device)
        trace.append({'epoch': epoch, 'loss': total_loss.item() / len(train), 'validation_dice': dice,
                      'seconds': time.perf_counter() - start})
        print(f'{name} epoch={epoch} validation_mask_dice={dice:.5f}', flush=True)
        if best is None or dice > best['dice']:
            best = {'epoch': epoch, 'dice': dice, 'model': {key: value.detach().cpu().clone()
                                                             for key, value in model.state_dict().items()}}
    model.load_state_dict(best['model'])
    return model.eval(), {'best_epoch': best['epoch'], 'development_mask_dice': best['dice'],
                          'precision': 'bf16' if amp else 'fp32', 'epochs': trace}
