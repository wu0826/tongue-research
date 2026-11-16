"""Version-compatible torch 2.4 AMP policy. BF16 uses FP32 parameters without scaling."""
from contextlib import nullcontext
import torch


def resolve_precision(mode, device_type, bf16_supported=False):
    if mode not in {'off', 'auto', 'bf16', 'fp16'}:
        raise ValueError('precision must be off, auto, bf16, or fp16')
    if device_type != 'cuda':
        if mode in {'fp16', 'bf16'}:
            raise ValueError('Explicit mixed precision requires CUDA in this training workflow')
        return 'off'
    if mode == 'auto':
        return 'bf16' if bf16_supported else 'fp16'
    if mode == 'bf16' and not bf16_supported:
        raise ValueError('BF16 is not supported by the selected GPU')
    return mode


class PrecisionPolicy:
    def __init__(self, mode, device):
        self.device = torch.device(device)
        self.mode = resolve_precision(mode, self.device.type,
                                      self.device.type == 'cuda' and torch.cuda.is_bf16_supported())
        self.dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(self.mode)
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.mode == 'fp16')

    def autocast(self):
        return torch.autocast('cuda', dtype=self.dtype) if self.mode != 'off' else nullcontext()

    def step(self, loss, optimizer, parameters, clip_norm=1.0):
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training loss')
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(parameters, clip_norm, error_if_nonfinite=self.mode != 'fp16')
        self.scaler.step(optimizer)
        self.scaler.update()
        return float(norm)
