"""Cross-fit phenotype heads and constitution heads on selected image representations."""

from copy import deepcopy
import math
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from datasets.constitution_ensemble import file_digest
from datasets.transforms import build_basic_transform
from evaluators.classification_metrics import summarize_classification_metrics
from evaluators.linear_probe import feature_scaler
from trainers.transfer_trainer import seed_all


def save_state(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class EncoderTail(nn.Module):
    """The final residual/transformer block plus its downstream pooling and projection."""

    def __init__(self, member, backbone, *, copy=False):
        super().__init__()
        self.member = member
        if member == "vit_b_16":
            encoder = backbone.vit.encoder
            self.block = encoder.layers[-1]
            self.suffix = encoder.ln
        else:
            encoder = backbone.encoder
            if member == "resnet50":
                self.block = encoder.layer4[-1]
                self.suffix = nn.Sequential(encoder.avgpool, nn.Flatten(1))
            elif member == "convnext_tiny":
                self.block = encoder.features[-1][-1]
                self.suffix = nn.Sequential(encoder.avgpool, encoder.classifier)
            elif member == "efficientnet_v2_s":
                self.block = encoder.features[-2][-1]
                self.suffix = nn.Sequential(encoder.features[-1], encoder.avgpool, nn.Flatten(1), encoder.classifier)
            else:
                raise ValueError(f"Unsupported constitution member: {member}")
        self.projection = backbone.projection
        if copy:
            self.block = deepcopy(self.block)
            self.suffix = deepcopy(self.suffix)
            self.projection = deepcopy(self.projection)
            self.requires_grad_(False)
            self.block.requires_grad_(True)
            self.projection.requires_grad_(True)
        self.eval()

    def forward(self, activation):
        features = self.suffix(self.block(activation))
        if self.member == "vit_b_16":
            features = features[:, 0]
        return self.projection(features)


@torch.no_grad()
def extract_representations(model, tail, pipeline, rows, image_root, batch_size):
    preprocessing = pipeline["preprocessing"]
    transform = build_basic_transform(
        {"preprocessing": {**preprocessing, "normalize": False}}, training=False, task="classification",
    )
    features, activations = [], []
    device = next(model.parameters()).device
    mean = torch.as_tensor(preprocessing["mean"], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.as_tensor(preprocessing["std"], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    current = []
    hook = tail.block.register_forward_pre_hook(lambda _, inputs: current.append(inputs[0].detach()))
    try:
        for start in range(0, len(rows), batch_size):
            images = []
            for row in rows[start:start + batch_size]:
                path = image_root / row["image_path"]
                if row["sha256"] != file_digest(path):
                    raise ValueError(f"Image changed after cohort freeze: {row['sample_id']}")
                with Image.open(path) as image:
                    pixels = transform({"image": image.convert("RGB")})["image"]
                    images.append(pixels.mul(255).round().to(torch.uint8))
            # Match the project's verified original-view ensemble path on Windows.
            inputs = torch.stack(images).contiguous().to(device=device, dtype=torch.float32).div_(255)
            if preprocessing["normalize"]:
                inputs.sub_(mean).div_(std)
            output = model.backbone.forward_features(inputs)
            if len(current) != 1 or not torch.isfinite(output).all():
                raise ValueError("Invalid encoder representation")
            activation = current.pop()
            if start == 0:
                torch.testing.assert_close(tail(activation), output, rtol=1e-4, atol=1e-5)
                current.clear()  # The reference pass also calls the hooked block.
            activations.append(activation)
            features.append(output)
    finally:
        hook.remove()
    return torch.cat(features), torch.cat(activations)


def optimizer(parameters, lr, training):
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=training["weight_decay"])


def minibatches(count, batch_size, seed, epoch, device):
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed + epoch)).to(device)
    return order.split(batch_size)


def step(loss, opt, parameters, config):
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    nn.utils.clip_grad_norm_(parameters, config["grad_clip_norm"], error_if_nonfinite=True)
    opt.step()


def phenotype_labels(rows):
    return torch.tensor(
        [[-1. if value is None else float(value) for value in row["phenotypes"]] for row in rows], dtype=torch.float32,
    )


def masked_binary_loss(logits, targets):
    known = targets >= 0
    if not known.any():
        return None
    return F.binary_cross_entropy_with_logits(logits.float()[known], targets[known])


def fit_phenotypes(features, targets, seed, training, *, tail=None, initial=None, progress=None):
    seed_all(seed)
    device = features.device
    dim = features.shape[-1] if tail is None else tail.projection.out_features
    head = nn.Linear(dim, targets.shape[1]).to(device)
    if initial is not None:
        head.load_state_dict(initial, strict=True)
    settings = {"lr": training["phenotype_lr"]}
    epochs, batch_size = training["head_epochs"], training["head_batch_size"]
    groups = [{"params": list(head.parameters()), **settings}]
    if tail is not None:
        epochs, batch_size = training["fine_tune_epochs"], training["image_batch_size"]
        groups = [
            {"params": list(tail.block.parameters()), "lr": training["fine_tune_block_lr"]},
            {"params": [*tail.projection.parameters(), *head.parameters()], "lr": training["fine_tune_head_lr"]},
        ]
    params = [param for group in groups for param in group["params"]]
    opt = optimizer(groups, groups[0]["lr"], training)
    scheduler = None
    if tail is not None:
        minimum = training["fine_tune_cosine_min_ratio"]
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda epoch: minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * epoch / epochs)),
        )
    use_amp = tail is not None and device.type == "cuda" and training["fine_tune_amp"] and torch.cuda.is_bf16_supported()
    targets = targets.to(device)
    trace = []
    for epoch in range(1, epochs + 1):
        weighted_loss, known_count, updates = 0., 0, 0
        for indices in minibatches(len(features), batch_size, seed, epoch, device):
            opt.zero_grad(set_to_none=True)
            inputs = features[indices]
            batch_targets = targets[indices]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = head(tail(inputs) if tail is not None else inputs)
            loss = masked_binary_loss(logits, batch_targets)
            if loss is None:
                continue
            step(loss, opt, params, training)
            known = int((batch_targets >= 0).sum())
            weighted_loss += float(loss.detach()) * known
            known_count += known
            updates += 1
        if not known_count:
            raise ValueError("No known phenotype labels in the training partition")
        trace.append({
            "epoch": epoch, "train_loss": weighted_loss / known_count, "known_labels": known_count,
            "images": len(features), "updates": updates, "lr": [group["lr"] for group in opt.param_groups],
        })
        if scheduler is not None:
            scheduler.step()
        if progress is not None:
            progress(epoch, epochs, trace[-1]["train_loss"])
    return head, trace


@torch.no_grad()
def phenotype_probabilities(head, features, batch_size, tail=None):
    batches = [head(tail(batch) if tail is not None else batch).float().sigmoid().cpu()
               for batch in features.split(batch_size)]
    output = torch.cat(batches)
    if not torch.isfinite(output).all():
        raise FloatingPointError("Nonfinite phenotype probabilities")
    return output


def rule_scores(probabilities, rules, classes):
    bank = torch.tensor([rule["flags"] for rule in rules], dtype=probabilities.dtype, device=probabilities.device)
    agreement = (probabilities[:, None, :] * bank + (1 - probabilities[:, None, :]) * (1 - bank)).mean(-1)
    groups = [[index for index, rule in enumerate(rules) if rule["constitution"] == name] for name in classes]
    return torch.stack([agreement[:, indices].amax(1) for indices in groups], dim=1)


def constitution_inputs(probabilities, rules, classes, use_rules):
    if use_rules:
        return torch.cat((probabilities, rule_scores(probabilities, rules, classes)), dim=1)
    return probabilities


def cpu_parameters(parameters):
    return {key: value.detach().cpu().clone() for key, value in parameters.state_dict().items()}


def tail_parameters(tail):
    return {"block": cpu_parameters(tail.block), "projection": cpu_parameters(tail.projection)}


def fit_constitution(inputs, targets, dev_inputs, dev_targets, classes, seed, training):
    seed_all(seed)
    targets, dev_targets = targets.to(inputs.device), dev_targets.to(inputs.device)
    center, scale = feature_scaler(inputs)
    inputs = (inputs - center) / scale
    dev_inputs = (dev_inputs - center) / scale
    common = min(inputs.shape[1], training["phenotype_count"])
    initial = nn.Linear(common, len(classes))
    head = nn.Linear(inputs.shape[1], len(classes)).to(inputs.device)
    with torch.no_grad():
        head.weight.zero_()
        head.weight[:, :common].copy_(initial.weight.to(inputs.device))
        head.bias.copy_(initial.bias.to(inputs.device))
    # Inverse square root balances the rare classes without giving each rare sample equal total class mass.
    counts = torch.bincount(targets, minlength=len(classes)).float()
    if not counts.all():
        raise ValueError("Constitution training is missing a class")
    weights = counts.rsqrt()
    weights /= weights.mean()
    opt = optimizer(head.parameters(), training["constitution_lr"], training)
    history, best = [], None
    for epoch in range(1, training["head_epochs"] + 1):
        total_loss = 0.
        for indices in minibatches(len(inputs), training["head_batch_size"], seed, epoch, inputs.device):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(inputs[indices]), targets[indices], weight=weights)
            step(loss, opt, head.parameters(), training)
            total_loss += float(loss.detach()) * len(indices)
        with torch.no_grad():
            logits = head(dev_inputs)
            probabilities = logits.softmax(dim=1)
            verify_probabilities(probabilities)
            metrics = summarize_classification_metrics(
                probabilities.argmax(1).tolist(), dev_targets.tolist(), classes, len(classes),
            )
            row = {
                "epoch": epoch, "train_loss": total_loss / len(inputs),
                "dev_loss": float(F.cross_entropy(logits, dev_targets)),
                "dev_macro_f1": metrics["macro_f1"], "dev_accuracy": metrics["accuracy"],
                "dev_macro_recall": metrics["recall"],
            }
            history.append(row)
            if best is None or metrics["macro_f1"] > best["metrics"]["macro_f1"]:
                best = {"epoch": epoch, "metrics": metrics,
                        "parameters": {**cpu_parameters(head), "center": center.cpu(), "scale": scale.cpu()},
                        "probabilities": probabilities.cpu()}
    return {**best, "history": history, "class_weights": weights.tolist()}


def predict_constitution(parameters, inputs):
    parameters = {key: value.to(inputs.device) for key, value in parameters.items()}
    inputs = (inputs - parameters["center"]) / parameters["scale"]
    result = F.linear(inputs, parameters["weight"], parameters["bias"]).softmax(1)
    verify_probabilities(result)
    return result.cpu()


def verify_probabilities(probabilities):
    totals = probabilities.sum(1)
    if (not torch.isfinite(probabilities).all() or (probabilities < 0).any()
            or not torch.allclose(totals, torch.ones_like(totals), atol=1e-6, rtol=0)):
        raise FloatingPointError("Invalid constitution probabilities")
