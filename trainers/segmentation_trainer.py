from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from datasets.tongue_dataset import build_train_val_datasets
from datasets.splits import split_manifest_digest
from datasets.transforms import preprocessing_digest
from evaluators import summarize_segmentation_metrics
from models.segmentation import build_segmentation_model

from .base_trainer import BaseTrainer


def _resolve_device(device_name: str) -> torch.device:
    normalized = device_name.lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def _to_optional_int(value: Any) -> int | None:
    if value in (None, "", "null"):
        return None
    return int(value)


def _segmentation_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    images = [sample["image"] for sample in batch]
    masks = [sample["mask"] for sample in batch]

    if any(image is None for image in images):
        raise ValueError("Segmentation batch contains a missing image tensor.")
    if any(mask is None for mask in masks):
        raise ValueError("Segmentation batch contains a missing mask tensor.")

    return {
        "image": torch.stack(images, dim=0),
        "mask": torch.stack(masks, dim=0),
        "image_id": [sample["image_id"] for sample in batch],
        "meta": [sample["meta"] for sample in batch],
        "instance_augmentation": [sample.get('instance_augmentation', {'status': 'disabled'}) for sample in batch],
    }


class SegmentationTrainer(BaseTrainer):
    """Minimal semantic segmentation trainer for the TransUNet baseline."""

    def __init__(
        self,
        config: dict[str, Any],
        output_dir: str | None = None,
        project_root: str | Path | None = None,
    ) -> None:
        segmentation_config = config.get("segmentation", {})
        output_root = output_dir or segmentation_config.get("output_dir", "outputs/segmentation")
        super().__init__(config=config, output_dir=output_root)
        self.project_root = Path(project_root or Path.cwd()).resolve()
        self.project_config = config.get("project", {})
        self.segmentation_config = segmentation_config
        self.preprocessing_config = config.get("preprocessing", {})
        self.runtime_config = config.get("runtime", {})
        self.seed = int(self.project_config.get("seed", 42))

        task_type = str(segmentation_config.get("task_type", "semantic")).lower()
        model_name = str(segmentation_config.get("model_name", "transunet")).lower()
        if task_type != "semantic":
            raise ValueError("This trainer currently supports semantic segmentation only.")
        if model_name != "transunet":
            raise ValueError("This trainer currently supports the TransUNet baseline only.")

        self.device = _resolve_device(str(self.runtime_config.get("device", "auto")))
        self.threshold = float(segmentation_config.get("threshold", 0.5))
        self.loss_config = segmentation_config.get("loss", {})
        self.optimizer_config = segmentation_config.get("optimizer", {})
        self.loss_name = str(self.loss_config.get("name", "bce_dice")).lower()
        self.bce_weight = float(self.loss_config.get("bce_weight", 1.0))
        self.dice_weight = float(self.loss_config.get("dice_weight", 1.0))
        self.learning_rate = float(self.optimizer_config.get("lr", 3e-4))
        self.weight_decay = float(self.optimizer_config.get("weight_decay", 1e-4))

        model_kwargs = {
            "in_channels": segmentation_config.get("in_channels", 3),
            "num_classes": segmentation_config.get("num_classes", 1),
            "hidden_dim": segmentation_config.get("hidden_dim", 32),
            "transformer_layers": segmentation_config.get("transformer_layers", 2),
            "transformer_heads": segmentation_config.get("transformer_heads", 8),
            "transformer_dropout": segmentation_config.get("transformer_dropout", 0.1),
            "transformer_mlp_ratio": segmentation_config.get("transformer_mlp_ratio", 4.0),
        }
        self.model = build_segmentation_model(model_name, **model_kwargs).to(self.device)
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        self.checkpoints_dir = self.output_dir / "checkpoints"
        self.metrics_dir = self.output_dir / "metrics"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

    def _set_seed(self) -> None:
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _build_dataloaders(self) -> tuple[DataLoader, DataLoader]:
        batch_size = int(self.runtime_config.get("batch_size", 4))
        num_workers = int(self.runtime_config.get("num_workers", 0))
        val_split_ratio = float(self.runtime_config.get("val_split_ratio", 0.1))

        train_dataset, val_dataset = build_train_val_datasets(
            self.config,
            project_root=self.project_root,
            val_split_ratio=val_split_ratio,
            seed=self.seed,
            require_masks=True,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=_segmentation_collate_fn,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=_segmentation_collate_fn,
        )
        return train_loader, val_loader

    @staticmethod
    def _align_logits_to_mask(logits: Tensor, mask: Tensor) -> Tensor:
        if logits.shape[-2:] != mask.shape[-2:]:
            logits = nn.functional.interpolate(
                logits,
                size=mask.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        if logits.shape[1] != mask.shape[1]:
            raise ValueError(
                f"Logits channel dimension {logits.shape[1]} does not match mask channels {mask.shape[1]}."
            )
        return logits

    def _compute_loss(self, logits: Tensor, mask: Tensor) -> tuple[Tensor, dict[str, float]]:
        bce_loss = self.loss_fn(logits, mask)
        if self.loss_name == "bce":
            return bce_loss, {"bce_loss": float(bce_loss.detach().item()), "dice_loss": 0.0}

        probabilities = torch.sigmoid(logits)
        reduce_dims = tuple(range(1, probabilities.dim()))
        intersection = (probabilities * mask).sum(dim=reduce_dims)
        denominator = probabilities.sum(dim=reduce_dims) + mask.sum(dim=reduce_dims)
        dice_score = (2.0 * intersection + 1e-6) / (denominator + 1e-6)
        dice_loss = 1.0 - dice_score.mean()
        total_loss = (self.bce_weight * bce_loss) + (self.dice_weight * dice_loss)
        return total_loss, {
            "bce_loss": float(bce_loss.detach().item()),
            "dice_loss": float(dice_loss.detach().item()),
        }

    def _train_epoch(self, train_loader: DataLoader, max_batches: int | None = None) -> dict[str, Any]:
        self.model.train()
        total_loss = 0.0
        total_bce_loss = 0.0
        total_dice_loss = 0.0
        total_samples = 0
        processed_batches = 0
        augmentation_counts = Counter()

        for batch_index, batch in enumerate(train_loader, start=1):
            if max_batches is not None and batch_index > max_batches:
                break

            image = batch["image"].to(self.device)
            mask = batch["mask"].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(image)["logits"]
            logits = self._align_logits_to_mask(logits, mask)
            loss, loss_parts = self._compute_loss(logits, mask)
            loss.backward()
            self.optimizer.step()
            augmentation_counts.update(item['status'] for item in batch['instance_augmentation'])

            batch_size = image.shape[0]
            total_samples += batch_size
            processed_batches += 1
            total_loss += float(loss.detach().item()) * batch_size
            total_bce_loss += loss_parts["bce_loss"] * batch_size
            total_dice_loss += loss_parts["dice_loss"] * batch_size

        if total_samples == 0:
            raise ValueError("No training batches were processed.")

        return {
            "loss": total_loss / total_samples,
            "bce_loss": total_bce_loss / total_samples,
            "dice_loss": total_dice_loss / total_samples,
            "num_batches": float(processed_batches),
            "num_samples": float(total_samples),
            "instance_augmentation_counts": dict(augmentation_counts),
        }

    def validate(self, val_loader: DataLoader, max_batches: int | None = None) -> dict[str, Any]:
        self.model.eval()
        total_loss = 0.0
        total_bce_loss = 0.0
        total_dice_loss = 0.0
        total_iou = 0.0
        total_miou = 0.0
        total_dice = 0.0
        total_pixel_accuracy = 0.0
        total_samples = 0
        processed_batches = 0

        with torch.no_grad():
            for batch_index, batch in enumerate(val_loader, start=1):
                if max_batches is not None and batch_index > max_batches:
                    break

                image = batch["image"].to(self.device)
                mask = batch["mask"].to(self.device)

                logits = self.model(image)["logits"]
                logits = self._align_logits_to_mask(logits, mask)
                loss, loss_parts = self._compute_loss(logits, mask)
                batch_metrics = summarize_segmentation_metrics(logits, mask, threshold=self.threshold, from_logits=True)

                batch_size = image.shape[0]
                total_samples += batch_size
                processed_batches += 1
                total_loss += float(loss.detach().item()) * batch_size
                total_bce_loss += loss_parts["bce_loss"] * batch_size
                total_dice_loss += loss_parts["dice_loss"] * batch_size
                total_iou += float(batch_metrics["iou"]) * batch_size
                total_miou += float(batch_metrics["miou"]) * batch_size
                total_dice += float(batch_metrics["dice"]) * batch_size
                total_pixel_accuracy += float(batch_metrics["pixel_accuracy"]) * batch_size

        if total_samples == 0:
            raise ValueError("No validation batches were processed.")

        return {
            "loss": total_loss / total_samples,
            "bce_loss": total_bce_loss / total_samples,
            "dice_loss": total_dice_loss / total_samples,
            "iou": total_iou / total_samples,
            "miou": total_miou / total_samples,
            "dice": total_dice / total_samples,
            "pixel_accuracy": total_pixel_accuracy / total_samples,
            "num_batches": processed_batches,
            "num_samples": total_samples,
        }

    def _save_checkpoint(self, filename: str, epoch: int, metrics: dict[str, Any]) -> str:
        checkpoint_path = self.checkpoints_dir / filename
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "metrics": metrics,
                "config": self.config,
                "split_manifest_sha256": split_manifest_digest(self.config, self.project_root),
                "preprocessing_sha256": preprocessing_digest(self.config),
            },
            checkpoint_path,
        )
        return str(checkpoint_path)

    def _write_metrics(self, filename: str, payload: dict[str, Any]) -> str:
        metrics_path = self.metrics_dir / filename
        metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return str(metrics_path)

    def dry_run_summary(self, batch_size: int | None = None) -> dict[str, Any]:
        image_size = self.preprocessing_config.get("image_size", [224, 224])
        height, width = int(image_size[0]), int(image_size[1])
        batch_size = batch_size or int(self.runtime_config.get("batch_size", 4))
        dummy_input = torch.zeros(
            batch_size,
            int(self.segmentation_config.get("in_channels", 3)),
            height,
            width,
            device=self.device,
        )
        with torch.no_grad():
            outputs = self.model(dummy_input)
        logits = outputs["logits"]
        return {
            "status": "ready_for_training",
            "trainer": "SegmentationTrainer",
            "task_type": self.segmentation_config.get("task_type", "semantic"),
            "model_name": self.segmentation_config.get("model_name", "transunet"),
            "device": str(self.device),
            "input_shape": list(dummy_input.shape),
            "logits_shape": list(logits.shape),
            "checkpoint_path": str(self.checkpoints_dir / "segmentation_last.pt"),
        }

    def fit(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        _ = args, kwargs
        self._set_seed()
        train_loader, val_loader = self._build_dataloaders()
        max_train_batches = _to_optional_int(self.runtime_config.get("max_train_batches"))
        max_val_batches = _to_optional_int(self.runtime_config.get("max_val_batches"))
        epochs = int(self.runtime_config.get("epochs", 1))

        history: list[dict[str, Any]] = []
        best_epoch = 0
        best_dice = float("-inf")
        best_checkpoint_path = ""
        last_checkpoint_path = ""

        for epoch in range(1, epochs + 1):
            train_metrics = self._train_epoch(train_loader, max_batches=max_train_batches)
            val_metrics = self.validate(val_loader, max_batches=max_val_batches)
            epoch_report = {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
            }
            history.append(epoch_report)

            last_checkpoint_path = self._save_checkpoint("segmentation_last.pt", epoch, epoch_report)
            if val_metrics["dice"] > best_dice:
                best_dice = float(val_metrics["dice"])
                best_epoch = epoch
                best_checkpoint_path = self._save_checkpoint("segmentation_best.pt", epoch, epoch_report)

        final_report = {
            "status": "completed",
            "trainer": "SegmentationTrainer",
            "task_type": self.segmentation_config.get("task_type", "semantic"),
            "model_name": self.segmentation_config.get("model_name", "transunet"),
            "device": str(self.device),
            "epochs": epochs,
            "train_dataset_size": len(train_loader.dataset),
            "split_manifest_sha256": split_manifest_digest(self.config, self.project_root),
            "preprocessing_sha256": preprocessing_digest(self.config),
            "val_dataset_size": len(val_loader.dataset),
            "train_transform": train_loader.dataset.transform.describe(),
            "val_transform": val_loader.dataset.transform.describe(),
            "max_train_batches": max_train_batches,
            "max_val_batches": max_val_batches,
            "best_epoch": best_epoch,
            "best_dice": best_dice,
            "best_checkpoint_path": best_checkpoint_path,
            "last_checkpoint_path": last_checkpoint_path,
            "history": history,
        }
        metrics_path = self._write_metrics("segmentation_training_report.json", final_report)
        final_report["metrics_path"] = metrics_path
        return final_report
