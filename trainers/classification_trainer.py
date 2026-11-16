from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Subset

from datasets.tongue_dataset import build_train_val_datasets
from datasets.base_dataset import DatasetRecord
from datasets.splits import split_manifest_digest
from datasets.transforms import preprocessing_digest
from evaluators import summarize_classification_metrics
from models.classification import build_classification_model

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


def _resolve_project_path(project_root: Path, value: str | Path | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _compute_balanced_class_weights(
    train_records: list[DatasetRecord],
    num_classes: int,
) -> tuple[Tensor, dict[str, Any]]:
    """Use the same frozen, filtered records as the training loader, never val/test labels."""
    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    counter = Counter()
    labeled_samples = []
    for record in train_records:
        if record.split != "train":
            raise ValueError("Class weights require training records only")
        if record.label is None:
            continue
        if type(record.label) is not int or not 0 <= record.label < num_classes:
            raise ValueError(f"Invalid training label for class weights: {record.image_id}")
        counter[record.label] += 1
        labeled_samples.append((record.image_id, record.label))
    counts = [int(counter.get(index, 0)) for index in range(num_classes)]
    observed_counts = [count for count in counts if count > 0]
    if not observed_counts:
        raise ValueError("Cannot compute class weights without labeled training samples")

    total = sum(observed_counts)
    observed_class_count = len(observed_counts)
    weights = [
        (total / (observed_class_count * count)) if count > 0 else 0.0
        for count in counts
    ]
    weight_tensor = torch.tensor(weights, dtype=torch.float32)
    return weight_tensor, {
        "enabled": True,
        "strategy": "balanced_inverse_frequency",
        "source": "training_dataset.label",
        "split": "train",
        "num_samples": total,
        "contract_version": 2,
        "train_label_sha256": hashlib.sha256(
            json.dumps(sorted(labeled_samples), ensure_ascii=True).encode("utf-8")
        ).hexdigest(),
        "class_counts": counts,
        "class_weights": weights,
    }


def _load_label_map_class_names(
    classification_config: dict[str, Any],
    project_root: Path,
) -> list[str]:
    label_map_path = _resolve_project_path(project_root, classification_config.get("label_map_file"))
    if label_map_path is None or not label_map_path.exists():
        return []

    label_map = json.loads(label_map_path.read_text(encoding="utf-8"))
    label_to_id = label_map.get("label_to_id", {})
    if isinstance(label_to_id, dict) and label_to_id:
        return [
            label
            for label, _ in sorted(
                ((str(label), int(label_id)) for label, label_id in label_to_id.items()),
                key=lambda item: item[1],
            )
        ]

    id_to_label = label_map.get("id_to_label", {})
    if isinstance(id_to_label, dict) and id_to_label:
        return [
            str(label)
            for _, label in sorted(
                ((int(label_id), label) for label_id, label in id_to_label.items()),
                key=lambda item: item[0],
            )
        ]

    return []


def _classification_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    images = [sample["image"] for sample in batch]
    labels = [sample["label"] for sample in batch]

    if any(image is None for image in images):
        raise ValueError("Classification batch contains a missing image tensor.")
    if any(label is None for label in labels):
        raise ValueError("Classification batch contains an ignored or missing label.")

    return {
        "image": torch.stack(images, dim=0),
        "label": torch.tensor([int(label) for label in labels], dtype=torch.long),
        "image_id": [sample["image_id"] for sample in batch],
        "label_name": [sample.get("label_name") for sample in batch],
        "meta": [sample["meta"] for sample in batch],
    }


class ClassificationTrainer(BaseTrainer):
    """Train the original-image constitution classification baseline."""

    def __init__(
        self,
        config: dict[str, Any],
        output_dir: str | None = None,
        project_root: str | Path | None = None,
    ) -> None:
        classification_config = config.get("classification", {})
        feature_pipeline_config = config.get("feature_pipeline", {})
        output_root = output_dir or classification_config.get("output_dir", "outputs/classification")
        super().__init__(config=config, output_dir=output_root)
        self.project_root = Path(project_root or Path.cwd()).resolve()
        self.project_config = config.get("project", {})
        self.classification_config = classification_config
        self.preprocessing_config = config.get("preprocessing", {})
        self.runtime_config = config.get("runtime", {})
        self.feature_pipeline_config = feature_pipeline_config
        self.seed = int(self.project_config.get("seed", 42))
        self.device = _resolve_device(str(self.runtime_config.get("device", "auto")))

        label_map_class_names = _load_label_map_class_names(classification_config, self.project_root)
        self.class_names = label_map_class_names or [
            str(class_name)
            for class_name in classification_config.get("labels", {}).get("class_names", [])
        ]
        self.num_classes = int(
            classification_config.get("num_constitution_classes")
            or len(self.class_names)
            or 1
        )
        self.learning_rate = float(
            classification_config.get("optimizer", {}).get("lr", 3e-4)
        )
        self.weight_decay = float(
            classification_config.get("optimizer", {}).get("weight_decay", 1e-4)
        )
        self.class_weights: Tensor | None = None
        self.class_weight_info: dict[str, Any] = {"enabled": False}
        self._train_val_datasets: tuple[Any, Any] | None = None
        image_size = self.preprocessing_config.get("image_size", [224, 224])
        model_image_size = int(image_size[0]) if image_size else 224

        self.model = build_classification_model(
            classification_config.get("backbone_name", "simple_cnn"),
            in_channels=classification_config.get("in_channels", 3),
            feature_dim=classification_config.get("feature_dim", 128),
            hidden_dim=classification_config.get("hidden_dim", 32),
            pretrained=classification_config.get("pretrained", False),
            pretrained_weights_path=classification_config.get("pretrained_weights_path"),
            image_size=model_image_size,
            num_constitution_classes=self.num_classes,
            num_feature_labels=classification_config.get("num_feature_labels", 1),
            feature_mode=feature_pipeline_config.get("mode", "original"),
            use_mask_guided=feature_pipeline_config.get("use_mask_guided_module", False),
            use_mask_adapter=feature_pipeline_config.get("use_mask_adapter", False),
        ).to(self.device)
        if bool(classification_config.get("use_class_weights", False)):
            train_dataset, _ = self._get_train_val_datasets()
            class_weights, class_weight_info = _compute_balanced_class_weights(
                train_dataset.records, self.num_classes,
            )
            self.class_weights = class_weights.to(self.device)
            self.class_weight_info = {
                **class_weight_info,
                "device": str(self.class_weights.device),
                "manifest_path": str(_resolve_project_path(self.project_root, classification_config.get("labels_manifest"))),
                "split_manifest_sha256": split_manifest_digest(self.config, self.project_root),
            }

        self.loss_fn = nn.CrossEntropyLoss(weight=self.class_weights)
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

    @staticmethod
    def _labeled_subset(dataset: Any) -> Subset:
        indices = [
            index for index, record in enumerate(dataset.records)
            if isinstance(record.label, int)
        ]
        if not indices:
            raise ValueError("No labeled classification samples are available after filtering ignored labels.")
        return Subset(dataset, indices)

    def _get_train_val_datasets(self) -> tuple[Any, Any]:
        if self._train_val_datasets is None:
            self._train_val_datasets = build_train_val_datasets(
                self.config, project_root=self.project_root,
                val_split_ratio=float(self.runtime_config.get("val_split_ratio", 0.1)),
                seed=self.seed, require_masks=False,
            )
        return self._train_val_datasets

    def _build_dataloaders(self) -> tuple[DataLoader, DataLoader]:
        batch_size = int(self.runtime_config.get("batch_size", 4))
        num_workers = int(self.runtime_config.get("num_workers", 0))
        train_dataset, val_dataset = self._get_train_val_datasets()
        train_subset = self._labeled_subset(train_dataset)
        val_subset = self._labeled_subset(val_dataset)

        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=_classification_collate_fn,
        )
        val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=_classification_collate_fn,
        )
        return train_loader, val_loader

    @staticmethod
    def _describe_loader_transform(loader: DataLoader) -> dict[str, Any] | None:
        dataset = loader.dataset
        if isinstance(dataset, Subset):
            dataset = dataset.dataset
        transform = getattr(dataset, "transform", None)
        describe = getattr(transform, "describe", None)
        return describe() if callable(describe) else None

    def _forward_loss(self, image: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
        outputs = self.model(image)
        logits = outputs["constitution_logits"]
        if not isinstance(logits, Tensor):
            raise TypeError("classification model must return tensor constitution_logits.")
        return self.loss_fn(logits, target), logits

    def _train_epoch(self, train_loader: DataLoader, max_batches: int | None = None) -> dict[str, Any]:
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        processed_batches = 0
        predictions: list[int] = []
        targets: list[int] = []

        for batch_index, batch in enumerate(train_loader, start=1):
            if max_batches is not None and batch_index > max_batches:
                break

            image = batch["image"].to(self.device)
            target = batch["label"].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            loss, logits = self._forward_loss(image, target)
            loss.backward()
            self.optimizer.step()

            batch_size = image.shape[0]
            total_samples += batch_size
            processed_batches += 1
            total_loss += float(loss.detach().item()) * batch_size
            predictions.extend(torch.argmax(logits.detach(), dim=1).cpu().tolist())
            targets.extend(target.detach().cpu().tolist())

        if total_samples == 0:
            raise ValueError("No training batches were processed.")

        metrics = summarize_classification_metrics(
            predictions,
            targets,
            class_names=self.class_names,
            num_classes=self.num_classes,
        )
        metrics.update(
            {
                "loss": total_loss / total_samples,
                "num_batches": processed_batches,
                "num_samples": total_samples,
            }
        )
        return metrics

    def validate(self, val_loader: DataLoader, max_batches: int | None = None) -> dict[str, Any]:
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        processed_batches = 0
        predictions: list[int] = []
        targets: list[int] = []

        with torch.no_grad():
            for batch_index, batch in enumerate(val_loader, start=1):
                if max_batches is not None and batch_index > max_batches:
                    break

                image = batch["image"].to(self.device)
                target = batch["label"].to(self.device)
                loss, logits = self._forward_loss(image, target)

                batch_size = image.shape[0]
                total_samples += batch_size
                processed_batches += 1
                total_loss += float(loss.detach().item()) * batch_size
                predictions.extend(torch.argmax(logits.detach(), dim=1).cpu().tolist())
                targets.extend(target.detach().cpu().tolist())

        if total_samples == 0:
            raise ValueError("No validation batches were processed.")

        metrics = summarize_classification_metrics(
            predictions,
            targets,
            class_names=self.class_names,
            num_classes=self.num_classes,
        )
        metrics.update(
            {
                "loss": total_loss / total_samples,
                "num_batches": processed_batches,
                "num_samples": total_samples,
            }
        )
        return metrics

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
                "class_names": self.class_names,
                "class_weight_info": self.class_weight_info,
            },
            checkpoint_path,
        )
        return str(checkpoint_path)

    def _write_metrics(self, filename: str, payload: dict[str, Any]) -> str:
        metrics_path = self.metrics_dir / filename
        metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return str(metrics_path)

    def _describe_model(self) -> dict[str, Any] | None:
        backbone = getattr(self.model, "backbone", None)
        describe = getattr(backbone, "describe", None)
        return describe() if callable(describe) else None

    def dry_run_summary(self, batch_size: int | None = None) -> dict[str, Any]:
        image_size = self.preprocessing_config.get("image_size", [224, 224])
        height, width = int(image_size[0]), int(image_size[1])
        batch_size = batch_size or int(self.runtime_config.get("batch_size", 4))
        dummy_image = torch.zeros(
            batch_size,
            int(self.classification_config.get("in_channels", 3)),
            height,
            width,
            device=self.device,
        )
        with torch.no_grad():
            outputs = self.model(dummy_image)
        return {
            "status": "ready_for_training",
            "trainer": "ClassificationTrainer",
            "task_type": "original_image_constitution_classification",
            "backbone_name": self.classification_config.get("backbone_name", "simple_cnn"),
            "feature_mode": self.feature_pipeline_config.get("mode", "original"),
            "device": str(self.device),
            "loss_name": "CrossEntropyLoss",
            "class_weight_info": self.class_weight_info,
            "model_info": self._describe_model(),
            "input_shape": list(dummy_image.shape),
            "constitution_logits_shape": list(outputs["constitution_logits"].shape),
            "feature_logits_shape": list(outputs["feature_logits"].shape),
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "checkpoint_path": str(self.checkpoints_dir / "classification_last.pt"),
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
        best_macro_f1 = float("-inf")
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

            last_checkpoint_path = self._save_checkpoint("classification_last.pt", epoch, epoch_report)
            if val_metrics["macro_f1"] > best_macro_f1:
                best_macro_f1 = float(val_metrics["macro_f1"])
                best_epoch = epoch
                best_checkpoint_path = self._save_checkpoint("classification_best.pt", epoch, epoch_report)
            self._write_metrics("classification_progress.json", {
                "status": "running", "epoch": epoch, "total_epochs": epochs,
                "best_epoch": best_epoch, "best_macro_f1": best_macro_f1,
                "class_weight_info": self.class_weight_info,
                "train_dataset_size": len(train_loader.dataset), "val_dataset_size": len(val_loader.dataset),
                "history": history,
            })

        final_report = {
            "status": "completed",
            "trainer": "ClassificationTrainer",
            "task_type": "original_image_constitution_classification",
            "backbone_name": self.classification_config.get("backbone_name", "simple_cnn"),
            "feature_mode": self.feature_pipeline_config.get("mode", "original"),
            "device": str(self.device),
            "loss_name": "CrossEntropyLoss",
            "class_weight_info": self.class_weight_info,
            "model_info": self._describe_model(),
            "epochs": epochs,
            "train_dataset_size": len(train_loader.dataset),
            "split_manifest_sha256": split_manifest_digest(self.config, self.project_root),
            "preprocessing_sha256": preprocessing_digest(self.config),
            "val_dataset_size": len(val_loader.dataset),
            "train_transform": self._describe_loader_transform(train_loader),
            "val_transform": self._describe_loader_transform(val_loader),
            "max_train_batches": max_train_batches,
            "max_val_batches": max_val_batches,
            "best_epoch": best_epoch,
            "best_macro_f1": best_macro_f1,
            "best_checkpoint_path": best_checkpoint_path,
            "last_checkpoint_path": last_checkpoint_path,
            "history": history,
        }
        metrics_path = self._write_metrics("classification_training_report.json", final_report)
        final_report["metrics_path"] = metrics_path
        self._write_metrics("classification_progress.json", final_report)
        return final_report
