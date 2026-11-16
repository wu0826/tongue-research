from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from torch.utils.data import Dataset

SampleDict = dict[str, Any]


@dataclass(frozen=True)
class DatasetRecord:
    image_id: str
    image_path: Path | None
    mask_path: Path | None = None
    label: str | int | None = None
    split: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class BaseTongueDataset(Dataset):
    """Minimal base dataset shared by future classification and segmentation paths."""

    def __init__(
        self,
        records: list[DatasetRecord],
        transform: Callable[[SampleDict], SampleDict] | None = None,
    ) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def get_record(self, index: int) -> DatasetRecord:
        return self.records[index]

    def summary(self) -> dict[str, Any]:
        split_counts: dict[str, int] = {}
        missing_images = 0
        missing_masks = 0
        labeled = 0

        for record in self.records:
            split_name = record.split or "unspecified"
            split_counts[split_name] = split_counts.get(split_name, 0) + 1

            if record.image_path is None or not record.image_path.exists():
                missing_images += 1
            if record.mask_path is not None and not record.mask_path.exists():
                missing_masks += 1
            if record.label is not None and str(record.label).strip():
                labeled += 1

        return {
            "num_records": len(self.records),
            "num_labeled": labeled,
            "num_missing_images": missing_images,
            "num_missing_masks": missing_masks,
            "split_counts": split_counts,
        }

    @abstractmethod
    def __getitem__(self, index: int) -> SampleDict:
        raise NotImplementedError
