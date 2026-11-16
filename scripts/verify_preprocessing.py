"""Audit real inputs; optionally run isolated training and prediction smoke tests."""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode, functional as TF

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.splits import read_split_manifest
from datasets.tongue_dataset import load_manifest_records, load_project_config
from datasets.transforms import binarize_mask, build_basic_transform


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/preprocessing_audit")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    random.seed(42)
    config = load_project_config(args.config)
    torch.set_num_threads(int(config.get("runtime", {}).get("torch_num_threads", 1)))
    rows = read_split_manifest(ROOT / config["dataset"]["split_manifest"], ROOT)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    transform = build_basic_transform(config, task='segmentation')
    report = {"segmentation_checked": 0, "classification_checked": 0,
              "inverted_masks_corrected": [],
              "test_grayscale_masks_thresholded": 0, "rotation_max_foreground_loss_fraction": 0.,
              "source_files_verified_unchanged": True, "smoke": {}}
    previews = []
    for row in rows:
        if not row["mask_path"]:
            continue
        with Image.open(ROOT / row["image_path"]) as image, Image.open(ROOT / row["mask_path"]) as mask:
            image, mask = image.convert("RGB"), mask.convert("L")
            sample = transform({"image": image, "mask": mask, "image_id": row["group_id"]})
            assert sample["image"].shape[-2:] == sample["mask"].shape[-2:] == tuple(config["preprocessing"]["image_size"])
            assert set(sample["mask"].unique().tolist()) <= {0., 1.}
            assert torch.isfinite(sample["image"]).all()
            assert torch.count_nonzero(sample["mask"]), f"Empty target: {row['group_id']}"
            invert = row["group_id"] in config["preprocessing"].get("invert_mask_ids", [])
            binary = binarize_mask(mask, config["preprocessing"]["mask_threshold"], invert=invert)
            reference = mask.point(lambda v: 255 if v >= 128 else 0)
            if invert:
                from PIL import ImageOps
                reference = ImageOps.invert(reference)
                report["inverted_masks_corrected"].append(row["group_id"])
            assert binary.tobytes() == reference.tobytes()
            if row["split"] == "test" and len(mask.getcolors(256) or []) > 2:
                report["test_grayscale_masks_thresholded"] += 1
            if row["split"] == "train":
                area = (np.asarray(binary) > 0).sum()
                for angle in (-5, 5):
                    rotated = TF.rotate(binary, angle, interpolation=InterpolationMode.NEAREST, expand=True)
                    loss = max(0., 1. - float((np.asarray(rotated) > 0).sum() / area))
                    report["rotation_max_foreground_loss_fraction"] = max(report["rotation_max_foreground_loss_fraction"], loss)
                    assert loss < .01, f"Rotation loses foreground: {row['group_id']}"
            if row["group_id"] in {"bmp_266", "bmp_1"} or (row["split"] == "test" and len(previews) < 3):
                resized = TF.to_pil_image(sample["image"])
                binary_tensor = sample["mask"][0].bool()
                overlay = resized.copy()
                red = Image.new("RGB", resized.size, (255, 0, 0))
                overlay.paste(Image.blend(resized, red, .35), mask=TF.to_pil_image(binary_tensor.to(torch.uint8) * 255))
                canvas = Image.new("RGB", (resized.width * 2, resized.height))
                canvas.paste(resized, (0, 0)); canvas.paste(overlay, (resized.width, 0))
                destination = output / (row["group_id"] + ".png")
                canvas.save(destination)
                previews.append(str(destination))
        report["segmentation_checked"] += 1

    records = load_manifest_records(ROOT / config["classification"]["labels_manifest"], ROOT)
    for record in records:
        with Image.open(record.image_path) as image:
            sample = transform({"image": image.convert("RGB")})
        assert sample["image"].shape == (3, *config["preprocessing"]["image_size"])
        assert torch.isfinite(sample["image"]).all()
        report["classification_checked"] += 1
    report["previews"] = previews
    print(json.dumps({"audit": {k: v for k, v in report.items() if k not in {"previews", "smoke"}}}), flush=True)

    if args.smoke:
        from trainers import ClassificationTrainer, SegmentationTrainer
        from scripts.predict_masks import build_prediction_records, predict_records
        from models.segmentation.transunet import TransUNet
        odd_model = TransUNet(hidden_dim=8).eval()
        with torch.no_grad():
            for height, width in ((224, 224), (223, 225), (225, 227)):
                assert odd_model(torch.zeros(1, 3, height, width))["logits"].shape[-2:] == (height, width)
        for name, trainer_type in (("segmentation", SegmentationTrainer), ("classification", ClassificationTrainer)):
            smoke = copy.deepcopy(config)
            smoke["runtime"].update(epochs=1, batch_size=2, num_workers=0, device="cpu",
                                    max_train_batches=1, max_val_batches=1)
            smoke[name]["output_dir"] = str(output / ("smoke_" + name))
            trainer = trainer_type(smoke, project_root=ROOT)
            result = trainer.fit()
            report["smoke"][name] = {key: result[key] for key in (
                "status", "train_dataset_size", "val_dataset_size", "split_manifest_sha256", "preprocessing_sha256")}
            if name == "segmentation":
                assert np.isfinite(result["history"][0]["val"]["miou"])
                train, val = trainer._build_dataloaders()
                assert train.dataset.transform.augment and not val.dataset.transform.augment
                for split in ("val", "test"):
                    prediction_records = build_prediction_records(smoke, project_root=ROOT, split=split, limit=1)
                    predictions = predict_records(config=smoke, project_root=ROOT,
                        checkpoint_path=Path(result["last_checkpoint_path"]), output_dir=output / ("predict_" + split),
                        records=prediction_records)
                    for prediction in predictions["predictions"]:
                        with Image.open(prediction["source_image_path"]) as original:
                            size = original.size
                        for artifact in prediction["artifacts"].values():
                            with Image.open(artifact) as saved:
                                assert saved.size == size
            print(json.dumps({name: report["smoke"][name]}), flush=True)
    # Recheck source hashes after the whole run; preprocessing never writes raw labels.
    read_split_manifest(ROOT / config["dataset"]["split_manifest"], ROOT)
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
