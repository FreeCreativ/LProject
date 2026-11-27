"""Train view-routed lumbar pathology classifiers from CSV manifests."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Subset

from src import (
    DynamicLumbarSpineDataset,
    DynamicViewPathologyModel,
    collate_dynamic_views,
)
from src.models.dynamic_view_model import MODEL_ARCHITECTURE_VERSION


def _split_sizes(count: int) -> Tuple[int, int, int]:
    if count < 3:
        raise ValueError("At least three labeled patients are required for train/validation/test.")
    fractions = (0.70, 0.15, 0.15)
    proportional = [count * fraction for fraction in fractions]
    sizes = [int(value) for value in proportional]
    remainder = count - sum(sizes)
    for index in sorted(
        range(3), key=lambda value: proportional[value] - sizes[value], reverse=True
    )[:remainder]:
        sizes[index] += 1
    for index, size in enumerate(sizes):
        if size == 0:
            donor = max(range(3), key=sizes.__getitem__)
            sizes[donor] -= 1
            sizes[index] = 1
    return sizes[0], sizes[1], sizes[2]


def _patient_splits(
    dataset: DynamicLumbarSpineDataset, seed: int
) -> Tuple[List[int], List[int], List[int]]:
    patient_samples: Dict[str, List[int]] = {}
    for index, sample in enumerate(dataset.samples):
        if not torch.isfinite(sample["targets"]).any():
            continue
        patient_samples.setdefault(sample["patient_id"], []).append(index)
    patient_ids = sorted(patient_samples)
    sizes = _split_sizes(len(patient_ids))
    random.Random(seed).shuffle(patient_ids)
    train_end = sizes[0]
    validation_end = train_end + sizes[1]
    patient_splits = (
        patient_ids[:train_end],
        patient_ids[train_end:validation_end],
        patient_ids[validation_end:],
    )
    if any(not split for split in patient_splits):
        raise RuntimeError("Patient split unexpectedly produced an empty partition.")
    return tuple(
        [index for patient_id in patient_ids_in_split for index in patient_samples[patient_id]]
        for patient_ids_in_split in patient_splits
    )


def _move_batch(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
    return {
        "views": {name: image.to(device) for name, image in batch["views"].items()},
        "view_masks": {
            name: mask.to(device) for name, mask in batch["view_masks"].items()
        },
        "targets": {
            name: target.to(device) for name, target in batch["targets"].items()
        },
    }


def _evaluate(
    model: DynamicViewPathologyModel,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            moved = _move_batch(batch, device)
            if not torch.isfinite(
                moved["targets"]["pathology_presence"]
            ).any():
                continue
            output = model(
                moved["views"],
                moved["view_masks"],
                moved["targets"],
            )
            if not torch.isfinite(output["loss"]):
                raise FloatingPointError("Validation produced a non-finite loss.")
            losses.append(float(output["loss"].cpu()))
    if not losses:
        raise RuntimeError("Validation split contains no labeled pathology targets.")
    return sum(losses) / len(losses)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-csv", type=Path, required=True)
    parser.add_argument("--labels-csv", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/lumbar_pathology.pt"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.image_size, args.base_channels) < 1:
        parser.error("epochs, batch-size, image-size, and base-channels must be positive")
    if args.learning_rate <= 0:
        parser.error("learning-rate must be positive")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = DynamicLumbarSpineDataset(
        args.images_csv,
        labels_csv=args.labels_csv,
        image_root=args.image_root,
        image_size=(args.image_size, args.image_size),
    )
    train_indices, validation_indices, test_indices = _patient_splits(
        dataset, args.seed
    )

    def loader(indices: Sequence[int], shuffle: bool) -> DataLoader:
        return DataLoader(
            Subset(dataset, list(indices)),
            batch_size=args.batch_size,
            shuffle=shuffle,
            collate_fn=collate_dynamic_views,
        )

    train_loader = loader(train_indices, shuffle=True)
    validation_loader = loader(validation_indices, shuffle=False)
    test_loader = loader(test_indices, shuffle=False)
    model = DynamicViewPathologyModel(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_validation_loss = math.inf

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            moved = _move_batch(batch, device)
            if not torch.isfinite(
                moved["targets"]["pathology_presence"]
            ).any():
                continue
            optimizer.zero_grad(set_to_none=True)
            output = model(moved["views"], moved["view_masks"], moved["targets"])
            if not torch.isfinite(output["loss"]):
                raise FloatingPointError("Training produced a non-finite loss.")
            output["loss"].backward()
            optimizer.step()
            train_losses.append(float(output["loss"].detach().cpu()))
        if not train_losses:
            raise RuntimeError("Training split contains no labeled pathology targets.")

        validation_loss = _evaluate(model, validation_loader, device)
        train_loss = sum(train_losses) / len(train_losses)
        print(
            f"Epoch {epoch}/{args.epochs}: train_loss={train_loss:.6f}, "
            f"validation_loss={validation_loss:.6f}"
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "architecture_version": MODEL_ARCHITECTURE_VERSION,
                    "base_channels": args.base_channels,
                    "image_size": args.image_size,
                    "pathology_labels": list(DynamicLumbarSpineDataset.PATHOLOGY_LABELS),
                    "validation_loss": validation_loss,
                    "seed": args.seed,
                },
                args.output,
            )

    checkpoint = torch.load(args.output, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss = _evaluate(model, test_loader, device)
    print(f"Held-out test loss: {test_loss:.6f}")
    print(f"Best checkpoint: {args.output}")


if __name__ == "__main__":
    main()
