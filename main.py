"""Runnable wiring example for multimodal lumbar MRI multi-task learning."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader, Subset

from src import (
    ClinicalBERTEncoder,
    DiscLevelLocalizationTask,
    DiscPathologyClassificationTask,
    LumbarSpine2DDataset,
    MultimodalMTLModel,
    MultimodalUNetBackbone,
    SpineSegmentationTask,
    TabularCSVEncoder,
    UNet2DBase,
)
from models.mtl_framework.run_pipeline import compute_split_sizes

CONTEXT_MODE = os.environ.get("CONTEXT_MODE", "csv_labels")
DATA_DIR = Path(__file__).resolve().parent / "data"
IMAGE_SIZE = (128, 128)
BASE_CHANNELS = 8
TRAIN_FRACTION = 0.70
EVAL_FRACTION = 0.15
TEST_FRACTION = 0.15
SPLIT_SEED = 7
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(dataset: LumbarSpine2DDataset) -> MultimodalMTLModel:
    """Construct the encoder, shared backbone, and injected task heads."""
    bottleneck_dim = BASE_CHANNELS * 16
    if CONTEXT_MODE == "clinical_bert":
        context_encoder = ClinicalBERTEncoder(embed_dim=bottleneck_dim)
    elif CONTEXT_MODE == "csv_labels":
        context_encoder = TabularCSVEncoder(
            input_dim=dataset.context_dim,
            embed_dim=bottleneck_dim,
            feature_names=dataset.context_feature_names,
        )
    else:
        raise ValueError(
            "CONTEXT_MODE must be 'clinical_bert' or 'csv_labels', "
            f"got {CONTEXT_MODE!r}."
        )

    backbone = MultimodalUNetBackbone(
        unet=UNet2DBase(in_channels=3, base_channels=BASE_CHANNELS),
        context_encoder=context_encoder,
        num_levels=5,
        attention_heads=4,
    )
    return MultimodalMTLModel(
        backbone=backbone,
        tasks=[
            SpineSegmentationTask(in_channels=BASE_CHANNELS, num_classes=13),
            DiscLevelLocalizationTask(embedding_dim=bottleneck_dim, num_levels=5),
            DiscPathologyClassificationTask(embedding_dim=bottleneck_dim, num_levels=5),
        ],
    )


def make_clinical_report(predictions: Dict[str, Any]) -> Dict[str, Any]:
    """Convert model outputs into a structured, non-diagnostic JSON report."""
    localization = predictions["localization"]["coordinates"][0].detach().cpu()
    pathology = predictions["pathology"]
    morphology = pathology["morphology_logits"][0].softmax(dim=-1).detach().cpu()
    zones = pathology["zone_logits"][0].sigmoid().detach().cpu()
    level_names = LumbarSpine2DDataset.LEVELS
    morphology_names = ("Normal", "Disc Bulge", "Protrusion", "Extrusion", "Sequestration")
    zone_names = LumbarSpine2DDataset.ZONE_CLASSES
    return {
        "status": "research_prediction_not_for_clinical_decision_making",
        "levels": {
            level: {
                "centroid_yx_normalized": [float(value) for value in localization[index]],
                "morphology_probabilities": {
                    name: float(morphology[index, class_index])
                    for class_index, name in enumerate(morphology_names)
                },
                "axial_zone_probabilities": {
                    name: float(zones[index, zone_index])
                    for zone_index, name in enumerate(zone_names)
                },
            }
            for index, level in enumerate(level_names)
        },
    }


def make_patient_loaders(
    dataset: LumbarSpine2DDataset,
    batch_size: int = 1,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create reproducible patient-disjoint training, evaluation, and test loaders."""
    patient_rows: Dict[str, list[int]] = {}
    for index, row in enumerate(dataset.rows):
        patient_id = row.get("patient_id", "").strip()
        if not patient_id:
            raise ValueError(
                "A patient_id is required on every row to prevent patient leakage."
            )
        patient_rows.setdefault(patient_id, []).append(index)

    patient_ids = sorted(patient_rows)
    split_sizes = compute_split_sizes(
        len(patient_ids), TRAIN_FRACTION, EVAL_FRACTION, TEST_FRACTION
    )
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    shuffled = torch.randperm(len(patient_ids), generator=generator).tolist()
    train_end = split_sizes[0]
    eval_end = train_end + split_sizes[1]
    split_patient_ids = (
        {patient_ids[index] for index in shuffled[:train_end]},
        {patient_ids[index] for index in shuffled[train_end:eval_end]},
        {patient_ids[index] for index in shuffled[eval_end:]},
    )
    if (
        split_patient_ids[0] & split_patient_ids[1]
        or split_patient_ids[0] & split_patient_ids[2]
        or split_patient_ids[1] & split_patient_ids[2]
    ):
        raise RuntimeError("Patient leakage detected between dataset splits.")

    split_subsets = []
    for split_ids in split_patient_ids:
        indices = [
            row_index
            for patient_id in split_ids
            for row_index in patient_rows[patient_id]
        ]
        split_subsets.append(Subset(dataset, indices))
    train_loader = DataLoader(split_subsets[0], batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(split_subsets[1], batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(split_subsets[2], batch_size=batch_size, shuffle=False)
    print(
        f"Patient counts: train={len(split_patient_ids[0])}, "
        f"eval={len(split_patient_ids[1])}, test={len(split_patient_ids[2])}"
    )
    return train_loader, eval_loader, test_loader


def evaluate_loader(loader: DataLoader, model: MultimodalMTLModel) -> float:
    """Return mean per-batch MTL loss without updating model parameters."""
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            output = model(
                batch["image"].to(DEVICE),
                move_context(batch["context"], DEVICE),
                move_targets(batch["targets"], DEVICE),
            )
            loss = output["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Evaluation produced a non-finite loss.")
            losses.append(float(loss.cpu()))
    if not losses:
        raise RuntimeError("Cannot evaluate an empty data split.")
    return sum(losses) / len(losses)


def main() -> None:
    """Train with patient splits or run a clearly marked single-sample smoke test."""
    torch.manual_seed(7)
    dataset = LumbarSpine2DDataset(
        data_dir=DATA_DIR,
        context_mode=CONTEXT_MODE,
        image_size=IMAGE_SIZE,
        allow_synthetic_fallback=True,
    )
    model = build_model(dataset).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    if dataset.synthetic:
        batch = next(iter(DataLoader(dataset, batch_size=1, shuffle=False)))
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_output = model(
            batch["image"].to(DEVICE),
            move_context(batch["context"], DEVICE),
            move_targets(batch["targets"], DEVICE),
        )
        train_output["loss"].backward()
        optimizer.step()
        print(
            "Synthetic single-sample smoke test: train/eval/test split skipped "
            "(one synthetic patient cannot populate three disjoint splits)."
        )
        print(f"sample_loss={float(train_output['loss'].detach().cpu()):.6f}")
        inference_batch = batch
    else:
        train_loader, eval_loader, test_loader = make_patient_loaders(dataset)
        for epoch in range(1):
            model.train()
            train_losses = []
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                output = model(
                    batch["image"].to(DEVICE),
                    move_context(batch["context"], DEVICE),
                    move_targets(batch["targets"], DEVICE),
                )
                if not torch.isfinite(output["loss"]):
                    raise FloatingPointError("Training produced a non-finite loss.")
                output["loss"].backward()
                optimizer.step()
                train_losses.append(float(output["loss"].detach().cpu()))
            if not train_losses:
                raise RuntimeError("Training split yielded no batches.")
            eval_loss = evaluate_loader(eval_loader, model)
            print(
                f"Epoch {epoch + 1}: train_loss={sum(train_losses) / len(train_losses):.6f}, "
                f"eval_loss={eval_loss:.6f}"
            )
        test_loss = evaluate_loader(test_loader, model)
        print(f"Held-out test loss: {test_loss:.6f}")
        inference_batch = next(iter(test_loader))

    model.eval()
    with torch.no_grad():
        inference_output = model(
            inference_batch["image"].to(DEVICE),
            move_context(inference_batch["context"], DEVICE),
        )
    report = make_clinical_report(inference_output["predictions"])
    report["sample_source"] = (
        "synthetic_smoke_test" if dataset.synthetic else "labels_csv"
    )
    print(json.dumps(report, indent=2))


def move_context(context: Any, device: torch.device) -> Any:
    """Move tensor tabular inputs while retaining text batches as strings."""
    return context.to(device) if isinstance(context, torch.Tensor) else context


def move_targets(targets: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Move all tensor-valued targets, including the nested pathology bundle."""
    return {
        key: (
            {name: value.to(device) for name, value in target.items()}
            if isinstance(target, dict)
            else target.to(device)
        )
        for key, target in targets.items()
    }


if __name__ == "__main__":
    main()
