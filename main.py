"""Runnable wiring example for multimodal lumbar MRI multi-task learning."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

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

CONTEXT_MODE = os.environ.get("CONTEXT_MODE", "csv_labels")
DATA_DIR = Path(__file__).resolve().parent / "data"
IMAGE_SIZE = (128, 128)
BASE_CHANNELS = 8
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


def main() -> None:
    """Run one smoke-training step and emit a structured sample report."""
    torch.manual_seed(7)
    dataset = LumbarSpine2DDataset(
        data_dir=DATA_DIR,
        context_mode=CONTEXT_MODE,
        image_size=IMAGE_SIZE,
        allow_synthetic_fallback=True,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    batch = next(iter(loader))
    model = build_model(dataset).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    train_output = model(
        batch["image"].to(DEVICE),
        move_context(batch["context"], DEVICE),
        move_targets(batch["targets"], DEVICE),
    )
    train_output["loss"].backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        inference_output = model(
            batch["image"].to(DEVICE),
            move_context(batch["context"], DEVICE),
        )
    print(f"sample_loss={float(train_output['loss'].detach().cpu()):.6f}")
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
