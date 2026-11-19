"""Dependency-injected multimodal lumbar spine multi-task framework."""

from .architectures import (
    DoubleConv2D,
    MultimodalMTLModel,
    MultimodalUNetBackbone,
    UNet2DBase,
)
from .data import StackedLumbarDataset
from .encoders import BaseContextEncoder, ClinicalBERTEncoder, TabularCSVEncoder
from .tasks import (
    BaseTask,
    DiscLevelLocalizationTask,
    DiscPathologyClassificationTask,
    SpineSegmentationTask,
)

__all__ = [
    "BaseContextEncoder",
    "BaseTask",
    "ClinicalBERTEncoder",
    "DiscLevelLocalizationTask",
    "DiscPathologyClassificationTask",
    "DoubleConv2D",
    "MultimodalMTLModel",
    "MultimodalUNetBackbone",
    "SpineSegmentationTask",
    "StackedLumbarDataset",
    "TabularCSVEncoder",
    "UNet2DBase",
]
