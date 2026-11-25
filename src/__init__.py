"""Top-level package for lumbar spine multimodal multi-task learning."""

from .data import (
    DynamicLumbarSpineDataset,
    LumbarSpine2DDataset,
    collate_dynamic_views,
)
from .encoders import BaseContextEncoder, ClinicalBERTEncoder, TabularCSVEncoder
from .models import (
    DoubleConv2D,
    DynamicViewPathologyModel,
    MultimodalMTLModel,
    MultimodalUNetBackbone,
    UNet2DBase,
)
from .tasks import (
    BaseTask,
    DiscLevelLocalizationTask,
    DiscPathologyClassificationTask,
    LumbarPathologyPresenceTask,
    SpineSegmentationTask,
)

__all__ = [
    "BaseContextEncoder",
    "BaseTask",
    "ClinicalBERTEncoder",
    "DiscLevelLocalizationTask",
    "DiscPathologyClassificationTask",
    "DoubleConv2D",
    "DynamicLumbarSpineDataset",
    "DynamicViewPathologyModel",
    "LumbarSpine2DDataset",
    "LumbarPathologyPresenceTask",
    "MultimodalMTLModel",
    "MultimodalUNetBackbone",
    "SpineSegmentationTask",
    "TabularCSVEncoder",
    "UNet2DBase",
    "collate_dynamic_views",
]
