# UML diagrams by package

These package-scoped diagrams complement the [project-wide UML](../lumbar_spine_mtl_uml.svg)
and [end-to-end DFD](../lumbar_spine_mtl_dfd.md). Each SVG is a standalone,
scalable image and describes the corresponding Python folder in
`models/mtl_framework/`.

| Package/folder | UML diagram | Main contents |
|---|---|---|
| `models/` | [models.svg](models.svg) | Top-level Python namespace and framework package |
| `models/mtl_framework/` | [mtl_framework.svg](mtl_framework.svg) | Public exports, subpackages, and `run_pipeline.py` composition root |
| `models/mtl_framework/data/` | [data.svg](data.svg) | `StackedLumbarDataset` and its data contracts |
| `models/mtl_framework/encoders/` | [encoders.svg](encoders.svg) | Abstract context encoder and its ClinicalBERT/tabular implementations |
| `models/mtl_framework/architectures/` | [architectures.svg](architectures.svg) | U-Net blocks, multimodal backbone, and MTL model injection |
| `models/mtl_framework/tasks/` | [tasks.svg](tasks.svg) | Abstract task contract and segmentation/localization/pathology heads |

Diagrams reflect the current implementation, not a claim that the absent
`process/` DICOM preparation package is available in this checkout.
