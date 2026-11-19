# Lumbar Spine 2D Multimodal Multi-Task Learning

This repository is a modular PyTorch research scaffold for fusing three
level-matched 2D lumbar MRI views (sagittal T1, sagittal T2, axial T2) with
pre-imaging clinical context. A 2D U-Net supplies shared spatial features;
cross-attention fuses clinical tokens into the image bottleneck; independent
task heads predict segmentation, disc centroids, morphology, and axial zones.

> **Research software only.** This example is not clinically validated and must
> not be used to diagnose, triage, or guide treatment. It does not replace
> radiologist interpretation. Do not feed post-scan reports or image-derived
> labels to either context encoder.

## Package structure

```text
lumbar_spine_mtl_2d/
├── data/                              # Local images and labels.csv
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── lumbar_slice_dataset.py
│   ├── encoders/
│   │   ├── __init__.py
│   │   ├── base_context_encoder.py
│   │   ├── clinical_bert_encoder.py
│   │   └── tabular_csv_encoder.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── double_conv_2d.py
│   │   ├── unet_2d_base.py
│   │   ├── multimodal_backbone.py
│   │   └── mtl_model.py
│   └── tasks/
│       ├── __init__.py
│       ├── base_task.py
│       ├── segmentation_task.py
│       ├── localization_task.py
│       └── pathology_task.py
├── main.py
├── requirements.txt
└── README.md
```

Each class lives in its own module and is re-exported by the corresponding
package `__init__.py`. `MultimodalUNetBackbone` and `MultimodalMTLModel` take
their collaborators as constructor arguments, so encoders and tasks can be
replaced without editing the shared architecture.

## Setup and smoke run

Use Python 3.10–3.12 with the pinned dependencies in an isolated
environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

When `data/labels.csv` is absent, `main.py` uses one deterministic synthetic
sample to exercise model shapes, masked-loss behavior, optimizer wiring, and
JSON formatting. This fallback is for smoke testing only. Set
`allow_synthetic_fallback=False` in any real training or evaluation pipeline.
The demo performs a single step and is not a training recipe.

## Input manifest

Place the images and `labels.csv` under `data/`. The manifest is one sample per
level-matched three-view image set. Paths are relative to `data/` unless
absolute. Images may be grayscale PNG/JPEG, NumPy `.npy` arrays, or DICOM
`.ima`/`.dcm` slices. The DICOM reader uses `pydicom`. Images are intensity
normalized per slice and resized; mask images use nearest-neighbor resizing.

Required image columns:

| Column | Contents |
| --- | --- |
| `sagittal_t1` | Path to mid-sagittal T1 slice |
| `sagittal_t2` | Path to matching mid-sagittal T2 slice |
| `axial_t2` | Path to level-matched axial T2 slice |

Optional identifiers and **pre-imaging-only** inputs:

| Column | Contents |
| --- | --- |
| `patient_id` | De-identified grouping key |
| `referral_note` or `pre_imaging_note` | Note available before the scan |
| `age` | Numeric age |
| `symptom_duration_days` | Numeric duration |
| `sex` | `female`, `male`, or `other` |
| `symptom_radicular` | Boolean-like value: 1/0, true/false, yes/no |

The CSV may also include the following post-scan **targets**, which are never
copied into encoder context:

| Column | Contents |
| --- | --- |
| `segmentation_mask` | Path to integer class mask, values 0–12 |
| `coordinates_L1_L2` ... `coordinates_L5_S1` | JSON `[y,x]` or `{"y":...,"x":...}` normalized to `[0,1]` |
| `morphology_L1_L2` ... `morphology_L5_S1` | `Normal`, `Disc Bulge`, `Protrusion`, `Extrusion`, or `Sequestration` |
| `zone_L1_L2` ... `zone_L5_S1` | One or more semicolon-separated axial zones |

Supported zones are `Central`, `Left Subarticular`, `Right Subarticular`,
`Left Foraminal`, `Right Foraminal`, and `Extraforaminal`. Empty target values
are masked from their loss. A segmentation mask uses `0` for background,
`1–6` for vertebral bodies L1–S1, `7–11` for the five disc levels, and `12` for
thecal sac.

Keep all rows for one patient in a single train/validation/test partition.
Fit any data-dependent preprocessing using the training partition only.
This scaffold uses fixed numeric/categorical mappings and does not use a
post-scan outcome to construct context.

## Selecting context mode

The entry point has `CONTEXT_MODE` (default: `csv_labels`) and can be selected
without editing source:

```powershell
$env:CONTEXT_MODE = "csv_labels"
python main.py
```

```powershell
$env:CONTEXT_MODE = "clinical_bert"
python main.py
```

`csv_labels` sends only the fixed allowlisted fields (`age`,
`symptom_duration_days`, one-hot `sex`, and `symptom_radicular`) to
`TabularCSVEncoder`. Its feature names are validated; names associated with
diagnosis, pathology, image, report, masks, coordinates, zones, or labels are
rejected. Add a new field only after confirming it is available before
imaging, adding a fixed safe encoding in the dataset, and extending the
encoder's explicit allowlist.

`clinical_bert` sends only `referral_note` (or `pre_imaging_note`) to
`ClinicalBERTEncoder`; diagnostic reports and post-scan interpretation are not
valid note fields. The model `medicalai/ClinicalBERT` is loaded via
Transformers and may require an initial network download. For an offline
environment, cache model files and pass `local_files_only=True` to the
encoder in `main.py`.

Both encoders implement `BaseContextEncoder.forward(context_batch)` and return
`[B,SeqLen,embed_dim]`. The structured encoder returns one token
`[B,1,embed_dim]`; the text encoder returns projected token embeddings.

## Architecture and dependency injection

1. `LumbarSpine2DDataset` reads and stacks the three grayscale views into
   `[B,3,H,W]`; `targets` remain a separate mapping.
2. `UNet2DBase` returns a deep bottleneck and a full-resolution decoded map.
3. `MultimodalUNetBackbone` cross-attends bottleneck spatial tokens to context
   tokens and returns `unet_decoded_map`, `unet_bottleneck`, and
   `level_embeddings`.
4. `MultimodalMTLModel` registers any list of `BaseTask` implementations,
   routes the same shared features to each, and aggregates uncertainty-weighted
   losses for tasks with at least one valid label.

The segmentation head uses masked cross-entropy plus soft Dice. Localization
uses masked Smooth L1 for normalized `(y,x)` pairs. Pathology uses masked
cross-entropy (optionally focal-modulated) for morphology and masked
BCE-with-logits for multi-label zones. Each task learns a homoscedastic
uncertainty parameter; missing-label tasks do not contribute to the aggregate.

## Extending the project

### Add a context encoder

Create one module implementing `BaseContextEncoder`, ensure it accepts only
pre-imaging inputs, and return a tensor shaped `[B,SeqLen,embed_dim]`. Re-export
it in `src/encoders/__init__.py`, then instantiate and inject it into
`MultimodalUNetBackbone`. No task or U-Net code needs to change.

### Add a task

Create one module with a `BaseTask` subclass. Implement `forward()` using
`shared_features`, `compute_loss()` with correct missing-label masking, and
`has_valid_targets()`. Add the task to `src/tasks/__init__.py` and inject its
instance in `build_model()` in `main.py`. If the task requires new manifest
targets, add parsing in `LumbarSpine2DDataset` without adding those fields to
context construction.

## Safety and data handling

Clinical context is not a substitute for image evidence, and dataset
validation should confirm that notes and structured variables were recorded
before the index scan. Use de-identified data, control access to MRI and notes,
and verify all image-label alignment before training. Outputs are example
model predictions, not clinical findings.
