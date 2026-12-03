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

See the end-to-end [Data Flow Diagram](docs/lumbar_spine_mtl_dfd.md) for the
local DICOM preparation stages, PHI/label boundaries, MTL data flow, and
current checkout limitations. Package-by-package UML images are indexed in
[docs/uml/README.md](docs/uml/README.md).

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
├── process/
│   ├── __init__.py
│   ├── dcm.py
│   ├── extract.py
│   ├── inventory.py
│   ├── patterns.py
│   ├── png.py
│   ├── records.py
│   ├── results.py
│   └── walk.py
├── main.py
├── requirements.txt
└── README.md
```

Each class lives in its own module and is re-exported by the corresponding
package `__init__.py`. `MultimodalUNetBackbone` and `MultimodalMTLModel` take
their collaborators as constructor arguments, so encoders and tasks can be
replaced without editing the shared architecture.

## Setup and training

Use the project Python version and locked dependencies in an isolated
environment. The primary dynamic sagittal/axial models use the MONAI 1.6.2
2D U-Net implementation:

```powershell
uv sync
uv run python train_dynamic.py `
  --images-csv data/images.csv `
  --labels-csv data/pathology_labels.csv `
  --image-root data/prepared/mri `
  --output checkpoints/lumbar_pathology.pt
```

`requirements.txt` also pins MONAI 1.6.2 for pip-based installations. The
dynamic model uses separate MONAI U-Nets for sagittal and axial inputs and
globally pools each image's feature map before view-level pathology prediction.
The MONAI model architecture is checkpointed as `monai-1.6.2`; checkpoints
created with the earlier custom U-Net are incompatible and must be retrained.

`main.py` requires a real `data/labels.csv` manifest and fails explicitly if
it is absent or empty. It creates reproducible patient-disjoint 70/15/15
train/eval/test sets, evaluates loss after training and on the held-out test
set, and requires at least three distinct patients. This one-epoch example is
not a validated training recipe.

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

## Dynamic sagittal/axial pathology workflow

For variable production inputs, use `DynamicLumbarSpineDataset` and
`DynamicViewPathologyModel`. This workflow accepts any number of sagittal and
axial images per patient/disc level, including only one available view. It
routes views using the manifest's `view` field or series metadata
(`canonical_series`, `series_source`, or `series_description`); for DICOM
files it can fall back to `ImageOrientationPatient`. Sagittal and axial
images use separate encoders and pathology heads, and available view logits
are combined for the final prediction.

Use two relative-path CSVs instead of a fixed three-image row.
`data/images.csv` has one row per image attached to a patient/disc case:

```csv
patient_id,disc_level,image_path,view
0001,L3-L4,prepared/T1_TSE_SAG/0001_mid.png,sagittal
0001,L3-L4,prepared/T1_TSE_TRA/0001_D3.png,axial
0001,L3-L4,prepared/T2_TSE_TRA/0001_D3.png,axial
0001,L4-L5,prepared/T1_TSE_SAG/0001_mid.png,sagittal
0001,L4-L5,prepared/T1_TSE_TRA/0001_D4.png,axial
```

`data/pathology_labels.csv` has one row per patient and disc level:

```csv
patient_id,disc_level,lumbar_spinal_stenosis,disc_bulge,herniation
0001,L3-L4,yes,no,yes
0001,L4-L5,no,yes,no
```

Each label is binary (`yes`/`no`, `1`/`0`, or blank when unknown) and is
predicted independently per disc level. Keep targets out of the image
manifest. For an image representing one level, set `disc_level` or `disc_id`.
A sagittal image may omit its level; it is then attached to every level found
for that patient in the image/label manifests. Axial images must identify their
disc level. DICOM exports with `patient_id`, `disc_id` (`D1`–`D5`),
`canonical_series`, and `filename` can be used as the image manifest; `D1`–`D5`
map to `L1-L2` through `L5-S1`, and the default image root is the manifest
directory.

Train with patient-disjoint splits (image dimensions should be divisible by 16
for the MONAI U-Net downsampling path):

```powershell
python train_dynamic.py `
  --images-csv data/images.csv `
  --labels-csv data/pathology_labels.csv `
  --image-root data/prepared/mri `
  --output checkpoints/lumbar_pathology.pt
```

If the image manifest points to source `.ima`/`.dcm` files instead of exported
PNGs, set `--image-root data/mri`. The loader also resolves matching exported
PNGs under `<image-root>/<canonical_series>/` when the source path is not found.

Run inference on one new patient after training has created the checkpoint:

```powershell
python predict_mri.py `
  --input data/mri/0001 `
  --slice-numbers-csv "data/Slices Numbers.csv" `
  --checkpoint checkpoints/lumbar_pathology.pt `
  --output data/predictions/0001.json
```

`--input` must be a patient folder containing the sequence subfolders, or an
exported series directory tree with patient-prefixed filenames. Raw axial DICOM
series require the headerless slice-index CSV; already exported axial PNGs
named `<PATIENT>_D3.png` through `<PATIENT>_D5.png` do not. Scores are written
per supported level with the views used and are not calibrated diagnoses.
Inference requires a checkpoint trained with `train_dynamic.py`; an untrained
or synthetic checkpoint is not a valid predictor.

At inference, build a batch with `collate_dynamic_views`, call the model with
`views` and `view_masks`, then apply sigmoid to `logits` for the three
pathology probabilities. Training requires labeled cases from at least three
distinct patients. The current MRI files do not provide stenosis/bulge/
herniation labels; supply independently reviewed labels before training.
Predictions are research outputs, not clinical diagnoses.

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

## Repository DICOM export, volume stacking, and MTL workflow

### Checkout status and safe execution

Run commands from the repository root (`.`). The requested relative paths are:

```text
data/DICOM/
data/prepared/case-06/
data/labels.csv
data/prepared/stack/
```

In the checkout examined for this implementation, `process/`,
`models/components/patient_volume_dataset.py`, `data/DICOM/`,
`data/labels.csv`, and both prepared-output paths are absent. Therefore no
`process.preview`, DICOM export, or volume stacking was run, and no export
directory was created. The runner below checks this before doing work. Obtain
the repository revision/data that includes the actual `process` package and
the required inputs before running export or training. Do not copy
PHI-containing manifests or images into Git.

`data/` is already ignored by `.gitignore`; model checkpoints under
`checkpoints/` are ignored as well. Manifest CSVs can contain source paths,
patient identifiers, dates, and DICOM metadata that constitute PHI. Store
manifests, DICOM/PNG files, volume tensors, labels, and checkpoints in
access-controlled storage and do not publish them.

### Five preparation stages

1. **Validate paths, then preview first.** From the root, run:

   ```powershell
   py -3 -m unused.models.mtl_framework.run_pipeline --stage preview
   ```

   This checks the configured relative paths and then calls the repository's
   `process.preview` API on `Path("data/DICOM")`. The source root matters:
   patient IDs are taken from the first numeric path component *relative to
   that root* and numeric IDs are zero-padded to four digits. Passing the
   repository root instead of `data/DICOM` can change which component is
   interpreted as the patient ID. Preview results should report accepted and
   rejected DICOMs, detected patient IDs, and missing expected series
   (`T1_TSE_SAG`, `T1_TSE_TRA`, `T2_TSE_SAG`, `T2_TSE_TRA`). The process
   package is available in this checkout and scans `.dcm` and `.ima` files.
   The documented `data/DICOM` source is not present here; the sample MRI
   folders are under `data/mri`. To inventory each sample's actual series
   folders, run `write_series_inventory(Path("data/mri"))`; it writes
   `data/mri/sample_series_folders.csv`. To export only the mapped D3/D4/D5
   slices from the transverse T1 and T2 series, pass the slice-index CSV:

   ```python
   from pathlib import Path
   from process import extract

   extract(
       Path("data/mri"),
       Path("data/prepared/mri"),
       slice_numbers_csv=Path("data/Slices Numbers.csv"),
   )
   ```

   The headerless slice CSV has columns `sample_id,D3_index,D4_index,D5_index`.
   The transverse outputs are named like `0001_D3.png`. Each sagittal series
   selects one slice from each of three equal regions and names them
   `0001_SL.png`, `0001_SC.png`, and `0001_SR.png`; for 15 slices this selects
   slices 3, 8, and 13 in sorted source order. The manifests include the
   corresponding `disc_id`.
   Relative input and output paths remain relative in the extraction result and
   manifest; source paths are relative to the MRI root.

2. **Export grouped DICOM PNGs.** After verifying preview and confirming
   `data/prepared/case-06/` does not already exist:

   ```powershell
   py -3 -m unused.models.mtl_framework.run_pipeline --stage export
   ```

   The runner invokes the repository `process.extract` with
   `mode="dicom_png"` and `group_by_series=True`. The existing extractor owns
   its file filtering, metadata handling, and export format; this project
   does not introduce a replacement exporter.

3. **Inspect exports and manifests.** The expected tree is:

   ```text
   data/prepared/case-06/
     T1_TSE_SAG/
       0006_SL.png
       0006_SC.png
       0006_SR.png
       manifest.csv
     T1_TSE_TRA/
       ...
     T2_TSE_SAG/
       ...
     T2_TSE_TRA/
       ...
     manifest.csv
   ```

   Grouped extraction writes a series `manifest.csv` and a combined root
   manifest. Per the repository contract, manifests carry source paths,
   series and patient identifiers, DICOM metadata, geometry, and intensity
   statistics. Treat those fields as PHI and protect them accordingly.

4. **Stack each series independently.** Verify `data/labels.csv` has exactly
   one row per patient and a `patient_id` column, and confirm each series
   export has its own manifest. Then run:

   ```powershell
   py -3 -m unused.models.mtl_framework.run_pipeline --stage stack --stack-method stack --image-size 224
   ```

   The runner invokes `process.stack_patient_volumes` separately for each
   recognized series, passing that series' manifest, `data/labels.csv`, and
   its own output directory. For example:

   ```text
   input:  data/prepared/case-06/T1_TSE_SAG/manifest.csv
   labels: data/labels.csv
   output: data/prepared/stack/T1_TSE_SAG/
   ```

   The expected output is one
   `data/prepared/stack/<SERIES>/<PATIENT_ID>/volume.pt` per exported patient,
   plus a downstream `labels.csv` with relative `volume_path` entries.
   `method="stack"` with `image_size=224` resizes each PNG to `224x224` and
   stacks slices into a depth-first `[D,224,224]` tensor. The other supported
   repository methods `mean`, `median`, and `max` aggregate slices into a
   `[224,224]` image; they discard the slice dimension. The MTL dataset accepts
   a single image as depth one, but that is not equivalent to a full slice
   stack.

5. **Run preparation and training in order.** After checking outputs and
   labels, a convenience command is:

   ```powershell
   py -3 -m unused.models.mtl_framework.run_pipeline --stage all --stack-method stack --image-size 224 --context-mode csv_labels --epochs 1 --batch-size 1
   ```

   The runner previews before exporting, exports before stacking, then starts
   training. Training creates deterministic patient-disjoint train/eval/test
   splits (default 70/15/15), evaluates validation loss each epoch, and
   evaluates test loss once at the end. Adjust with `--train-fraction`,
   `--eval-fraction`, and `--test-fraction`; fractions must be positive and sum
   to one. At least three unique patients are required. The dataset enforces
   one row per patient, and the checkpoint records split sizes and seed (not
   patient identifiers). The runner
   aborts on missing inputs, unsupported repository API signatures, absent
   manifests, missing volumes, non-finite loss, and conflicting outputs; it
   does not silently skip failed series. Existing output paths are refused by
   default. Only pass `--confirm-overwrite` after explicitly reviewing and
   authorizing writes to those paths.

   For an individual process API call in a Python script, use the repository
   functions rather than `python -m process.data`:

   ```python
   from pathlib import Path
   from process import preview, extract, stack_patient_volumes

   source = Path("data/DICOM")
   exported = Path("data/prepared/case-06")
   labels = Path("data/labels.csv")
   preview(source_root=source)
   extract(source_root=source, output_root=exported,
           mode="dicom_png", group_by_series=True)
   stack_patient_volumes(
       manifest_csv=exported / "T1_TSE_SAG" / "manifest.csv",
       labels_csv=labels,
       output_root=Path("data/prepared/stack/T1_TSE_SAG"),
       method="stack",
       image_size=224,
   )
   ```

   Verify these keyword names against the installed checkout's function
   signatures before running this example. The provided CLI inspects function
   signatures and maps known parameter names; unsupported required parameters
   produce an explicit error before calling that API. The root README may
   reference `python -m process.data`, but this checkout has no
   `process/data.py`; use the actual APIs `process.preview`,
   `process.extract`, and `process.stack_patient_volumes`.

### Mandatory technical limitations

1. PNG export applies independent per-slice min-max normalization. It is **not
   a lossless intensity export**.
2. PNG stacking does **not preserve DICOM spatial orientation or perform
   spatial registration**. The resulting `volume.pt` files are **not
   automatically co-registered multimodal MRI volumes**. This MTL scaffold
   selects each input series' center slice independently; do not interpret
   those channels as anatomically aligned without a separately validated
   registration and slice-matching workflow.
3. If labels are generated with `process.build_labels`, an upstream feature
   CSV is required. Never fabricate clinical features or infer diagnoses from
   images; this repository does not supply clinical feature extraction.
4. Although a root README may reference `python -m process.data`, this checkout
   has no `process/data.py`. Use the actual Python APIs
   `process.preview`, `process.extract`, and `process.stack_patient_volumes`.

### MTL framework, data contract, and injection

The archived package lives under `unused/models/mtl_framework/` and is
available only for reference; the active dynamic workflow is under `src/`.
`StackedLumbarDataset` reads
the three center slices from
`data/prepared/stack/{T1_TSE_SAG,T2_TSE_SAG,T2_TSE_TRA}/<PATIENT_ID>/volume.pt`,
resizes them to `224x224`, and returns an image tensor `[3,224,224]`
(batched `[B,3,224,224]`). This is explicitly a center-slice baseline, not a
registered 3D multimodal model. `UNet2DBase` returns bottleneck features and a
full-resolution decoded map `[B,base_channels,224,224]`.

`data/labels.csv` must contain one unique row per `patient_id`. For
`csv_labels` mode, include at least one of the allowlisted pre-imaging fields
`age`, `symptom_duration_days`, `sex`, or `symptom_radicular`. Only fields
actually present are encoded; missing features are not fabricated. The
encoder reads only these allowlisted fields; morphology labels, masks,
coordinates, zones, diagnosis, and image-derived fields remain targets and
are not passed into the context encoder. `clinical_bert` mode instead
requires `referral_note` or `pre_imaging_note`; post-scan radiology
impressions are prohibited.

Optional target columns are `segmentation_mask`,
`coordinates_L1_L2` through `coordinates_L5_S1` (JSON normalized `(y,x)`),
`detection_L1_L2` through `detection_L5_S1`,
`morphology_L1_L2` through `morphology_L5_S1`, and `zone_L1_L2` through
`zone_L5_S1`. Morphology classes are Normal, Bulge, Protrusion, Extrusion, and
Sequestration. A generic `herniation` morphology label supervises binary
detection only; more specific morphology targets must be present to supervise
subtype classification. Explicit detection columns override detection derived
from an available morphology annotation. These are supplied labels, not
image-derived diagnoses. Zone labels
are semicolon-delimited selections from Central, Left/Right Subarticular,
Left/Right Foraminal, and Extraforaminal. Missing labels are masked. Binary
detection supervision is derived only from a provided morphology annotation.

`MultimodalUNetBackbone` receives instantiated `UNet2DBase` and
`BaseContextEncoder` objects. `MultimodalMTLModel` receives a list of
instantiated `BaseTask` objects, registers them in `nn.ModuleDict`, routes
shared features, and aggregates uncertainty-weighted losses for supervised
tasks. Segmentation uses masked cross-entropy plus Dice; location uses masked
Smooth L1; pathology combines masked binary detection, morphology
cross-entropy, and axial-zone BCE-with-logits.

ClinicalBERT loading defaults to `local_files_only=True`; cache its weights
before running. The split is patient-disjoint and reproducible, but it is not
stratified and the runner does not report task-specific metrics beyond loss.
Inspect split sizes and class balance before interpreting results. Model
outputs and checkpoints require research governance and are not appropriate
for clinical decision making.
