# %% [markdown]
# # Lumbar MRI Multi-Task Pipeline
#
# **Research use only.** No clinical decision support. Do not commit generated
# files — they contain patient identifiers and radiology labels.
#
# ## What this notebook produces
#
# | Artifact | Purpose |
# |---|---|
# | `data/valid_samples_manifest.csv` | Whitelist of (patient, series) folders under `data/mri/` |
# | `data/prepared/mri/manifest.csv`   | One row per exported PNG, all paths relative |
# | `data/mask_manifest.csv`           | Axial masks from `Ground_Truth_Label/...` |
# | `data/missing_sag_masks.csv`       | Coverage report for sagittal class masks |
# | `data/studies.json`                | One self-describing object per patient; training input |
# | `best_lumbar_mtl.pt`               | Best checkpoint (state_dict only) |
#
# ## Portability contract
#
# Every path written to disk is a POSIX string relative to a documented anchor:
#
# | File | Field | Anchor |
# |---|---|---|
# | `valid_samples_manifest.csv` | *(none)* | — |
# | `manifest.csv` | `dicom_root` | project root (CWD) |
# | `manifest.csv` | `source` | `dicom_root` |
# | `manifest.csv` | `filename` | `EXTRACTION_ROOT/<canonical_series>/` |
# | `mask_manifest.csv` | `mask_path` | `AX_MASK_ROOT` |
# | `studies.json` | `sag_img`, `sag_imgs[*]`, `ax_by_level.*.img` | `EXTRACTION_ROOT` |
# | `studies.json` | `ax_by_level.*.mask` | `AX_MASK_ROOT` |
# | `studies.json` | `sag_masks_by_seq.*.*` | `SAG_MASK_ROOT` |
#
# Move the project anywhere, run from its root, and everything resolves.
#
# ## Inputs required
#
# - `data/mri/<patient_id>/<series_name>/` — raw DICOMs
# - `data/data_labels/labels.csv` — reviewed labels (`Patient ID, Spinal_Level, Herniation, Bulge, LSS`)
# - `data/data_labels/SlicesNumbers.csv` — headerless `sample_id, D3, D4, D5`
#
# ## Inputs optional (empty → nulls in studies.json)
#
# - `Ground_Truth_Label/05_Final_Ground_Truth_Data/Label_Images/L1_<pid>_D<n>.png` — axial masks
# - `Multi-Disorder Annotations .../labeled_images/<class>/Sagittal_<pid>_<T1|T2>_mask.png` — sagittal masks

# %% [markdown]
# ## 1. Configuration & imports

# %%
import csv
import json
import random
import re
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from monai.losses import DiceCELoss
from monai.metrics import ROCAUCMetric
from monai.networks.nets import SegResNet
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    RandFlipd,
    RandRotated,
    Resized,
    ScaleIntensityd,
    ToTensord,
)

# ---------- Paths (all relative to notebook CWD == project root) ----------
ROOT_PATH = Path.cwd()

# Required inputs
MRI_ROOT          = ROOT_PATH / "data" / "mri"
SLICE_MAP_CSV     = ROOT_PATH / "data" / "data_labels" / "SlicesNumbers.csv"
SOURCE_LABELS_CSV = ROOT_PATH / "data" / "data_labels" / "labels.csv"

# Pipeline intermediates
VALID_SAMPLES_CSV   = ROOT_PATH / "data" / "valid_samples_manifest.csv"
EXTRACTION_ROOT     = ROOT_PATH / "data" / "prepared" / "mri"
EXTRACTION_MANIFEST = EXTRACTION_ROOT / "manifest.csv"
MASK_MANIFEST_CSV   = ROOT_PATH / "data" / "mask_manifest.csv"
SAG_MISSING_CSV     = ROOT_PATH / "data" / "missing_sag_masks.csv"
STUDIES_JSON        = ROOT_PATH / "data" / "studies.json"
CHECKPOINT_PATH     = ROOT_PATH / "best_lumbar_mtl.pt"

# Optional mask sources
AX_MASK_ROOT = (
    ROOT_PATH / "Ground_Truth_Label" / "05_Final_Ground_Truth_Data" / "Label_Images"
)
# Note: Windows zips often double-nest the same folder name.
SAG_MASK_ROOT = (
    ROOT_PATH
    / "Multi-Disorder Annotations for Lumbar Spine Mid-Sagittal Images"
    / "Multi-Disorder Annotations for Lumbar Spine Mid-Sagittal Images"
    / "labeled_images"
)

# ---------- Hyperparameters & constants ----------
SEED         = 42
IMAGE_SIZE   = (256, 256)
BATCH_SIZE   = 8
NUM_EPOCHS   = 25
LR           = 1e-4
WEIGHT_DECAY = 1e-4
SEG_WEIGHT   = 0.4  # Auxiliary segmentation loss weight (0.0 disables mask loss)
LEVELS       = ["D3", "D4", "D5"]
DISORDERS    = ["Herniation", "Bulge", "LSS"]


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


seed_everything(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {DEVICE}")

# %% [markdown]
# ## 2. Manifest generation & DICOM-to-PNG extraction
#
# Scans `data/mri/`, standardizes series folder names (`SAG_T1`, `SAG_T2`, `AX_T2`),
# exports middle/mapped slices as normalized 8-bit PNGs, and builds `studies.json`.

# %%
def canonical_series_name(raw_name: str) -> str | None:
    """Maps vendor-specific DICOM series folder names to canonical keys."""
    name = raw_name.upper()
    if "SAG" in name and "T1" in name:
        return "SAG_T1"
    if "SAG" in name and "T2" in name:
        return "SAG_T2"
    if ("AX" in name or "TRA" in name) and "T2" in name:
        return "AX_T2"
    return None


def export_dicom_series(dicom_dir: Path, out_dir: Path) -> list[str]:
    """Converts sorted DICOM slices in `dicom_dir` to PNGs in `out_dir`."""
    try:
        import pydicom
    except ImportError as exc:
        raise ImportError("Install pydicom (`pip install pydicom`) to extract DICOMs.") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    dcm_files = sorted([p for p in dicom_dir.iterdir() if p.is_file()])
    slices = []
    for f in dcm_files:
        try:
            ds = pydicom.dcmread(str(f), force=True)
            if hasattr(ds, "pixel_array"):
                inst_num = int(getattr(ds, "InstanceNumber", len(slices)))
                slices.append((inst_num, f, ds))
        except Exception:
            continue

    slices.sort(key=lambda item: item[0])
    exported = []
    for idx, (_, _, ds) in enumerate(slices):
        arr = ds.pixel_array.astype(np.float32)
        p1, p99 = np.percentile(arr, (1, 99))
        arr = np.clip((arr - p1) / max(p99 - p1, 1e-5), 0.0, 1.0)
        png_name = f"slice_{idx:03d}.png"
        Image.fromarray((arr * 255).astype(np.uint8)).save(out_dir / png_name)
        exported.append(png_name)
    return exported


def build_manifests_and_studies() -> list[dict]:
    """Builds all intermediate CSVs and returns the unified `studies.json` payload."""
    if not MRI_ROOT.exists():
        if STUDIES_JSON.exists():
            print(f"MRI_ROOT not found; loading cached {STUDIES_JSON}")
            return json.loads(STUDIES_JSON.read_text(encoding="utf-8"))
        raise FileNotFoundError(f"Missing required directory: {MRI_ROOT}")

    EXTRACTION_ROOT.mkdir(parents=True, exist_ok=True)

    # 1. Scan valid (patient, series) folders
    valid_rows = []
    manifest_rows = []
    patient_series_files: dict[str, dict[str, list[str]]] = {}

    for patient_dir in sorted(p for p in MRI_ROOT.iterdir() if p.is_dir()):
        pid = patient_dir.name
        patient_series_files[pid] = {}
        for series_dir in sorted(s for s in patient_dir.iterdir() if s.is_dir()):
            canon = canonical_series_name(series_dir.name)
            if canon is None:
                continue
            valid_rows.append(
                {"patient_id": pid, "raw_series": series_dir.name, "canonical_series": canon}
            )
            out_series_dir = EXTRACTION_ROOT / canon / pid
            pngs = export_dicom_series(series_dir, out_series_dir)
            patient_series_files[pid][canon] = pngs
            for png in pngs:
                manifest_rows.append(
                    {
                        "patient_id": pid,
                        "canonical_series": canon,
                        "dicom_root": MRI_ROOT.relative_to(ROOT_PATH).as_posix(),
                        "source": series_dir.relative_to(MRI_ROOT).as_posix(),
                        "filename": f"{pid}/{png}",
                    }
                )

    pl.DataFrame(
        valid_rows if valid_rows else {"patient_id": [], "raw_series": [], "canonical_series": []}
    ).write_csv(VALID_SAMPLES_CSV)
    pl.DataFrame(
        manifest_rows
        if manifest_rows
        else {"patient_id": [], "canonical_series": [], "dicom_root": [], "source": [], "filename": []}
    ).write_csv(EXTRACTION_MANIFEST)

    # 2. Index optional axial masks: L1_<pid>_D<n>.png
    ax_mask_map: dict[tuple[str, str], str] = {}
    mask_manifest_rows = []
    if AX_MASK_ROOT.exists():
        pattern = re.compile(r"^L1_(.+)_(D[345])\.png$", re.IGNORECASE)
        for p in sorted(AX_MASK_ROOT.glob("*.png")):
            m = pattern.match(p.name)
            if m:
                pid, lvl = m.group(1), m.group(2).upper()
                rel = p.relative_to(AX_MASK_ROOT).as_posix()
                ax_mask_map[(pid, lvl)] = rel
                mask_manifest_rows.append({"patient_id": pid, "level": lvl, "mask_path": rel})

    pl.DataFrame(
        mask_manifest_rows if mask_manifest_rows else {"patient_id": [], "level": [], "mask_path": []}
    ).write_csv(MASK_MANIFEST_CSV)

    # 3. Index optional sagittal masks: labeled_images/<class>/Sagittal_<pid>_<T1|T2>_mask.png
    sag_mask_map: dict[str, dict[str, dict[str, str]]] = {}
    if SAG_MASK_ROOT.exists():
        sag_pat = re.compile(r"^Sagittal_(.+)_(T1|T2)_mask\.png$", re.IGNORECASE)
        for cls_dir in sorted(d for d in SAG_MASK_ROOT.iterdir() if d.is_dir()):
            cls_name = cls_dir.name
            for p in sorted(cls_dir.glob("*.png")):
                m = sag_pat.match(p.name)
                if m:
                    pid, seq = m.group(1), m.group(2).upper()
                    sag_mask_map.setdefault(pid, {}).setdefault(seq, {})[cls_name] = (
                        p.relative_to(SAG_MASK_ROOT).as_posix()
                    )

    # 4. Load slice mapping (headerless: sample_id, D3, D4, D5)
    slice_map: dict[str, dict[str, int]] = {}
    with SLICE_MAP_CSV.open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or len(row) < 4:
                continue
            sid = row[0].strip()
            try:
                slice_map[sid] = {"D3": int(row[1]), "D4": int(row[2]), "D5": int(row[3])}
            except ValueError:
                continue  # Skip header if accidentally present

    # 5. Load clinical labels (Patient ID, Spinal_Level, Herniation, Bulge, LSS)
    labels_df = pl.read_csv(SOURCE_LABELS_CSV)
    labels_by_pid: dict[str, dict[str, dict[str, int]]] = {}
    for row in labels_df.iter_rows(named=True):
        pid = str(row["Patient ID"]).strip()
        lvl = str(row["Spinal_Level"]).strip().upper()
        if lvl not in LEVELS:
            continue
        labels_by_pid.setdefault(pid, {})[lvl] = {
            d: int(row[d]) for d in DISORDERS if row[d] is not None
        }

    # 6. Assemble self-describing studies.json
    studies = []
    missing_sag_rows = []
    for pid, lvl_labels in sorted(labels_by_pid.items()):
        series_dict = patient_series_files.get(pid, {})
        sag_t2_files = series_dict.get("SAG_T2", [])
        sag_t1_files = series_dict.get("SAG_T1", [])
        ax_t2_files  = series_dict.get("AX_T2", [])

        # Select mid-sagittal slice
        sag_t2_mid = f"SAG_T2/{pid}/{sag_t2_files[len(sag_t2_files) // 2]}" if sag_t2_files else None
        sag_t1_mid = f"SAG_T1/{pid}/{sag_t1_files[len(sag_t1_files) // 2]}" if sag_t1_files else None
        sag_imgs = [p for p in (sag_t2_mid, sag_t1_mid) if p is not None]

        if not sag_imgs or not ax_t2_files:
            continue

        pid_slices = slice_map.get(pid, {})
        ax_by_level = {}
        for lvl in LEVELS:
            s_idx = pid_slices.get(lvl)
            if s_idx is not None and 0 <= s_idx - 1 < len(ax_t2_files):
                ax_rel = f"AX_T2/{pid}/{ax_t2_files[s_idx - 1]}"
            else:
                ax_rel = None
            ax_by_level[lvl] = {
                "img": ax_rel,
                "mask": ax_mask_map.get((pid, lvl)),
                "labels": lvl_labels.get(lvl, {d: 0 for d in DISORDERS}),
            }

        pid_sag_masks = sag_mask_map.get(pid, {})
        if not pid_sag_masks:
            missing_sag_rows.append({"patient_id": pid, "missing_sequences": "T1,T2"})

        studies.append(
            {
                "patient_id": pid,
                "sag_img": sag_t2_mid or sag_t1_mid,
                "sag_imgs": sag_imgs,
                "sag_masks_by_seq": pid_sag_masks,
                "ax_by_level": ax_by_level,
            }
        )

    pl.DataFrame(
        missing_sag_rows if missing_sag_rows else {"patient_id": [], "missing_sequences": []}
    ).write_csv(SAG_MISSING_CSV)
    STUDIES_JSON.write_text(json.dumps(studies, indent=2), encoding="utf-8")
    print(f"Wrote {len(studies)} patient studies to {STUDIES_JSON}")
    return studies


studies_data = build_manifests_and_studies()

# %% [markdown]
# ## 3. Multi-view PyTorch Dataset & MONAI transforms
#
# Each training sample represents **one `(patient, spinal_level)` pair**, pairing:
# 1. **Mid-Sagittal MRI view** (global spine context)
# 2. **Level-Specific Axial MRI view** (`D3`, `D4`, or `D5` local disc/canal view)
# 3. **Optional Axial Segmentation Mask** (used as an auxiliary target during training only)
# 4. **Multi-label Disorder Targets** (`[Herniation, Bulge, LSS]`)

# %%
def load_grayscale_png(path: Path, is_mask: bool = False) -> np.ndarray:
    """Loads a PNG as a float32 array of shape (H, W)."""
    img = Image.open(path).convert("L")
    arr = np.array(img, dtype=np.float32)
    if is_mask:
        return (arr > 127.5).astype(np.float32)
    return arr / 255.0


class LumbarLevelDataset(Dataset):
    def __init__(self, studies: list[dict], is_train: bool = True):
        self.samples = []
        for study in studies:
            sag_rel = study.get("sag_img")
            if not sag_rel:
                continue
            for lvl in LEVELS:
                lvl_data = study["ax_by_level"].get(lvl, {})
                ax_rel = lvl_data.get("img")
                if not ax_rel:
                    continue
                self.samples.append(
                    {
                        "patient_id": study["patient_id"],
                        "level": lvl,
                        "sag_path": EXTRACTION_ROOT / sag_rel,
                        "ax_path": EXTRACTION_ROOT / ax_rel,
                        "ax_mask_path": (AX_MASK_ROOT / lvl_data["mask"]) if lvl_data.get("mask") else None,
                        "labels": [float(lvl_data["labels"].get(d, 0)) for d in DISORDERS],
                    }
                )

        # Joint spatial transforms keep axial image and axial mask strictly aligned
        if is_train:
            self.transforms = Compose(
                [
                    EnsureChannelFirstd(keys=["sag", "ax", "ax_mask"], channel_dim="no_channel"),
                    Resized(
                        keys=["sag", "ax", "ax_mask"],
                        spatial_size=IMAGE_SIZE,
                        mode=("bilinear", "bilinear", "nearest"),
                    ),
                    RandFlipd(keys=["sag", "ax", "ax_mask"], prob=0.5, spatial_axis=1),
                    RandRotated(
                        keys=["sag", "ax", "ax_mask"],
                        range_x=0.15,
                        prob=0.5,
                        mode=("bilinear", "bilinear", "nearest"),
                    ),
                    ScaleIntensityd(keys=["sag", "ax"]),
                    ToTensord(keys=["sag", "ax", "ax_mask"]),
                ]
            )
        else:
            self.transforms = Compose(
                [
                    EnsureChannelFirstd(keys=["sag", "ax", "ax_mask"], channel_dim="no_channel"),
                    Resized(
                        keys=["sag", "ax", "ax_mask"],
                        spatial_size=IMAGE_SIZE,
                        mode=("bilinear", "bilinear", "nearest"),
                    ),
                    ScaleIntensityd(keys=["sag", "ax"]),
                    ToTensord(keys=["sag", "ax", "ax_mask"]),
                ]
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        item = self.samples[idx]
        sag_arr = load_grayscale_png(item["sag_path"], is_mask=False)
        ax_arr  = load_grayscale_png(item["ax_path"], is_mask=False)

        has_mask = item["ax_mask_path"] is not None and item["ax_mask_path"].exists()
        if has_mask:
            mask_arr = load_grayscale_png(item["ax_mask_path"], is_mask=True)
        else:
            mask_arr = np.zeros_like(ax_arr, dtype=np.float32)

        transformed = self.transforms({"sag": sag_arr, "ax": ax_arr, "ax_mask": mask_arr})

        return {
            "sag": transformed["sag"],
            "ax": transformed["ax"],
            "ax_mask": transformed["ax_mask"],
            "has_mask": torch.tensor(has_mask, dtype=torch.bool),
            "labels": torch.tensor(item["labels"], dtype=torch.float32),
            "level_idx": torch.tensor(LEVELS.index(item["level"]), dtype=torch.long),
        }


# Patient-level train/validation split (prevents data leakage across spinal levels)
patient_ids = sorted({s["patient_id"] for s in studies_data})
random.shuffle(patient_ids)
split_idx  = max(1, int(0.8 * len(patient_ids)))
train_pids = set(patient_ids[:split_idx])
val_pids   = set(patient_ids[split_idx:])

train_studies = [s for s in studies_data if s["patient_id"] in train_pids]
val_studies   = [s for s in studies_data if s["patient_id"] in val_pids]

train_ds = LumbarLevelDataset(train_studies, is_train=True)
val_ds   = LumbarLevelDataset(val_studies, is_train=False)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
print(
    f"Train samples: {len(train_ds)} ({len(train_pids)} patients) | "
    f"Val samples: {len(val_ds)} ({len(val_pids)} patients)"
)

# %% [markdown]
# ## 4. Multi-View + Auxiliary Segmentation Architecture
#
# - **Shared Encoder (`SegResNet`)**: Extracts 256-dim bottleneck features from both the
#   Sagittal and Axial views.
# - **Auxiliary Decoder (Training only)**: Reconstructs the axial segmentation mask when
#   ground-truth masks are present (`has_mask == True`), guiding encoder attention without
#   requiring masks at inference time.
# - **Multi-Label Classification Head**: Fuses Sagittal features, Axial features, and a
#   learned Spinal Level embedding (`D3`/`D4`/`D5`) to predict `[Herniation, Bulge, LSS]`.

# %%
class LumbarMultiTaskNet(nn.Module):
    def __init__(self, num_disorders: int = len(DISORDERS), num_levels: int = len(LEVELS)):
        super().__init__()
        self.backbone = SegResNet(
            spatial_dims=2,
            init_filters=32,
            in_channels=1,
            out_channels=1,
            blocks_down=[1, 2, 2, 4],
            blocks_up=[1, 1, 1],
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.level_emb = nn.Embedding(num_levels, 32)

        # 256 (Sagittal) + 256 (Axial) + 32 (Level Embedding) = 544 features
        self.classifier = nn.Sequential(
            nn.Linear(256 * 2 + 32, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_disorders),
        )

    def _encode_view(self, x: torch.Tensor, run_decoder: bool = False):
        x = self.backbone.convInit(x)
        if self.backbone.dropout_prob is not None:
            x = self.backbone.dropout(x)

        down_x = []
        for down in self.backbone.down_layers:
            x = down(x)
            down_x.append(x)

        bottleneck = x
        mask_logits = None
        if run_decoder:
            up_x = bottleneck
            for up, upl in zip(self.backbone.up_samples, self.backbone.up_layers):
                up_x = up(up_x) + down_x.pop(-2)
                up_x = upl(up_x)
            mask_logits = self.backbone.conv_final(up_x)

        pooled = self.pool(bottleneck).flatten(1)
        return pooled, mask_logits

    def forward(self, sag: torch.Tensor, ax: torch.Tensor, level_idx: torch.Tensor):
        sag_feat, _ = self._encode_view(sag, run_decoder=False)
        ax_feat, ax_mask_logits = self._encode_view(ax, run_decoder=self.training)
        lvl_feat = self.level_emb(level_idx)

        fused = torch.cat([sag_feat, ax_feat, lvl_feat], dim=1)
        disorder_logits = self.classifier(fused)

        if self.training:
            return disorder_logits, ax_mask_logits
        return disorder_logits

# %% [markdown]
# ## 5. Training & validation loop (with semi-supervised mask loss)

# %%
def compute_pos_weights(dataset: LumbarLevelDataset) -> torch.Tensor:
    """Computes positive class weights to counteract disorder class imbalance."""
    if len(dataset) == 0:
        return torch.ones(len(DISORDERS), device=DEVICE)
    all_labels = np.array([s["labels"] for s in dataset.samples])
    pos_counts = all_labels.sum(axis=0)
    neg_counts = len(all_labels) - pos_counts
    weights = np.where(pos_counts > 0, neg_counts / np.maximum(pos_counts, 1.0), 1.0)
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


model = LumbarMultiTaskNet().to(DEVICE)
cls_criterion = nn.BCEWithLogitsLoss(pos_weight=compute_pos_weights(train_ds))
seg_criterion = DiceCELoss(sigmoid=True)
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
auc_metric = ROCAUCMetric(average="macro")

best_val_auc = -1.0

for epoch in range(1, NUM_EPOCHS + 1):
    # ---- Train ----
    model.train()
    train_loss = 0.0
    for batch in train_loader:
        sag = batch["sag"].to(DEVICE)
        ax = batch["ax"].to(DEVICE)
        ax_mask = batch["ax_mask"].to(DEVICE)
        has_mask = batch["has_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)
        level_idx = batch["level_idx"].to(DEVICE)

        optimizer.zero_grad()
        disorder_logits, pred_ax_mask = model(sag, ax, level_idx)

        loss_cls = cls_criterion(disorder_logits, labels)

        # Apply segmentation loss ONLY to samples in the batch that have ground-truth masks
        if SEG_WEIGHT > 0 and has_mask.any():
            loss_seg = seg_criterion(pred_ax_mask[has_mask], ax_mask[has_mask])
            loss = loss_cls + SEG_WEIGHT * loss_seg
        else:
            loss = loss_cls

        loss.backward()
        optimizer.step()
        train_loss += loss.item() * sag.size(0)

    scheduler.step()
    train_loss /= max(len(train_ds), 1)

    # ---- Validate ----
    model.eval()
    val_loss = 0.0
    all_probs, all_targets = [], []
    with torch.no_grad():
        for batch in val_loader:
            sag = batch["sag"].to(DEVICE)
            ax = batch["ax"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            level_idx = batch["level_idx"].to(DEVICE)

            disorder_logits = model(sag, ax, level_idx)
            val_loss += cls_criterion(disorder_logits, labels).item() * sag.size(0)
            all_probs.append(torch.sigmoid(disorder_logits).cpu())
            all_targets.append(labels.cpu())

    val_loss /= max(len(val_ds), 1)
    y_pred = torch.cat(all_probs, dim=0)
    y_true = torch.cat(all_targets, dim=0)

    try:
        auc_metric(y_pred=y_pred, y_true=y_true)
        val_auc = float(auc_metric.aggregate().item())
        auc_metric.reset()
    except Exception:
        val_auc = 0.0

    print(
        f"Epoch {epoch:02d}/{NUM_EPOCHS:02d} | "
        f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
        f"Val Macro-AUROC: {val_auc:.4f}"
    )

    if val_auc >= best_val_auc:
        best_val_auc = val_auc
        torch.save(model.state_dict(), CHECKPOINT_PATH)
        print(f"  -> Saved new best checkpoint to {CHECKPOINT_PATH} (AUROC: {best_val_auc:.4f})")

# %% [markdown]
# ## 6. Production inference helper (no masks required)

# %%
def predict_patient_level(sag_png: Path, ax_png: Path, level: str) -> dict[str, float]:
    """Runs inference on raw Sagittal + Axial PNGs without requiring segmentation masks."""
    infer_model = LumbarMultiTaskNet().to(DEVICE)
    infer_model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    infer_model.eval()

    infer_tf = Compose(
        [
            EnsureChannelFirstd(keys=["sag", "ax"], channel_dim="no_channel"),
            Resized(keys=["sag", "ax"], spatial_size=IMAGE_SIZE, mode=("bilinear", "bilinear")),
            ScaleIntensityd(keys=["sag", "ax"]),
            ToTensord(keys=["sag", "ax"]),
        ]
    )

    data = infer_tf(
        {
            "sag": load_grayscale_png(sag_png),
            "ax": load_grayscale_png(ax_png),
        }
    )

    sag_t = data["sag"].unsqueeze(0).to(DEVICE)
    ax_t  = data["ax"].unsqueeze(0).to(DEVICE)
    lvl_t = torch.tensor([LEVELS.index(level.upper())], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        probs = torch.sigmoid(infer_model(sag_t, ax_t, lvl_t)).squeeze(0).cpu().tolist()

    return dict(zip(DISORDERS, [round(p, 4) for p in probs]))
