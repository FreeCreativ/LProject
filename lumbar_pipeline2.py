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
import shutil
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import torch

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

# ---------- Toggles ----------
RUN_DICOM_EXTRACTION = True   # Set False after first successful run.

# ---------- Domain constants ----------
LEVELS       = ("L3-L4", "L4-L5", "L5-S1")
TARGETS      = ("herniation", "lss", "bulge")
MASK_CLASSES = ("DDD", "LDB", "Normal IVD", "SS", "Spondylolisthesis", "TDB")
YESNO        = {"yes": 1.0, "no": 0.0}
DISC_TO_LEVEL = {"D3": "L3-L4", "D4": "L4-L5", "D5": "L5-S1"}
LEVEL_SLUG    = {lvl: lvl.replace("-", "_") for lvl in LEVELS}
SEQ_MAP       = {"T1": "T1_TSE_SAG", "T2": "T2_TSE_SAG"}

# ---------- Training config ----------
SEED         = 42
VAL_SIZE     = 0.2
EPOCHS       = 30
BATCH_SIZE   = 4
LR           = 1e-4
WEIGHT_DECAY = 1e-5
IMAGE_SIZE   = (256, 256)
CHECKPOINT   = "best_lumbar_mtl.pt"

# ---------- Sanity ----------
print(f"Repository:              {ROOT_PATH}")
print(f"Raw MRI:                 {MRI_ROOT.is_dir()}")
print(f"Slice map:               {SLICE_MAP_CSV.is_file()}")
print(f"Source labels:           {SOURCE_LABELS_CSV.is_file()}")
print(f"Extraction manifest:     {EXTRACTION_MANIFEST.is_file()}")
print(f"Axial masks:             {AX_MASK_ROOT.is_dir()}")
print(f"Sagittal masks:          {SAG_MASK_ROOT.is_dir()}")
print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

for p, label in [
    (MRI_ROOT, "data/mri/"),
    (SLICE_MAP_CSV, "data/data_labels/SlicesNumbers.csv"),
    (SOURCE_LABELS_CSV, "data/data_labels/labels.csv"),
]:
    if not p.exists():
        raise FileNotFoundError(f"Required input missing: {p} ({label})")
# %% [markdown]
# ## 2. Build `valid_samples_manifest.csv`
#
# One row per `(patient_id, series_name)` folder under `data/mri/`. This is
# the whitelist consumed by extraction: nothing else under `data/mri/` is
# ever touched.

# %%
PATIENT_RE = re.compile(r"^\d{4}$")


def _is_series_dir(d: Path) -> bool:
    try:
        return any(f.is_file() for f in d.iterdir())
    except PermissionError:
        return False


def scan_clean(base: Path) -> list[dict]:
    if not base.is_dir():
        raise FileNotFoundError(
            f"Missing clean MRI base: {base}. Expected "
            f"{base}/<4-digit-patient>/<series>/<files>."
        )
    rows = []
    for pid_dir in sorted(base.iterdir()):
        if not pid_dir.is_dir() or not PATIENT_RE.match(pid_dir.name):
            continue
        for series in sorted(pid_dir.iterdir()):
            if series.is_dir() and _is_series_dir(series):
                rows.append({"patient_id": pid_dir.name, "series_name": series.name})
    return rows


rows = scan_clean(MRI_ROOT)

skipped = [p.name for p in MRI_ROOT.iterdir()
           if p.is_dir() and not PATIENT_RE.match(p.name)]
if skipped:
    print(f"[WARN] Skipped {len(skipped)} non-4-digit folders: {skipped[:10]}")

VALID_SAMPLES_CSV.parent.mkdir(parents=True, exist_ok=True)
with VALID_SAMPLES_CSV.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["patient_id", "series_name"])
    w.writeheader()
    w.writerows(rows)

print(f"Wrote {VALID_SAMPLES_CSV}  ({len(rows)} series across "
      f"{len({r['patient_id'] for r in rows})} patients)")
# %% [markdown]
# ## 3. DICOM → PNG extraction
#
# Manifest-whitelisted. Sagittal folders yield **one middle slice** per series
# (labelled `_SC`); axial folders yield `D3/D4/D5` from `SlicesNumbers.csv`.
#
# Outputs under `EXTRACTION_ROOT/`:
#   `T1_TSE_SAG/<pid>_SC.png`, `T2_TSE_SAG/<pid>_SC.png`,
#   `T1_TSE_TRA/<pid>_D{3,4,5}.png`, `T2_TSE_TRA/<pid>_D{3,4,5}.png`.

# %%
if RUN_DICOM_EXTRACTION:
    if EXTRACTION_MANIFEST.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {EXTRACTION_MANIFEST}. "
            "Delete it or set RUN_DICOM_EXTRACTION = False."
        )
    if EXTRACTION_ROOT.exists() and any(EXTRACTION_ROOT.rglob("*.png")):
        raise RuntimeError(
            f"{EXTRACTION_ROOT} contains PNGs but no manifest. "
            "Delete it before re-extracting."
        )
    from process import extract

    result = extract(
        MRI_ROOT, EXTRACTION_ROOT,
        manifest_csv=VALID_SAMPLES_CSV,
        mode="dicom_png",
        slice_numbers_csv=SLICE_MAP_CSV,
    )
    if result.failed:
        raise RuntimeError(
            f"Extraction failed for {result.failed} inputs: "
            f"{result.errors[:5]}"
        )
    print(f"Exported {result.saved} PNGs → {EXTRACTION_ROOT}")
elif not EXTRACTION_MANIFEST.is_file():
    raise FileNotFoundError(
        f"Missing {EXTRACTION_MANIFEST}. Set RUN_DICOM_EXTRACTION = True."
    )
else:
    print(f"Using existing export at {EXTRACTION_ROOT}.")
# %% [markdown]
# ## 4. Axial mask manifest
#
# Source: `Ground_Truth_Label/.../L1_<pid>_D<n>.png`, one mask per (patient, level).
# Guard against duplicate `(patient, level)` keys — e.g. `L1_` vs `L2_` variants.

# %%
_AX_MASK_RE = re.compile(r"^L(\d+)_(\d{4})_D([3-5])\.png$", re.IGNORECASE)


def build_mask_manifest_axial(root: Path, out_csv: Path) -> pl.DataFrame:
    if not root.is_dir():
        print(f"[WARN] Axial mask root missing: {root}. Axial seg head will not train.")
        empty = pl.DataFrame(schema={
            "prefix": pl.String, "patient_id": pl.String,
            "disc_id": pl.String, "disc_level": pl.String, "mask_path": pl.String,
        })
        empty.write_csv(out_csv)
        return empty

    rows, unmatched = [], []
    for f in sorted(root.glob("*.png")):
        m = _AX_MASK_RE.match(f.name)
        if not m:
            unmatched.append(f.name)
            continue
        rows.append({
            "prefix":     f"L{m.group(1)}",
            "patient_id": m.group(2),
            "disc_id":    f"D{m.group(3)}",
            "disc_level": DISC_TO_LEVEL[f"D{m.group(3)}"],
            "mask_path":  f.name,
        })

    if unmatched:
        print(f"[WARN] {len(unmatched)} unmatched PNGs (first 5): {unmatched[:5]}")

    df = pl.from_dicts(rows) if rows else pl.DataFrame(schema={
        "prefix": pl.String, "patient_id": pl.String,
        "disc_id": pl.String, "disc_level": pl.String, "mask_path": pl.String,
    })

    dupes = df.group_by("patient_id", "disc_level").len().filter(pl.col("len") > 1)
    if dupes.height:
        raise ValueError(
            f"{dupes.height} (patient, disc_level) keys have multiple mask rows "
            f"(e.g. L1_/L2_ annotator variants). First: {dupes.head(3).to_dicts()}"
        )

    df.write_csv(out_csv)
    print(f"Wrote {out_csv}  ({df.height} rows, {df['patient_id'].n_unique()} patients)")
    if df.height:
        print("  Prefixes:", sorted(df["prefix"].unique().to_list()))
        for r in df.group_by("disc_level").len().sort("disc_level").iter_rows(named=True):
            print(f"  {r['disc_level']:6s}  {r['len']}")
    return df


ax_mask_manifest = build_mask_manifest_axial(AX_MASK_ROOT, MASK_MANIFEST_CSV)
# %% [markdown]
# ## 5. Sagittal mask scan & coverage
#
# Source: `labeled_images/<class>/Sagittal_<pid>_<T1|T2>_mask.png`.
# One mask per (patient, sequence, class). Reports missing cells so you can
# see which classes are well covered before turning on the sagittal seg head.

# %%
CLASS_ORDER = {c: i for i, c in enumerate(MASK_CLASSES)}
_SAG_RE = re.compile(
    r"^Sagittal_(\d{4})_(T[12])(?:_([A-Za-z0-9]+))?_mask\.png$", re.IGNORECASE)


def _canonical_class(folder_name: str) -> str | None:
    m = re.search(r"\(([A-Z0-9]+)\)", folder_name)
    if m and m.group(1) in MASK_CLASSES:
        return m.group(1)
    s = folder_name.strip()
    return s if s in MASK_CLASSES else None


def scan_sagittal_masks(root: Path) -> pl.DataFrame:
    if not root.is_dir():
        print(f"[WARN] Sagittal mask root missing: {root}. Sag seg head will not train.")
        return pl.DataFrame(schema={
            "class": pl.String, "patient_id": pl.String, "sequence": pl.String,
            "variant": pl.String, "filename": pl.String, "rel_path": pl.String,
        })

    rows, bad_names, bad_classes = [], [], set()
    for path in root.rglob("Sagittal_*_mask.png"):
        cls = _canonical_class(path.parent.name)
        if cls is None:
            bad_classes.add(path.parent.name)
            cls = f"<unclassified:{path.parent.name}>"
        m = _SAG_RE.match(path.name)
        if not m:
            bad_names.append(str(path.relative_to(root)))
            continue
        rows.append({
            "class": cls, "patient_id": m.group(1),
            "sequence": m.group(2).upper(), "variant": m.group(3),
            "filename": path.name,
            "rel_path": str(path.relative_to(root)),
        })

    df = pl.from_dicts(rows) if rows else pl.DataFrame(schema={
        "class": pl.String, "patient_id": pl.String, "sequence": pl.String,
        "variant": pl.String, "filename": pl.String, "rel_path": pl.String,
    })
    print(f"Scanned {root}")
    print(f"  Files: {df.height}  Patients: {df['patient_id'].n_unique()}")
    if bad_classes:
        print(f"  [WARN] Non-canonical folders: {sorted(bad_classes)}")
    if bad_names:
        print(f"  [WARN] {len(bad_names)} filenames don't match pattern")
    return df


sag_masks_all = scan_sagittal_masks(SAG_MASK_ROOT)
sag_primary   = sag_masks_all.filter(pl.col("variant").is_null())


def cohort_pairs() -> pl.DataFrame:
    """Unique (patient_id, sequence) pairs with a sagittal image on disk."""
    src = pl.read_csv(EXTRACTION_MANIFEST, infer_schema=False)
    src = src.filter(pl.col("canonical_series").str.contains("_SAG")).with_columns(
        pl.col("patient_id").cast(pl.String).str.zfill(4),
        pl.when(pl.col("canonical_series").str.contains("T1"))
          .then(pl.lit("T1")).otherwise(pl.lit("T2")).alias("sequence"),
    )
    return src.select("patient_id", "sequence").unique()


cohort = cohort_pairs()
if sag_primary.height and cohort.height:
    classes_df = pl.DataFrame({"class": list(MASK_CLASSES)})
    expected = cohort.join(classes_df, how="cross")
    present = (sag_primary.select("patient_id", "sequence", "class").unique()
               .with_columns(pl.lit(True).alias("_present")))
    joined = (expected.join(present, on=["patient_id", "sequence", "class"], how="left")
              .with_columns(pl.col("_present").fill_null(False)))
    missing = joined.filter(~pl.col("_present")).drop("_present")

    print(f"\nMissing (patient, sequence, class): "
          f"{missing.height}/{expected.height} cells")
    print(missing.group_by("class")
          .agg(pl.len().alias("n_missing"),
               pl.col("patient_id").n_unique().alias("n_patients"))
          .with_columns(pl.col("class").replace_strict(CLASS_ORDER, return_dtype=pl.Int8).alias("_o"))
          .sort("_o").drop("_o"))

    # Explicit "Normal IVD" audit (baseline class — should be well covered)
    print("\n'Normal IVD' per-patient coverage:")
    per_pt = (joined.filter(pl.col("class") == "Normal IVD")
              .group_by("patient_id")
              .agg(pl.col("_present").sum().alias("n"),
                   pl.col("sequence").filter(pl.col("_present")).alias("seqs"))
              .sort("patient_id"))
    for r in per_pt.iter_rows(named=True):
        tag = "OK  " if r["n"] == 2 else ("1/2 " if r["n"] == 1 else "MISS")
        print(f"  {r['patient_id']}  [{tag}]  {r['seqs'] or '—'}")

    SAG_MISSING_CSV.parent.mkdir(parents=True, exist_ok=True)
    missing.sort("patient_id", "sequence", "class").write_csv(SAG_MISSING_CSV)
    print(f"\nWrote {SAG_MISSING_CSV}  ({missing.height} rows)")
else:
    missing = pl.DataFrame()
    print("Skipping coverage report (no masks or no cohort).")
# %% [markdown]
# ## 6. Build `data/studies.json`
#
# One object per patient:
# ```
# {
#   "patient_id": "0001",
#   "sag_img": "T2_TSE_SAG/0001_SC.png",       # primary (T2)
#   "sag_imgs": [T2, T1],                        # both, T2 first
#   "sag_masks_by_seq": {T1_TSE_SAG: {cls: path|null}, T2_TSE_SAG: {...}},
#   "ax_by_level": {L3-L4: {img, mask}, ...},   # T2 preferred, mask from §4
#   "labels": {L3-L4: {herniation, lss, bulge}, ...}
# }
# ```

# %%
def _load_ax_mask_lookup(csv_path: Path) -> dict[tuple[str, str], str]:
    if not csv_path.is_file():
        return {}
    df = pl.read_csv(csv_path, infer_schema=False).with_columns(
        pl.col("patient_id").cast(pl.String).str.zfill(4))
    return {(r["patient_id"], r["disc_level"]): r["mask_path"]
            for r in df.iter_rows(named=True)}


def _load_sag_mask_lookup(df: pl.DataFrame) -> dict[tuple[str, str], dict[str, str]]:
    out: dict[tuple[str, str], dict[str, str]] = {}
    for r in df.iter_rows(named=True):
        out.setdefault((r["patient_id"], r["sequence"]), {})[r["class"]] = r["rel_path"]
    return out


def build_studies_json(
    extraction_manifest: Path,
    source_labels:       Path,
    ax_mask_csv:         Path,
    sag_mask_primary:    pl.DataFrame,
    out_json:            Path,
) -> list[dict]:
    manifest = pl.read_csv(extraction_manifest, infer_schema=False).with_columns(
        pl.col("patient_id").cast(pl.String).str.strip_chars().str.zfill(4),
        pl.col("disc_id").cast(pl.String).str.strip_chars(),
        pl.col("canonical_series").cast(pl.String).str.strip_chars().str.to_uppercase(),
        pl.col("filename").cast(pl.String).str.strip_chars(),
    ).with_columns(
        pl.when(pl.col("canonical_series").str.contains("_SAG")).then(pl.lit("sagittal"))
          .when(pl.col("canonical_series").str.contains("_TRA")).then(pl.lit("axial"))
          .otherwise(pl.lit(None, dtype=pl.String)).alias("view"),
        pl.col("disc_id").str.extract(r"(D[3-5])$", 1)
          .replace_strict(DISC_TO_LEVEL, default=None).alias("disc_level"),
        pl.concat_str([pl.col("canonical_series"), pl.col("filename")],
                      separator="/").alias("image_path"),
    )

    raw = pl.read_csv(source_labels, infer_schema=False)
    required = {"Patient ID", "Spinal_Level", "Herniation", "Bulge", "LSS"}
    if required - set(raw.columns):
        raise ValueError(f"Source labels missing: {sorted(required - set(raw.columns))}")
    labels = raw.select(
        pl.col("Patient ID").cast(pl.String).str.strip_chars().str.zfill(4).alias("patient_id"),
        pl.col("Spinal_Level").cast(pl.String).str.strip_chars().str.to_uppercase().alias("disc_level"),
        pl.col("Herniation").cast(pl.String).str.strip_chars().str.to_lowercase()
          .replace_strict(YESNO, default=None, return_dtype=pl.Float32).alias("herniation"),
        pl.col("Bulge").cast(pl.String).str.strip_chars().str.to_lowercase()
          .replace_strict(YESNO, default=None, return_dtype=pl.Float32).alias("bulge"),
        pl.col("LSS").cast(pl.String).str.strip_chars().str.to_lowercase()
          .replace_strict(YESNO, default=None, return_dtype=pl.Float32).alias("lss"),
    )

    # Axial wide: one image per (patient, level), T2 preferred.
    axial_wide = (
        manifest.filter((pl.col("view") == "axial") & pl.col("disc_level").is_not_null())
        .sort(["patient_id", "disc_level", "canonical_series"],
              descending=[False, False, True])
        .group_by("patient_id", "disc_level", maintain_order=True)
        .agg(pl.col("image_path").first())
        .pivot(values="image_path", index="patient_id",
               on="disc_level", aggregate_function="first")
        .rename({lvl: f"ax_{LEVEL_SLUG[lvl]}" for lvl in LEVELS})
    )
    labels_wide = labels.pivot(values=list(TARGETS), index="patient_id",
                               on="disc_level", aggregate_function="first")

    # Sagittal: list of images per patient, T2 first.
    sag_agg = (
        manifest.filter(pl.col("view") == "sagittal")
        .with_columns(pl.col("canonical_series").str.contains("T2").alias("_is_t2"))
        .sort(["patient_id", "_is_t2"], descending=[False, True])
        .group_by("patient_id", maintain_order=True)
        .agg(pl.col("image_path").alias("sag_imgs"),
             pl.col("image_path").first().alias("sag_img"))
    )

    joined = (axial_wide
              .join(labels_wide, on="patient_id", how="inner")
              .join(sag_agg,     on="patient_id", how="inner"))
    keep = joined.filter(
        pl.all_horizontal(*[pl.col(f"ax_{LEVEL_SLUG[l]}").is_not_null() for l in LEVELS])
        & pl.all_horizontal(*[pl.col(f"{t}_{l}").is_not_null()
                              for t in TARGETS for l in LEVELS])
    ).sort("patient_id")

    ax_masks = _load_ax_mask_lookup(ax_mask_csv)
    sag_masks = _load_sag_mask_lookup(sag_mask_primary)

    studies = []
    for r in keep.iter_rows(named=True):
        pid = r["patient_id"]
        studies.append({
            "patient_id": pid,
            "sag_img":    r["sag_img"],
            "sag_imgs":   list(r["sag_imgs"]),
            "sag_masks_by_seq": {
                SEQ_MAP[seq]: sag_masks.get((pid, seq), {})
                for seq in ("T1", "T2")
            },
            "ax_by_level": {
                lvl: {"img": r[f"ax_{LEVEL_SLUG[lvl]}"],
                      "mask": ax_masks.get((pid, lvl))}
                for lvl in LEVELS
            },
            "labels": {
                lvl: {"herniation": r[f"herniation_{lvl}"],
                      "lss":        r[f"lss_{lvl}"],
                      "bulge":      r[f"bulge_{lvl}"]}
                for lvl in LEVELS
            },
        })

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(studies, indent=2))

    n_ax_any  = sum(1 for s in studies if any(s["ax_by_level"][l]["mask"] for l in LEVELS))
    n_sag_any = sum(1 for s in studies
                    if any(v for seq in s["sag_masks_by_seq"].values() for v in seq.values()))
    balance = Counter()
    for s in studies:
        for lvl in LEVELS:
            for t in TARGETS:
                balance[t] += int(s["labels"][lvl][t] > 0.5)

    print(f"Patients kept:                 {len(studies)}")
    print(f"  with ≥1 axial mask:          {n_ax_any}")
    print(f"  with ≥1 sagittal mask:       {n_sag_any}")
    print(f"Wrote {out_json}")
    print(f"Positive label counts:         {dict(balance)}")
    return studies


build_studies_json(
    EXTRACTION_MANIFEST, SOURCE_LABELS_CSV,
    MASK_MANIFEST_CSV, sag_primary, STUDIES_JSON,
)
# %% [markdown]
# ## 7. Validate `studies.json`
#
# Checks: every referenced file resolves; schema invariants hold; portability.
# Also probes mask pixel encoding to pin down `ax_classes` and `in_channels`.

# %%
from pathlib import PurePosixPath

studies = json.loads(STUDIES_JSON.read_text())
if not studies:
    raise ValueError(f"{STUDIES_JSON} is empty.")


def _assert_relative(value: str, label: str) -> None:
    if not value:
        return
    if PurePosixPath(value).is_absolute() or ":" in value or value.startswith("\\"):
        raise ValueError(f"{label}: non-portable path {value!r}")


missing_refs: list[tuple[str, str, str]] = []
for s in studies:
    pid = s["patient_id"]
    for rel in [s["sag_img"], *s["sag_imgs"],
                *(s["ax_by_level"][l]["img"] for l in LEVELS)]:
        _assert_relative(rel, f"{pid}.img")
        if not (EXTRACTION_ROOT / rel).is_file():
            missing_refs.append((pid, "img", rel))
    for seq, per_cls in s["sag_masks_by_seq"].items():
        for cls, rel in per_cls.items():
            if rel is None:
                continue
            _assert_relative(rel, f"{pid}.sag_mask.{seq}.{cls}")
            if not (SAG_MASK_ROOT / rel).is_file():
                missing_refs.append((pid, "sag_mask", rel))
    for lvl in LEVELS:
        rel = s["ax_by_level"][lvl]["mask"]
        if rel is None:
            continue
        _assert_relative(rel, f"{pid}.ax_mask.{lvl}")
        if not (AX_MASK_ROOT / rel).is_file():
            missing_refs.append((pid, "ax_mask", rel))

if missing_refs:
    raise FileNotFoundError(
        f"{len(missing_refs)} referenced files missing; first 5: {missing_refs[:5]}")

for s in studies:
    assert set(s["ax_by_level"]) == set(LEVELS), s["patient_id"]
    assert set(s["labels"])      == set(LEVELS), s["patient_id"]
    assert len(s["sag_imgs"]) == 2, s["patient_id"]
    assert s["sag_img"] == s["sag_imgs"][0], s["patient_id"]
    assert "T2_TSE_SAG" in s["sag_img"], s["patient_id"]
    for lvl in LEVELS:
        for t in TARGETS:
            assert s["labels"][lvl][t] in (0.0, 1.0), \
                f"{s['patient_id']}/{lvl}/{t}={s['labels'][lvl][t]}"

with EXTRACTION_MANIFEST.open(newline="", encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        for col in ("dicom_root", "source", "filename"):
            _assert_relative(row.get(col, ""), f"manifest.csv:{col}")

print(f"Validated {len(studies)} patients × 3 levels × 3 targets.")
print("All paths relative and resolvable.")

# ---------- Reality probes (inform model defaults) ----------
from PIL import Image

def _probe_mask(path: Path, label: str) -> dict:
    if not path.is_file():
        print(f"  [skip] {label}: not found")
        return {}
    a = np.asarray(Image.open(path).convert("L"))
    uniq = np.unique(a)[:10].tolist()
    print(f"  {label}: shape={a.shape} unique={uniq}")
    return {"shape": a.shape, "unique": uniq}

print("\nMask pixel encoding:")
ax_probe = None
for s in studies:
    for lvl in LEVELS:
        rel = s["ax_by_level"][lvl]["mask"]
        if rel:
            ax_probe = _probe_mask(AX_MASK_ROOT / rel, f"axial ({s['patient_id']}/{lvl})")
            break
    if ax_probe:
        break

sag_probe = None
for s in studies:
    for seq, per_cls in s["sag_masks_by_seq"].items():
        for cls, rel in per_cls.items():
            if rel:
                sag_probe = _probe_mask(SAG_MASK_ROOT / rel, f"sagittal ({s['patient_id']}/{seq}/{cls})")
                break
        if sag_probe:
            break
    if sag_probe:
        break

img_mode = Image.open(EXTRACTION_ROOT / studies[0]["sag_img"]).mode
print(f"\nImage mode (PIL): {img_mode}")
print(f"  → in_channels = {3 if img_mode == 'RGB' else 1}")

if ax_probe and max(ax_probe["unique"]) > 1:
    print(f"  → ax_classes  = {max(ax_probe['unique']) + 1} (multi-class)")
elif ax_probe:
    print("  → ax_classes  = 1 (binary)")
else:
    print("  → ax_classes  = 1 (default, no axial masks found)")
# %% [markdown]
# ## 8. Distribution analysis
#
# Compact view of: coverage, class balance, per-patient pattern, split
# adequacy. Log-based — no plotting dependency required.

# %%
from collections import Counter as _C

src = pl.read_csv(SOURCE_LABELS_CSV, infer_schema=False).with_columns(
    pl.col("Patient ID").cast(pl.String).str.zfill(4).alias("patient_id"),
    pl.col("Spinal_Level").cast(pl.String).str.strip_chars().str.to_uppercase().alias("level"),
    pl.col("Herniation").cast(pl.String).str.to_lowercase().alias("herniation"),
    pl.col("Bulge").cast(pl.String).str.to_lowercase().alias("bulge"),
    pl.col("LSS").cast(pl.String).str.to_lowercase().alias("lss"),
)

print("=" * 66)
print("1. COVERAGE")
print("=" * 66)
src_pids  = set(src["patient_id"].unique().to_list())
kept_pids = {s["patient_id"] for s in studies}
lost      = sorted(src_pids - kept_pids)
print(f"Source patients:     {len(src_pids)}")
print(f"Kept patients:       {len(kept_pids)}")
print(f"Dropped:             {len(lost)}")
if lost:
    print(f"  dropped: {lost[:10]}{'...' if len(lost) > 10 else ''}")

print("\n" + "=" * 66)
print("2. OVERALL BALANCE")
print("=" * 66)
for t in TARGETS:
    pos = (src[t] == "yes").sum()
    neg = (src[t] == "no").sum()
    total = pos + neg
    print(f"  {t:12s}  pos={pos:3d}  neg={neg:3d}  pos_rate={pos/max(total,1):.1%}")

print("\n" + "=" * 66)
print("3. PER-LEVEL POSITIVE RATE")
print("=" * 66)
print(f"{'target':14s}" + "".join(f"{lvl:>10s}" for lvl in LEVELS))
for t in TARGETS:
    row = f"{t:14s}"
    for lvl in LEVELS:
        sub = src.filter(pl.col("level") == lvl)
        row += f"{(sub[t] == 'yes').sum() / max(sub.height, 1):>10.1%}"
    print(row)

print("\n" + "=" * 66)
print("4. PER-PATIENT POSITIVE COUNT (levels affected out of 3)")
print("=" * 66)
pat = src.group_by("patient_id").agg(
    *[(pl.col(t) == "yes").sum().alias(f"{t}_k") for t in TARGETS])
for t in TARGETS:
    dist = pat.group_by(f"{t}_k").len().sort(f"{t}_k")
    parts = [f"{r[f'{t}_k']}:{r['len']:>2d}" for r in dist.to_dicts()]
    print(f"  {t:12s}  " + "  ".join(parts))

print("\n" + "=" * 66)
print("5. EXTRACTION COVERAGE")
print("=" * 66)
ext = pl.read_csv(EXTRACTION_MANIFEST, infer_schema=False).with_columns(
    pl.col("patient_id").cast(pl.String).str.zfill(4))
for r in ext.group_by("canonical_series").len().sort("canonical_series").iter_rows(named=True):
    print(f"  {r['canonical_series']:15s}  {r['len']:4d} PNGs")

print("\n" + "=" * 66)
print("6. EXPECTED SPLIT (80/20 stratified on any-LSS-positive)")
print("=" * 66)
lss_pos_by_pid = {s["patient_id"]: int(any(s["labels"][i][1] > 0.5 for i in range(3)))
                  for s in studies}
n_lss_pos = sum(lss_pos_by_pid.values())
n_lss_neg = len(lss_pos_by_pid) - n_lss_pos
print(f"  LSS-positive patients: {n_lss_pos}")
print(f"  LSS-negative patients: {n_lss_neg}")
if n_lss_pos < 2:
    print("  [WARN] <2 LSS-positive: stratification cannot guarantee val coverage.")
    print("  → Consider dropping LSS from the loss until cohort grows.")
# %% [markdown]
# ## 9. Training utilities
#
# Splits, weights, transforms, epoch loops.

# %%
import albumentations as A


# ---------- Transforms ----------
def get_transforms(is_train: bool = True, n_sag_masks: int = len(MASK_CLASSES)):
    """Return (sag_transform, ax_transform); both None at eval time."""
    if not is_train:
        return None, None

    # Sagittal masks: N channels must go through the same spatial ops.
    sag_additional = {f"mask{i}": "mask" for i in range(n_sag_masks)}

    sag_tf = A.Compose(
        [
            A.Affine(
                scale=(0.92, 1.08),
                translate_percent=(-0.04, 0.04),
                rotate=(-7, 7),
                p=0.7,
            ),
            A.RandomBrightnessContrast(
                brightness_range=(-0.15, 0.15),
                contrast_range=(-0.15, 0.15),
                p=0.5,
            ),
            A.GaussNoise(std_range=(0.01, 0.05), p=0.3),
        ],
        additional_targets=sag_additional,
    )

    # Axial: horizontal flip is valid (left/right symmetry of the spine).
    ax_tf = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Affine(
                scale=(0.92, 1.08),
                translate_percent=(-0.04, 0.04),
                rotate=(-10, 10),
                p=0.7,
            ),
            A.RandomBrightnessContrast(
                brightness_range=(-0.15, 0.15),
                contrast_range=(-0.15, 0.15),
                p=0.5,
            ),
        ],
        additional_targets={
            "image1": "image", "image2": "image",
            "mask1": "mask", "mask2": "mask",
        },
    )
    return sag_tf, ax_tf


# ---------- Patient split ----------
def build_patient_studies(json_path, val_size=0.2, seed=42, stratify_on_lss=False):
    """Read studies.json → (train, val) lists of study dicts. No sklearn, no map_elements."""
    data = json.loads(Path(json_path).read_text())
    df = pl.from_dicts(data, infer_schema_length=None)

    if stratify_on_lss:
        lss_any = [
            pl.col("labels").struct.field(lvl).struct.field("lss") > 0.5
            for lvl in LEVELS
        ]
        df = df.with_columns(pl.any_horizontal(*lss_any).alias("_lss_any"))
        n_pos = df.filter(pl.col("_lss_any")).height
        if n_pos < 2:
            warnings.warn(
                f"stratify_on_lss=True but only {n_pos} LSS-positive patients; "
                "split cannot guarantee LSS coverage in val.", stacklevel=2,
            )
        split = (
            df.select("patient_id", "_lss_any")
              .with_columns(
                  pl.col("patient_id").hash(seed=seed).rank("ordinal").over("_lss_any").alias("_r"),
                  pl.len().over("_lss_any").alias("_n"),
              )
              .with_columns(
                  pl.when(pl.col("_n") >= 2)
                    .then(pl.max_horizontal(
                        (pl.col("_n") * val_size).round().cast(pl.Int64),
                        pl.lit(1, dtype=pl.Int64)))
                    .otherwise(pl.lit(0, dtype=pl.Int64)).alias("_n_val"))
              .with_columns((pl.col("_r") <= pl.col("_n_val")).alias("_val"))
        )
    else:
        n_val = max(1, int(round(df.height * val_size)))
        split = (
            df.select("patient_id")
              .with_columns(pl.col("patient_id").hash(seed=seed).rank("ordinal").alias("_r"))
              .with_columns((pl.col("_r") <= n_val).alias("_val"))
        )

    val_ids = set(split.filter(pl.col("_val"))["patient_id"].to_list())

    train, val = [], []
    for r in df.iter_rows(named=True):
        ax, lab = r["ax_by_level"], r["labels"]
        study = {
            "patient_id": r["patient_id"],
            "sag_img":    r["sag_img"],
            "sag_imgs":   tuple(r["sag_imgs"]),
            "sag_masks_by_seq": r["sag_masks_by_seq"],
            "ax_imgs":    tuple(ax[lvl]["img"] for lvl in LEVELS),
            "ax_masks":   tuple(ax[lvl]["mask"] for lvl in LEVELS),
            "labels": np.asarray(
                [[lab[lvl]["herniation"], lab[lvl]["lss"], lab[lvl]["bulge"]]
                 for lvl in LEVELS],
                dtype=np.float32,
            ),
        }
        (val if r["patient_id"] in val_ids else train).append(study)

    return train, val


# ---------- Pos weights ----------
def compute_pos_weights(train_studies, device, max_weight=20.0):
    pos = torch.zeros((len(LEVELS), len(TARGETS)), dtype=torch.float32)
    n = len(train_studies)
    if n == 0:
        return torch.ones_like(pos).to(device)
    for s in train_studies:
        pos += (torch.as_tensor(s["labels"]) > 0.5).float()
    neg = float(n) - pos
    return (neg / pos.clamp(min=1.0)).clamp(max=max_weight).to(device)


# ---------- Epoch loops ----------
def _dice_mean(pred_logits, target, valid):
    pred = torch.sigmoid(pred_logits)
    inter = (pred * target).sum(dim=(-2, -1))
    union = pred.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
    dice = (2.0 * inter + 1e-6) / (union + 1e-6)
    v = valid.float()
    denom = v.sum()
    if denom.item() == 0:
        return None
    return float((dice * v).sum() / denom)


def _composite(path_score, sag_dice, ax_dice):
    """Renormalised weighted score over heads that actually ran."""
    parts = [(path_score, 0.4)]
    if sag_dice is not None:
        parts.append((sag_dice, 0.3))
    if ax_dice is not None:
        parts.append((ax_dice, 0.3))
    total = sum(w for _, w in parts)
    return sum(v * w for v, w in parts) / total if total else 0.0


def train_one_epoch(model, loader, optimizer, device, pos_weight=None):
    model.train()
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    running, n = 0.0, 0

    for batch in loader:
        sag_x = batch["sag_x"].to(device, non_blocking=True)
        ax_x  = batch["ax_stack_x"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        sag_m = batch["sag_mask"].to(device, non_blocking=True)
        sag_v = batch["sag_class_valid"].to(device, non_blocking=True)
        ax_m  = batch["ax_masks"].to(device, non_blocking=True)
        ax_v  = batch["ax_mask_valid"].to(device, non_blocking=True)

        sag_seg, ax_seg, path_logits = model(sag_x, ax_x)
        loss = bce(path_logits, labels)

        if sag_seg is not None:
            d = _dice_mean(sag_seg, sag_m, sag_v)
            if d is not None:
                loss = loss + (1.0 - d)
        if ax_seg is not None:
            seg = ax_seg.squeeze(2) if ax_seg.shape[2] == 1 else ax_seg
            d = _dice_mean(seg, ax_m, ax_v)
            if d is not None:
                loss = loss + (1.0 - d)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running += float(loss.item()) * sag_x.size(0)
        n += sag_x.size(0)
    return running / max(n, 1)


@torch.no_grad()
def validate_epoch(model, loader, device):
    model.eval()
    bce = torch.nn.BCEWithLogitsLoss()
    path_loss_sum, n = 0.0, 0
    sag_dices, ax_dices = [], []
    probs_all, targets_all = [], []

    for batch in loader:
        sag_x = batch["sag_x"].to(device, non_blocking=True)
        ax_x  = batch["ax_stack_x"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        sag_m = batch["sag_mask"].to(device, non_blocking=True)
        sag_v = batch["sag_class_valid"].to(device, non_blocking=True)
        ax_m  = batch["ax_masks"].to(device, non_blocking=True)
        ax_v  = batch["ax_mask_valid"].to(device, non_blocking=True)

        sag_seg, ax_seg, path_logits = model(sag_x, ax_x)
        bs = sag_x.size(0)
        path_loss_sum += float(bce(path_logits, labels).item()) * bs
        n += bs
        probs_all.append(torch.sigmoid(path_logits).cpu())
        targets_all.append(labels.cpu())

        if sag_seg is not None:
            d = _dice_mean(sag_seg, sag_m, sag_v)
            if d is not None:
                sag_dices.append(d)
        if ax_seg is not None:
            seg = ax_seg.squeeze(2) if ax_seg.shape[2] == 1 else ax_seg
            d = _dice_mean(seg, ax_m, ax_v)
            if d is not None:
                ax_dices.append(d)

    mean_path_bce = path_loss_sum / max(n, 1)
    sag_dice = sum(sag_dices) / len(sag_dices) if sag_dices else None
    ax_dice  = sum(ax_dices)  / len(ax_dices)  if ax_dices  else None
    path_score = 1.0 - mean_path_bce

    return {
        "sag_dice": sag_dice,
        "ax_dice":  ax_dice,
        "pathology": {"bce": mean_path_bce, "score": path_score},
        "composite_score": _composite(path_score, sag_dice, ax_dice),
    }
# %% [markdown]
# ## 10. Model
#
# `PatientLumbarMTL` — three heads sharing encoders:
# - Sagittal segmentation (C_sag channels).
# - Axial segmentation   (C_ax channels per level; levels batched through encoder).
# - Pathology            ([L, T] logits from fused features).

# %%
import segmentation_models_pytorch as smp


class PatientLumbarMTL(torch.nn.Module):
    """Lumbar multi-task model.

    Args:
        in_channels:  1 (grayscale, PIL "L") or 3 (RGB).
        sag_classes:  len(MASK_CLASSES).
        ax_classes:   1 for binary axial mask; >1 for multi-class.
        segmentation: "both" | "axial_only" | "sagittal_only" | "none".

    Inputs:
        sag_x:      [B, C, H, W]
        ax_stack_x: [B, L, C, H, W]   one image per disc level

    Outputs:
        sag_seg:    [B, C_sag, H, W]   | None
        ax_seg:     [B, L, C_ax, H, W] | None
        path_logits:[B, L, T]
    """

    def __init__(
        self,
        encoder_name="resnet34",
        in_channels=1,
        sag_classes=len(MASK_CLASSES),
        ax_classes=1,
        n_levels=len(LEVELS),
        n_targets=len(TARGETS),
        segmentation="both",
        dropout=0.3,
        encoder_weights="imagenet",
    ):
        super().__init__()
        assert segmentation in ("both", "axial_only", "sagittal_only", "none")
        self.segmentation = segmentation
        self.n_levels, self.n_targets = n_levels, n_targets
        self.sag_classes, self.ax_classes = sag_classes, ax_classes
        self.in_channels = in_channels

        self.sag_unet = smp.Unet(
            encoder_name=encoder_name, encoder_weights=encoder_weights,
            in_channels=in_channels, classes=sag_classes,
        )
        self.ax_unet = smp.Unet(
            encoder_name=encoder_name, encoder_weights=encoder_weights,
            in_channels=in_channels, classes=ax_classes,
        )

        sag_dim = self.sag_unet.encoder.out_channels[-1]
        ax_dim  = self.ax_unet.encoder.out_channels[-1]
        fused_dim = sag_dim + ax_dim * n_levels

        self.pool = torch.nn.AdaptiveAvgPool2d(1)
        self.pathology_head = torch.nn.Sequential(
            torch.nn.Linear(fused_dim, 256),
            torch.nn.ReLU(inplace=True),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(256, n_levels * n_targets),
        )

    def forward(self, sag_x, ax_stack_x):
        B, L, C = ax_stack_x.shape[0], ax_stack_x.shape[1], ax_stack_x.shape[2]
        assert L == self.n_levels
        assert C == self.in_channels

        # Sagittal
        sag_feats = self.sag_unet.encoder(sag_x)
        sag_seg = None
        if self.segmentation in ("both", "sagittal_only"):
            sag_seg = self.sag_unet.segmentation_head(self.sag_unet.decoder(sag_feats))

        # Axial — batch levels through shared encoder
        ax_flat = ax_stack_x.reshape(B * L, C, *ax_stack_x.shape[3:])
        ax_feats_flat = self.ax_unet.encoder(ax_flat)
        ax_seg = None
        if self.segmentation in ("both", "axial_only"):
            seg_flat = self.ax_unet.segmentation_head(self.ax_unet.decoder(ax_feats_flat))
            H, W = seg_flat.shape[-2:]
            ax_seg = seg_flat.view(B, L, self.ax_classes, H, W)

        # Pathology — per-level features concatenated
        ax_pooled = self.pool(ax_feats_flat[-1]).flatten(1).view(B, L, -1).flatten(1, 2)
        fused = torch.cat([self.pool(sag_feats[-1]).flatten(1), ax_pooled], dim=1)
        path_logits = self.pathology_head(fused).view(B, L, self.n_targets)
        return sag_seg, ax_seg, path_logits
# %% [markdown]
# ## 11. Dataset
#
# `CompleteLumbarStudyDataset` consumes `studies` entries from
# `build_patient_studies`. Returns a **dict** (not a tuple) so `train_one_epoch`
# / `validate_epoch` can unpack by name. The `*_valid` flags let the loss skip
# channels/levels without annotated masks (prevents the "predict nothing" trap).

# %%
from PIL import Image as _PILImage
from torch.utils.data import Dataset


class CompleteLumbarStudyDataset(Dataset):
    """Per-patient dict per item. See docstring in §11 markdown for fields."""

    def __init__(
        self,
        studies,
        *,
        image_root,
        sag_mask_root,
        ax_mask_root,
        img_size=(256, 256),
        is_train=True,
        sag_classes=MASK_CLASSES,
        primary_sag_seq="T2_TSE_SAG",
    ):
        self.studies = studies
        self.image_root = Path(image_root)
        self.sag_mask_root = Path(sag_mask_root)
        self.ax_mask_root = Path(ax_mask_root)
        self.img_size = img_size
        self.sag_classes = tuple(sag_classes)
        self.primary_sag_seq = primary_sag_seq
        self.sag_tf, self.ax_tf = get_transforms(
            is_train=is_train, n_sag_masks=len(self.sag_classes))

    def __len__(self):
        return len(self.studies)

    def _load_img(self, rel: str) -> np.ndarray:
        im = _PILImage.open(self.image_root / rel).convert("L").resize(
            self.img_size, _PILImage.Resampling.BILINEAR)
        return np.array(im, dtype=np.float32)

    def _load_mask(self, root: Path, rel: str | None) -> tuple[np.ndarray, bool]:
        """Binary {0,1} uint8 mask; missing → all-zero + valid=False."""
        H, W = self.img_size
        if rel is None:
            return np.zeros((H, W), dtype=np.uint8), False
        m = _PILImage.open(root / rel).convert("L").resize(
            self.img_size, _PILImage.Resampling.NEAREST)
        return (np.array(m) > 127).astype(np.uint8), True

    def _stack_sag_masks(self, study):
        seq_masks = study["sag_masks_by_seq"].get(self.primary_sag_seq, {})
        H, W = self.img_size
        channels = np.zeros((len(self.sag_classes), H, W), dtype=np.uint8)
        valid = np.zeros(len(self.sag_classes), dtype=bool)
        for i, cls in enumerate(self.sag_classes):
            arr, ok = self._load_mask(self.sag_mask_root, seq_masks.get(cls))
            channels[i] = arr
            valid[i] = ok
        return channels, valid

    def _stack_ax_masks(self, study):
        H, W = self.img_size
        channels = np.zeros((len(LEVELS), H, W), dtype=np.uint8)
        valid = np.zeros(len(LEVELS), dtype=bool)
        for i, lvl in enumerate(LEVELS):
            arr, ok = self._load_mask(self.ax_mask_root,
                                      study["ax_by_level"][lvl]["mask"])
            channels[i] = arr
            valid[i] = ok
        return channels, valid

    @staticmethod
    def _zscore(arr):
        return (arr - arr.mean()) / (arr.std() + 1e-8)

    def __getitem__(self, index):
        study = self.studies[index]

        sag_img = self._load_img(study["sag_img"])
        ax_imgs = [self._load_img(p) for p in study["ax_imgs"]]
        sag_masks, sag_valid = self._stack_sag_masks(study)
        ax_masks,  ax_valid  = self._stack_ax_masks(study)

        if self.sag_tf is not None:
            kwargs = {"image": sag_img}
            for i, m in enumerate(sag_masks):
                kwargs[f"mask{i}"] = m
            aug = self.sag_tf(**kwargs)
            sag_img = aug["image"]
            sag_masks = np.stack([aug[f"mask{i}"]
                                  for i in range(len(self.sag_classes))], axis=0)

        if self.ax_tf is not None:
            aug = self.ax_tf(
                image=ax_imgs[0], image1=ax_imgs[1], image2=ax_imgs[2],
                mask=ax_masks[0], mask1=ax_masks[1], mask2=ax_masks[2])
            ax_imgs = [aug["image"], aug["image1"], aug["image2"]]
            ax_masks = np.stack([aug["mask"], aug["mask1"], aug["mask2"]], axis=0)

        return {
            "sag_x":           torch.from_numpy(self._zscore(sag_img)).unsqueeze(0).float(),
            "sag_mask":        torch.from_numpy(sag_masks).float(),
            "sag_class_valid": torch.from_numpy(sag_valid),
            "ax_stack_x":      torch.from_numpy(np.stack(
                                   [self._zscore(x) for x in ax_imgs], axis=0
                               )).float().unsqueeze(1),           # [L, 1, H, W]
            "ax_masks":        torch.from_numpy(ax_masks).float(),
            "ax_mask_valid":   torch.from_numpy(ax_valid),
            "labels":          torch.from_numpy(study["labels"]).float(),
            "patient_id":      study["patient_id"],
        }
# %% [markdown]
# ## 12. Training loop
#
# Seeded, stratified split, best-checkpoint saving, eval on best model.
# Adjust `WITH_SEGMENTATION` based on §7 probes and §8 coverage report.

# %%
from torch.utils.data import DataLoader

# Seeding for reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Pick segmentation mode from what actually exists on disk
WITH_SEGMENTATION = "both" if (
    MASK_MANIFEST_CSV.is_file() and sag_primary.height > 0
) else ("axial_only" if MASK_MANIFEST_CSV.is_file() else
        "sagittal_only" if sag_primary.height > 0 else "none")
print(f"Segmentation mode: {WITH_SEGMENTATION}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_studies, val_studies = build_patient_studies(
    STUDIES_JSON, val_size=VAL_SIZE, seed=SEED, stratify_on_lss=True)
print(f"Train patients: {len(train_studies)}  Val patients: {len(val_studies)}")

train_ds = CompleteLumbarStudyDataset(
    train_studies,
    image_root=EXTRACTION_ROOT,
    sag_mask_root=SAG_MASK_ROOT,
    ax_mask_root=AX_MASK_ROOT,
    img_size=IMAGE_SIZE, is_train=True,
)
val_ds = CompleteLumbarStudyDataset(
    val_studies,
    image_root=EXTRACTION_ROOT,
    sag_mask_root=SAG_MASK_ROOT,
    ax_mask_root=AX_MASK_ROOT,
    img_size=IMAGE_SIZE, is_train=False,
)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

in_channels = 3 if _PILImage.open(EXTRACTION_ROOT / studies[0]["sag_img"]).mode == "RGB" else 1
ax_classes = 1   # adjust if §7 probe showed multi-class
model = PatientLumbarMTL(
    encoder_name="resnet34",
    in_channels=in_channels,
    sag_classes=len(MASK_CLASSES),
    ax_classes=ax_classes,
    segmentation=WITH_SEGMENTATION,
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
pos_weights = compute_pos_weights(train_studies, device)
print(f"pos_weights:\n{pos_weights.cpu().numpy().round(2)}")

best_score, best_epoch = -1.0, -1
for epoch in range(1, EPOCHS + 1):
    train_loss = train_one_epoch(model, train_loader, optimizer, device,
                                 pos_weight=pos_weights)
    stats = validate_epoch(model, val_loader, device)
    scheduler.step()

    score = stats["composite_score"]
    improved = score > best_score
    mark = " *" if improved else ""

    line = (f"Epoch {epoch:02d} | train={train_loss:.4f} | score={score:.4f}{mark} "
            f"| path_bce={stats['pathology']['bce']:.4f}")
    if stats["sag_dice"] is not None:
        line += f" | sag_dice={stats['sag_dice']:.3f}"
    if stats["ax_dice"] is not None:
        line += f" | ax_dice={stats['ax_dice']:.3f}"
    print(line)

    if improved:
        best_score, best_epoch = score, epoch
        torch.save(model.state_dict(), CHECKPOINT)

print(f"\nBest epoch: {best_epoch}  |  composite_score = {best_score:.4f}")
print(f"Checkpoint: {CHECKPOINT}")
# %% [markdown]
# ## 13. Inference — load best checkpoint, visualize one patient
#
# Prints label vector + overlay predictions on the extracted images.

# %%
import matplotlib.pyplot as plt

if not Path(CHECKPOINT).is_file():
    raise FileNotFoundError(f"No checkpoint at {CHECKPOINT}; run §12 first.")

state = torch.load(CHECKPOINT, map_location=device, weights_only=True)
model.load_state_dict(state)
model.eval()


def summarize_labels(study):
    return {
        lvl: dict(zip(TARGETS, study["labels"][i].astype(int).tolist()))
        for i, lvl in enumerate(LEVELS)
    }


@torch.no_grad()
def visualize_patient(model, study, dataset, device, save_path=None):
    """Overlay predictions on the raw images for one patient."""
    item = dataset[dataset.studies.index(study)]
    sag_x = item["sag_x"].unsqueeze(0).to(device)
    ax_x  = item["ax_stack_x"].unsqueeze(0).to(device)

    sag_seg, ax_seg, path_logits = model(sag_x, ax_x)
    path_probs = torch.sigmoid(path_logits)[0].cpu().numpy()

    n_cols = 1 + len(LEVELS)
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4.5))

    # Sagittal
    sag_img = item["sag_x"][0].cpu().numpy()
    axes[0].imshow(sag_img, cmap="gray")
    if sag_seg is not None:
        # Overlay first annotated channel
        cls_idx = int(item["sag_class_valid"].nonzero().flatten()[0]) \
            if item["sag_class_valid"].any() else None
        if cls_idx is not None:
            mask = torch.sigmoid(sag_seg[0, cls_idx]).cpu().numpy() > 0.5
            axes[0].imshow(np.where(mask, 1, np.nan), cmap="Reds", alpha=0.4)
            axes[0].set_title(f"Sag ({MASK_CLASSES[cls_idx]})")
        else:
            axes[0].set_title("Sag (no GT mask)")
    else:
        axes[0].set_title("Sag")
    axes[0].axis("off")

    # Axial per level
    for i, lvl in enumerate(LEVELS):
        ax_img = item["ax_stack_x"][i, 0].cpu().numpy()
        axes[i + 1].imshow(ax_img, cmap="gray")
        if ax_seg is not None:
            mask = torch.sigmoid(
                ax_seg[0, i].squeeze()).cpu().numpy() > 0.5
            axes[i + 1].imshow(np.where(mask, 1, np.nan), cmap="Reds", alpha=0.4)
        probs = path_probs[i]
        axes[i + 1].set_title(
            f"{lvl}\nH={probs[0]:.2f} LSS={probs[1]:.2f} B={probs[2]:.2f}")
        axes[i + 1].axis("off")

    fig.suptitle(f"Patient {study['patient_id']}", fontweight="bold")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"Saved {save_path}")
    plt.show()


target = val_studies[0]
print("Ground truth labels:")
for lvl, vals in summarize_labels(target).items():
    print(f"  {lvl}: {vals}")
visualize_patient(model, target, val_ds, device,
                  save_path=f"val_patient_{target['patient_id']}.png")