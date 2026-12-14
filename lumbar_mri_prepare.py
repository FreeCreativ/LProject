# %% [markdown]
# # Lumbar MRI Dataset Preparation
#
# Builds:
#   1. `data/valid_samples_manifest.csv` — one row per (patient_id, series_name).
#   2. `data/prepared/mri/manifest.csv` — one row per exported PNG.
#   3. `data/mask_manifest.csv` — axial mask index from Ground_Truth_Label.
#   4. `data/studies.json` — one self-describing object per patient.
#
# ## Portability contract
#
# | File | Path field | Relative to |
# |---|---|---|
# | `valid_samples_manifest.csv` | *(none)* | — |
# | `manifest.csv` | `dicom_root` | CWD (project root) |
# | `manifest.csv` | `source` | `dicom_root` |
# | `manifest.csv` | `filename` | the file's `canonical_series` dir under `EXTRACTION_ROOT` |
# | `mask_manifest.csv` | `mask_path` | `LABEL_IMAGES_ROOT` |
# | `studies.json` | `sag_img`, `sag_imgs[*]`, `ax_by_level.*.img` | `EXTRACTION_ROOT` |
# | `studies.json` | `ax_by_level.*.mask` | `LABEL_IMAGES_ROOT` |
# | `studies.json` | `sag_masks_by_seq.*.*` | `LABELED_IMAGES_ROOT` |
#
# ## Inputs assumed
#
# - Raw DICOMs at `data/mri/<patient>/<series>/`.
# - `data/data_labels/SlicesNumbers.csv`, `data/data_labels/labels.csv`.
# - Axial masks: `Ground_Truth_Label/05_Final_Ground_Truth_Data/Label_Images/L1_<pid>_D<n>.png`.
# - Sagittal masks: `Multi-Disorder Annotations for Lumbar Spine Mid-Sagittal Images/`
#   `Multi-Disorder Annotations for Lumbar Spine Mid-Sagittal Images/labeled_images/<class>/Sagittal_<pid>_<T1|T2>_mask.png`.

# %%
import csv
import json
import re
from collections import Counter
from pathlib import Path, PurePosixPath

import polars as pl
import torch

from process import DISC_LEVELS, TARGET_FOLDERS, extract_from_manifest

ROOT_PATH      = Path(".")
CLEAN_BASE     = ROOT_PATH / "data" / "mri"
UNCLEANED_BASE = ROOT_PATH / "01_MRI_Data"
OUT            = ROOT_PATH / "data" / "valid_samples_manifest.csv"
PATIENT_RE     = re.compile(r"^\d{4}$")


# %%
def is_series_dir(d: Path) -> bool:
    try:
        return any(f.is_file() for f in d.iterdir())
    except PermissionError:
        return False


def scan_clean(base: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for pid_dir in sorted(base.iterdir()):
        if not pid_dir.is_dir() or not PATIENT_RE.match(pid_dir.name):
            continue
        for series in sorted(pid_dir.iterdir()):
            if series.is_dir() and is_series_dir(series):
                rows.append({"patient_id": pid_dir.name, "series_name": series.name})
    return rows


if not CLEAN_BASE.is_dir():
    raise FileNotFoundError(
        f"Missing clean MRI base: {CLEAN_BASE.as_posix()}. Expected "
        f"{(CLEAN_BASE / '<4-digit-patient>/<series>/<files>').as_posix()}."
    )
rows = scan_clean(CLEAN_BASE)

skipped = [
    p.name for p in CLEAN_BASE.iterdir()
    if p.is_dir() and not PATIENT_RE.match(p.name)
]
if skipped:
    print(f"[WARN] Skipped {len(skipped)} non-4-digit folders: {skipped[:10]}")

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["patient_id", "series_name"])
    w.writeheader()
    w.writerows(rows)

print(
    f"Manifest written: {OUT.as_posix()}  ({len(rows)} series across "
    f"{len({r['patient_id'] for r in rows})} patients)"
)


# %%
MRI_ROOT            = ROOT_PATH / "data" / "mri"
SLICE_MAP_CSV       = ROOT_PATH / "data" / "data_labels" / "SlicesNumbers.csv"
SOURCE_LABELS_CSV   = ROOT_PATH / "data" / "data_labels" / "labels.csv"
EXTRACTION_ROOT     = ROOT_PATH / "data" / "prepared" / "mri"
EXTRACTION_MANIFEST = EXTRACTION_ROOT / "manifest.csv"

AX_MASK_ROOT = (
    ROOT_PATH
    / "Ground_Truth_Label"
    / "05_Final_Ground_Truth_Data"
    / "Label_Images"
)
MASK_MANIFEST_CSV = ROOT_PATH / "data" / "mask_manifest.csv"

SAG_MASK_ROOT = (
    ROOT_PATH
    / "Multi-Disorder Annotations for Lumbar Spine Mid-Sagittal Images"
    / "Multi-Disorder Annotations for Lumbar Spine Mid-Sagittal Images"
    / "labeled_images"
)
SAG_MISSING_CSV = ROOT_PATH / "data" / "missing_sag_masks.csv"

STUDIES_JSON = ROOT_PATH / "data" / "studies.json"

RUN_DICOM_EXTRACTION = True  # set False after first successful run

print(f"Repository:          {ROOT_PATH.as_posix()}")
print(f"Raw MRI:             {MRI_ROOT.is_dir()}")
print(f"Slice map:           {SLICE_MAP_CSV.is_file()}")
print(f"Source labels:       {SOURCE_LABELS_CSV.is_file()}")
print(f"Extraction manifest: {EXTRACTION_MANIFEST.is_file()}")
print(f"Axial masks:         {AX_MASK_ROOT.is_dir()}")
print(f"Sagittal masks:      {SAG_MASK_ROOT.is_dir()}")


# %%
if RUN_DICOM_EXTRACTION:
    if EXTRACTION_MANIFEST.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {EXTRACTION_MANIFEST.as_posix()}. "
            "Delete it or set RUN_DICOM_EXTRACTION = False."
        )
    if EXTRACTION_ROOT.exists() and any(EXTRACTION_ROOT.rglob("*.png")):
        raise RuntimeError(
            f"{EXTRACTION_ROOT.as_posix()} contains PNGs but no manifest. "
            "Delete it before re-extracting."
        )
    if not MRI_ROOT.is_dir():
        raise NotADirectoryError(MRI_ROOT.as_posix())
    if not SLICE_MAP_CSV.is_file():
        raise FileNotFoundError(SLICE_MAP_CSV.as_posix())
    if not OUT.is_file():
        raise FileNotFoundError(OUT.as_posix())

    extraction_counts = extract_from_manifest(
        dicom_root=MRI_ROOT.as_posix(),
        manifest_csv=OUT.as_posix(),
        out_dir=EXTRACTION_ROOT.as_posix(),
        slices_csv=SLICE_MAP_CSV.as_posix(),
        verbose=False,
    )

    # Ensure manifest.csv includes `dicom_root` (relative to CWD) and `disc_id`
    # expected by downstream `build_studies_json` and portability checks.
    if EXTRACTION_MANIFEST.is_file():
        m_df = pl.read_csv(EXTRACTION_MANIFEST, infer_schema=False)
        rel_root = MRI_ROOT.as_posix().lstrip("./") or "."
        if "dicom_root" not in m_df.columns:
            m_df = m_df.with_columns(pl.lit(rel_root).alias("dicom_root"))
        if "disc_id" not in m_df.columns and "disc_level" in m_df.columns:
            m_df = m_df.with_columns(pl.col("disc_level").alias("disc_id"))
        m_df.write_csv(EXTRACTION_MANIFEST)

    total_saved = sum(extraction_counts.values())
    print(f"Exported {total_saved} PNGs → {EXTRACTION_ROOT.as_posix()} ({extraction_counts})")
elif not EXTRACTION_MANIFEST.is_file():
    raise FileNotFoundError(
        f"Missing {EXTRACTION_MANIFEST.as_posix()}. Set RUN_DICOM_EXTRACTION = True."
    )
else:
    print(f"Using existing export at {EXTRACTION_ROOT.as_posix()}.")


# %%
_AX_MASK_RE = re.compile(r"^L(\d+)_(\d{4})_D([3-5])\.png$", re.IGNORECASE)


def build_mask_manifest_axial(root: Path, out_csv: Path) -> pl.DataFrame:
    if not root.is_dir():
        raise FileNotFoundError(root.as_posix())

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
            "disc_level": {"3": "L3-L4", "4": "L4-L5", "5": "L5-S1"}[m.group(3)],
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
            f"(likely L1_/L2_ annotator variants). First: {dupes.head(3).to_dicts()}"
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(out_csv)
    print(f"Wrote {out_csv.as_posix()}  ({df.height} rows)")
    print(f"  Patients: {df['patient_id'].n_unique()}")
    print(f"  Prefixes: {sorted(df['prefix'].unique().to_list())}")
    for r in df.group_by("disc_level").len().sort("disc_level").iter_rows(named=True):
        print(f"  {r['disc_level']:6s}  {r['len']}")
    return df


mask_manifest_ax = build_mask_manifest_axial(AX_MASK_ROOT, MASK_MANIFEST_CSV)


# %%
CANONICAL_CLASSES = ("DDD", "LDB", "Normal IVD", "SS", "Spondylolisthesis", "TDB")
_CLASS_ORDER = {c: i for i, c in enumerate(CANONICAL_CLASSES)}

_SAG_FNAME_RE = re.compile(
    r"^Sagittal_(\d{4})_(T[12])(?:_([A-Za-z0-9]+))?_mask\.png$", re.IGNORECASE
)


def _canonical_class(folder_name: str) -> str | None:
    m = re.search(r"\(([A-Z0-9]+)\)", folder_name)
    if m and m.group(1) in CANONICAL_CLASSES:
        return m.group(1)
    s = folder_name.strip()
    return s if s in CANONICAL_CLASSES else None


def scan_sagittal_masks(root: Path) -> pl.DataFrame:
    if not root.is_dir():
        raise FileNotFoundError(
            f"Sagittal mask root missing: {root.as_posix()}. "
            "Windows zips often double-nest the same folder name."
        )
    rows, bad_names, bad_classes = [], [], set()
    for path in root.rglob("Sagittal_*_mask.png"):
        cls = _canonical_class(path.parent.name)
        if cls is None:
            bad_classes.add(path.parent.name)
            cls = f"<unclassified:{path.parent.name}>"
        m = _SAG_FNAME_RE.match(path.name)
        if not m:
            bad_names.append(path.relative_to(root).as_posix())
            continue
        rows.append({
            "class": cls,
            "patient_id": m.group(1),
            "sequence": m.group(2).upper(),
            "variant": m.group(3),
            "filename": path.name,
            "rel_path": path.relative_to(root).as_posix(),
        })
    df = pl.from_dicts(rows) if rows else pl.DataFrame(schema={
        "class": pl.String, "patient_id": pl.String, "sequence": pl.String,
        "variant": pl.String, "filename": pl.String, "rel_path": pl.String,
    })
    print(f"Scanned: {root.as_posix()}")
    print(f"  Files: {df.height}  Patients: {df['patient_id'].n_unique()}")
    print(f"  Classes: {sorted(df['class'].unique().to_list())}")
    if bad_classes:
        print(f"  [WARN] Non-canonical class folders: {sorted(bad_classes)}")
    if bad_names:
        print(f"  [WARN] {len(bad_names)} filenames don't match pattern")
    return df


sag_masks_all = scan_sagittal_masks(SAG_MASK_ROOT)
sag_primary   = sag_masks_all.filter(pl.col("variant").is_null())
sag_variants  = sag_masks_all.filter(pl.col("variant").is_not_null())


def cohort_pairs() -> pl.DataFrame:
    if EXTRACTION_MANIFEST.is_file():
        src = pl.read_csv(EXTRACTION_MANIFEST, infer_schema=False)
        src = src.filter(pl.col("canonical_series").str.contains("_SAG"))
        src = src.with_columns(
            pl.col("patient_id").cast(pl.String).str.zfill(4),
            pl.when(pl.col("canonical_series").str.contains("T1"))
              .then(pl.lit("T1")).otherwise(pl.lit("T2")).alias("sequence"),
        )
    else:
        src = pl.read_csv(OUT, infer_schema=False)
        src = src.filter(pl.col("series_name").str.contains("SAG"))
        src = src.with_columns(
            pl.col("patient_id").cast(pl.String).str.zfill(4),
            pl.when(pl.col("series_name").str.contains("T1"))
              .then(pl.lit("T1")).otherwise(pl.lit("T2")).alias("sequence"),
        )
    return src.select("patient_id", "sequence").unique()


cohort = cohort_pairs()
classes_df = pl.DataFrame({"class": list(CANONICAL_CLASSES)})
expected = cohort.join(classes_df, how="cross")
present = (
    sag_primary.select("patient_id", "sequence", "class").unique()
    .with_columns(pl.lit(True).alias("_present"))
)
joined = (
    expected
    .join(present, on=["patient_id", "sequence", "class"], how="left")
    .with_columns(pl.col("_present").fill_null(False))
)
missing = joined.filter(~pl.col("_present")).drop("_present")

print(
    f"\n=== Missing (patient, sequence, class) cells: "
    f"{missing.height}/{expected.height} ==="
)
print(
    missing.group_by("class")
    .agg(
        pl.len().alias("n_missing"),
        pl.col("patient_id").n_unique().alias("n_patients"),
    )
    .with_columns(
        pl.col("class").replace_strict(_CLASS_ORDER, return_dtype=pl.Int8).alias("_o")
    )
    .sort("_o").drop("_o")
)

print("\n=== 'Normal IVD' per-patient audit ===")
per_pt = (
    joined.filter(pl.col("class") == "Normal IVD")
    .group_by("patient_id")
    .agg(
        pl.col("_present").sum().alias("n_seqs"),
        pl.col("sequence").filter(pl.col("_present")).alias("seqs"),
    )
    .sort("patient_id")
)
for r in per_pt.iter_rows(named=True):
    tag = "OK  " if r["n_seqs"] == 2 else ("1/2 " if r["n_seqs"] == 1 else "MISS")
    print(f"  {r['patient_id']}  [{tag}]  seqs={r['seqs'] or '—'}")

SAG_MISSING_CSV.parent.mkdir(parents=True, exist_ok=True)
missing.sort("patient_id", "sequence", "class").write_csv(SAG_MISSING_CSV)
print(f"\nWrote {SAG_MISSING_CSV.as_posix()}  ({missing.height} rows).")


# %%
LEVELS         = ("L3-L4", "L4-L5", "L5-S1")
TARGETS        = ("herniation", "lss", "bulge")
YESNO          = {"yes": 1.0, "no": 0.0}
_SLUG          = {lvl: lvl.replace("-", "_") for lvl in LEVELS}
_DISC_TO_LEVEL = {"D3": "L3-L4", "D4": "L4-L5", "D5": "L5-S1"}
_SEQ_MAP       = {"T1": "T1_TSE_SAG", "T2": "T2_TSE_SAG"}


def _load_sag_masks_by_ps(mask_df: pl.DataFrame) -> dict[tuple[str, str], dict[str, str]]:
    """{(pid, sequence): {class: rel_path}} from primary rows."""
    out: dict[tuple[str, str], dict[str, str]] = {}
    for r in mask_df.iter_rows(named=True):
        out.setdefault((r["patient_id"], r["sequence"]), {})[r["class"]] = r["rel_path"]
    return out


def _load_ax_masks(mask_csv: Path) -> dict[tuple[str, str], str]:
    df = pl.read_csv(mask_csv, infer_schema=False).with_columns(
        pl.col("patient_id").cast(pl.String).str.zfill(4)
    )
    return {
        (r["patient_id"], r["disc_level"]): r["mask_path"]
        for r in df.iter_rows(named=True)
    }


def build_studies_json(
    extraction_manifest: Path = EXTRACTION_MANIFEST,
    source_labels:       Path = SOURCE_LABELS_CSV,
    ax_mask_csv:         Path = MASK_MANIFEST_CSV,
    sag_mask_df:         pl.DataFrame = sag_primary,
    out_json:            Path = STUDIES_JSON,
) -> list[dict]:
    if not extraction_manifest.is_file():
        raise FileNotFoundError(extraction_manifest.as_posix())
    if not source_labels.is_file():
        raise FileNotFoundError(source_labels.as_posix())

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
          .replace_strict(_DISC_TO_LEVEL, default=None).alias("disc_level"),
        pl.concat_str(
            [pl.col("canonical_series"), pl.col("filename")],
            separator="/",
        ).alias("image_path"),
    )
    if manifest.filter(pl.col("view").is_null()).height:
        raise ValueError("Some manifest rows could not be classified.")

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

    axial_wide = (
        manifest
        .filter((pl.col("view") == "axial") & pl.col("disc_level").is_not_null())
        .sort(["patient_id", "disc_level", "canonical_series"], descending=[False, False, True])
        .group_by("patient_id", "disc_level", maintain_order=True)
        .agg(pl.col("image_path").first())
        .pivot(values="image_path", index="patient_id", on="disc_level", aggregate_function="first")
        .rename({lvl: f"ax_{_SLUG[lvl]}" for lvl in LEVELS})
    )

    labels_wide = labels.pivot(
        values=list(TARGETS), index="patient_id", on="disc_level", aggregate_function="first"
    )

    sag_agg = (
        manifest.filter(pl.col("view") == "sagittal")
        .with_columns(pl.col("canonical_series").str.contains("T2").alias("_is_t2"))
        .sort(["patient_id", "_is_t2"], descending=[False, True])
        .group_by("patient_id", maintain_order=True)
        .agg(
            pl.col("image_path").alias("sag_imgs"),
            pl.col("image_path").first().alias("sag_img"),
        )
    )

    joined = (
        axial_wide
        .join(labels_wide, on="patient_id", how="inner")
        .join(sag_agg, on="patient_id", how="inner")
    )
    keep = joined.filter(
        pl.all_horizontal(*[pl.col(f"ax_{_SLUG[l]}").is_not_null() for l in LEVELS])
        & pl.all_horizontal(*[pl.col(f"{t}_{l}").is_not_null() for t in TARGETS for l in LEVELS])
    ).sort("patient_id")

    ax_masks = _load_ax_masks(ax_mask_csv) if ax_mask_csv.is_file() else {}
    sag_masks_lu = _load_sag_masks_by_ps(sag_mask_df)

    studies = []
    for r in keep.iter_rows(named=True):
        pid = r["patient_id"]
        studies.append({
            "patient_id": pid,
            "sag_img": r["sag_img"],
            "sag_imgs": list(r["sag_imgs"]),
            "sag_masks_by_seq": {
                _SEQ_MAP[seq]: sag_masks_lu.get((pid, seq), {})
                for seq in ("T1", "T2")
            },
            "ax_by_level": {
                lvl: {
                    "img": r[f"ax_{_SLUG[lvl]}"],
                    "mask": ax_masks.get((pid, lvl)),
                }
                for lvl in LEVELS
            },
            "labels": {
                lvl: {
                    "herniation": r[f"herniation_{lvl}"],
                    "lss": r[f"lss_{lvl}"],
                    "bulge": r[f"bulge_{lvl}"],
                }
                for lvl in LEVELS
            },
        })

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(studies, indent=2))

    n_ax_any = sum(
        1 for s in studies if any(s["ax_by_level"][lvl]["mask"] is not None for lvl in LEVELS)
    )
    n_ax_full = sum(
        1 for s in studies if all(s["ax_by_level"][lvl]["mask"] is not None for lvl in LEVELS)
    )
    n_sag_any = sum(
        1 for s in studies
        if any(v for seq in s["sag_masks_by_seq"].values() for v in seq.values())
    )

    balance = Counter()
    for s in studies:
        for lvl in LEVELS:
            for t in TARGETS:
                balance[t] += int(s["labels"][lvl][t] > 0.5)

    print(f"Patients kept:               {len(studies)}")
    print(f"  with axial mask (any level): {n_ax_any}")
    print(f"  with axial mask (all 3):     {n_ax_full}")
    print(f"  with ≥1 sagittal mask:       {n_sag_any}")
    print(f"Wrote {out_json.as_posix()}")
    print(f"Positive label counts:       {dict(balance)}")
    return studies


build_studies_json()


# %%
studies = json.loads(STUDIES_JSON.read_text())
if not studies:
    raise ValueError(f"{STUDIES_JSON.as_posix()} is empty.")


def _assert_relative(value: str, label: str) -> None:
    if not value:
        return
    if PurePosixPath(value).is_absolute() or ":" in value or value.startswith("\\"):
        raise ValueError(f"{label}: non-portable path {value!r}")


missing_refs = []
for s in studies:
    pid = s["patient_id"]
    img_rels = [s["sag_img"], *s["sag_imgs"]]
    img_rels += [s["ax_by_level"][lvl]["img"] for lvl in LEVELS]
    for rel in img_rels:
        _assert_relative(rel, f"{pid}.img")
        if not (EXTRACTION_ROOT / Path(rel)).is_file():
            missing_refs.append((pid, "img", rel))

    for seq, per_class in s["sag_masks_by_seq"].items():
        for cls, rel in per_class.items():
            if rel is None:
                continue
            _assert_relative(rel, f"{pid}.sag_mask.{seq}.{cls}")
            if not (SAG_MASK_ROOT / Path(rel)).is_file():
                missing_refs.append((pid, "sag_mask", rel))

    for lvl in LEVELS:
        rel = s["ax_by_level"][lvl]["mask"]
        if rel is None:
            continue
        _assert_relative(rel, f"{pid}.ax_mask.{lvl}")
        if not (AX_MASK_ROOT / Path(rel)).is_file():
            missing_refs.append((pid, "ax_mask", rel))

if missing_refs:
    raise FileNotFoundError(
        f"{len(missing_refs)} referenced files missing; first 5: {missing_refs[:5]}"
    )

for s in studies:
    assert set(s["ax_by_level"]) == set(LEVELS), s["patient_id"]
    assert set(s["labels"]) == set(LEVELS), s["patient_id"]
    assert len(s["sag_imgs"]) == 2, s["patient_id"]
    assert s["sag_img"] == s["sag_imgs"][0]
    assert "T2_TSE_SAG" in s["sag_img"], s["patient_id"]
    for lvl in LEVELS:
        for t in TARGETS:
            assert s["labels"][lvl][t] in (0.0, 1.0), (
                f"{s['patient_id']}/{lvl}/{t}={s['labels'][lvl][t]}"
            )

with EXTRACTION_MANIFEST.open(newline="", encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        for col in ("dicom_root", "source", "filename"):
            _assert_relative(row.get(col, ""), f"manifest.csv:{col}")

print(f"Validated {len(studies)} patients × 3 levels × 3 targets.")
print("All paths relative and resolvable ✓")


# %%
# Reads labels.csv + studies.json + manifest.csv.
# Produces 3 figures: overview, patient patterns, coverage+split.
# Warnings surface [FAIL]/[WARN] for LSS rarity, level imbalance, all-or-nothing targets.


# %%
# from data_pipeline import build_patient_studies, get_transforms, MASK_CLASSES
# train, val = build_patient_studies("data/studies.json",
#                                     val_size=0.2, seed=42,
#                                     stratify_on_lss=True)