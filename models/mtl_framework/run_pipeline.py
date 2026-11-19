"""Guarded local DICOM export, volume stacking, and MTL runner."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from .architectures import (
    MultimodalMTLModel,
    MultimodalUNetBackbone,
    UNet2DBase,
)
from .data import StackedLumbarDataset
from .encoders import ClinicalBERTEncoder, TabularCSVEncoder
from .tasks import (
    DiscLevelLocalizationTask,
    DiscPathologyClassificationTask,
    SpineSegmentationTask,
)

ROOT = Path(".")
DICOM_ROOT = Path("data") / "DICOM"
EXPORT_ROOT = Path("data") / "prepared" / "case-06"
LABELS_CSV = Path("data") / "labels.csv"
STACK_ROOT = Path("data") / "prepared" / "stack"
SERIES_NAMES = ("T1_TSE_SAG", "T1_TSE_TRA", "T2_TSE_SAG", "T2_TSE_TRA")


def validate_relative_paths() -> Dict[str, bool]:
    """Resolve and report configured paths without creating or changing files."""
    configured = {
        "dicom_source": DICOM_ROOT,
        "export_output": EXPORT_ROOT,
        "patient_labels": LABELS_CSV,
        "volume_output": STACK_ROOT,
    }
    results: Dict[str, bool] = {}
    root = ROOT.resolve()
    print("Configured repository-relative paths:")
    for name, path in configured.items():
        resolved = (root / path).resolve()
        if resolved != root and root not in resolved.parents:
            raise ValueError(f"{name} must remain beneath repository root: {path}")
        exists = resolved.exists()
        results[name] = exists
        print(f"  {path}: {'exists' if exists else 'MISSING'}")
    return results


def load_process_api() -> Dict[str, Any]:
    """Load the repository's process API or fail without substituting formats."""
    try:
        package = importlib.import_module("process")
    except ImportError as error:
        raise RuntimeError(
            "The repository has no importable process package. Cannot reproduce "
            "DICOM export or volume stacking without its actual process APIs."
        ) from error

    api: Dict[str, Any] = {}
    for name in ("preview", "extract", "stack_patient_volumes"):
        function = getattr(package, name, None)
        if not callable(function):
            module_name = "process.extract" if name in ("preview", "extract") else "process.stack"
            try:
                module = importlib.import_module(module_name)
            except ImportError as error:
                raise RuntimeError(
                    f"Could not import {name} from {module_name}; verify the repository API."
                ) from error
            function = getattr(module, name, None)
        if not callable(function):
            raise RuntimeError(f"process.{name} is missing or not callable.")
        api[name] = function
    return api


def call_process_api(
    function: Any,
    values: Mapping[str, Any],
    required_values: Sequence[str],
) -> Any:
    """Call a process API using only parameters confirmed by its signature."""
    signature = inspect.signature(function)
    parameter_aliases = {
        "source_root": (
            "source_root",
            "input_root",
            "source_dir",
            "input_dir",
            "dicom_root",
            "source_path",
            "source",
        ),
        "output_root": (
            "output_root",
            "output_dir",
            "destination",
            "export_root",
            "out_dir",
        ),
        "manifest_csv": (
            "manifest_csv",
            "manifest_path",
            "manifest_file",
            "manifest",
            "csv_path",
        ),
        "labels_csv": (
            "labels_csv",
            "label_csv",
            "labels_path",
            "labels_file",
            "patient_csv",
        ),
        "mode": ("mode",),
        "group_by_series": ("group_by_series",),
        "method": ("method",),
        "image_size": ("image_size",),
    }
    kwargs: Dict[str, Any] = {}
    mapped_values: set[str] = set()
    has_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    for value_name, value in values.items():
        aliases = parameter_aliases.get(value_name, (value_name,))
        matched = next((alias for alias in aliases if alias in signature.parameters), None)
        if matched is not None:
            kwargs[matched] = value
            mapped_values.add(value_name)
        elif has_kwargs:
            kwargs[value_name] = value
            mapped_values.add(value_name)

    unmapped_values = set(required_values).difference(mapped_values)
    if unmapped_values:
        raise RuntimeError(
            f"Process API {signature} cannot accept required configuration "
            f"{sorted(unmapped_values)}; no call was made."
        )

    positional: List[Any] = []
    for parameter in signature.parameters.values():
        if parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
            if parameter.name in kwargs:
                positional.append(kwargs.pop(parameter.name))
            elif parameter.default is inspect.Parameter.empty:
                raise RuntimeError(
                    f"Unsupported positional-only parameter in {signature}; no call was made."
                )

    missing = [
        parameter.name
        for parameter in signature.parameters.values()
        if parameter.default is inspect.Parameter.empty
        and parameter.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        and parameter.name not in kwargs
        and parameter.kind != inspect.Parameter.POSITIONAL_ONLY
    ]
    if missing:
        raise RuntimeError(
            f"Unsupported process API signature {signature}; unmapped required "
            f"parameter(s): {missing}. No call was made."
        )
    return function(*positional, **kwargs)


def print_safe_preview_summary(result: Any) -> None:
    """Print non-sensitive preview counts and requested identifiers if returned."""
    if result is None:
        print("process.preview returned no summary object; see its local output.")
        return
    fields = ("accepted", "rejected", "patient_ids", "missing_series")
    if isinstance(result, Mapping):
        summary = {field: result[field] for field in fields if field in result}
    else:
        summary = {
            field: getattr(result, field)
            for field in fields
            if hasattr(result, field)
        }
    if summary:
        print("Preview summary:")
        print(json.dumps(summary, indent=2, default=str))
    else:
        print(
            "Preview completed. Returned summary type:",
            type(result).__name__,
            "(not serialized to avoid accidental PHI disclosure).",
        )


def require_source_and_labels(stage: str) -> None:
    """Require real source/labels for operations that consume them."""
    if stage in ("preview", "export", "stack", "all") and not DICOM_ROOT.is_dir():
        raise FileNotFoundError(f"DICOM source directory not found: {DICOM_ROOT}")
    if stage in ("stack", "train", "all") and not LABELS_CSV.is_file():
        raise FileNotFoundError(
            f"Patient labels CSV not found: {LABELS_CSV}; it must contain patient_id."
        )


def guard_output(path: Path, confirm_overwrite: bool) -> None:
    """Prevent accidental writes into an existing export directory."""
    if path.exists() and not confirm_overwrite:
        raise FileExistsError(
            f"Output already exists: {path}. No files were changed. "
            "Inspect it or pass --confirm-overwrite only if replacement is intended."
        )


def run_preview(api: Mapping[str, Any]) -> Any:
    """Run the repository preview against the correct DICOM source root."""
    print(f"Running process.preview on {DICOM_ROOT} before export.")
    result = call_process_api(
        api["preview"],
        {"source_root": DICOM_ROOT},
        required_values=("source_root",),
    )
    print_safe_preview_summary(result)
    return result


def run_export(api: Mapping[str, Any], confirm_overwrite: bool) -> None:
    """Export grouped DICOM PNGs with the repository's existing extractor."""
    guard_output(EXPORT_ROOT, confirm_overwrite)
    result = call_process_api(
        api["extract"],
        {
            "source_root": DICOM_ROOT,
            "output_root": EXPORT_ROOT,
            "mode": "dicom_png",
            "group_by_series": True,
        },
        required_values=("source_root", "output_root", "mode", "group_by_series"),
    )
    print_safe_preview_summary(result)
    png_count = sum(1 for _ in EXPORT_ROOT.rglob("*.png"))
    manifests = sorted(EXPORT_ROOT.rglob("manifest.csv"))
    print(f"PNG files written: {png_count}")
    print("Manifest paths:")
    for manifest in manifests:
        print(f"  {manifest}")


def run_stacking(
    api: Mapping[str, Any],
    confirm_overwrite: bool,
    method: str,
    image_size: int,
) -> None:
    """Stack each recognized series separately using its series manifest."""
    for series in SERIES_NAMES:
        input_dir = EXPORT_ROOT / series
        manifest = input_dir / "manifest.csv"
        if not input_dir.is_dir() or not manifest.is_file():
            raise FileNotFoundError(
                f"Expected recognized series and manifest before stacking: {manifest}"
            )
        output_dir = STACK_ROOT / series
        guard_output(output_dir, confirm_overwrite)
        call_process_api(
            api["stack_patient_volumes"],
            {
                "manifest_csv": manifest,
                "labels_csv": LABELS_CSV,
                "output_root": output_dir,
                "method": method,
                "image_size": image_size,
            },
            required_values=(
                "manifest_csv",
                "labels_csv",
                "output_root",
                "method",
                "image_size",
            ),
        )
        volume_count = sum(1 for _ in output_dir.rglob("volume.pt"))
        print(f"{series}: wrote {volume_count} volume.pt file(s) under {output_dir}")
        labels_output = output_dir / "labels.csv"
        if labels_output.is_file():
            print(f"{series}: downstream labels at {labels_output}")


def build_model(
    dataset: StackedLumbarDataset,
    context_mode: str,
    base_channels: int = 16,
) -> MultimodalMTLModel:
    """Inject the selected context encoder, U-Net base, and task heads."""
    embedding_dim = base_channels * 16
    if context_mode == "clinical_bert":
        context_encoder = ClinicalBERTEncoder(embed_dim=embedding_dim)
    elif context_mode == "csv_labels":
        context_encoder = TabularCSVEncoder(
            input_dim=dataset.context_dim,
            embed_dim=embedding_dim,
            feature_names=dataset.context_feature_names,
        )
    else:
        raise ValueError(f"Unsupported context mode: {context_mode}")
    backbone = MultimodalUNetBackbone(
        unet=UNet2DBase(in_channels=3, base_channels=base_channels),
        context_encoder=context_encoder,
        num_levels=5,
        attention_heads=4,
    )
    tasks = [
        SpineSegmentationTask(in_channels=base_channels, num_classes=13),
        DiscLevelLocalizationTask(embedding_dim=embedding_dim, num_levels=5),
        DiscPathologyClassificationTask(embedding_dim=embedding_dim, num_levels=5),
    ]
    return MultimodalMTLModel(backbone=backbone, tasks=tasks)


def move_to_device(value: Any, device: torch.device) -> Any:
    """Recursively move tensors while preserving strings and metadata."""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    return value


def compute_split_sizes(
    sample_count: int,
    train_fraction: float,
    eval_fraction: float,
    test_fraction: float,
) -> List[int]:
    """Allocate disjoint non-empty train, validation, and test partitions."""
    fractions = (train_fraction, eval_fraction, test_fraction)
    if sample_count < 3:
        raise ValueError(
            "At least three unique patients are required for non-empty "
            "train, evaluation, and test splits."
        )
    if any(fraction <= 0 or fraction >= 1 for fraction in fractions):
        raise ValueError("Each split fraction must be strictly between zero and one.")
    if abs(sum(fractions) - 1.0) > 1e-8:
        raise ValueError("Train, evaluation, and test fractions must sum to 1.")

    proportional = [sample_count * fraction for fraction in fractions]
    sizes = [int(value) for value in proportional]
    remainder = sample_count - sum(sizes)
    order = sorted(
        range(3),
        key=lambda index: proportional[index] - sizes[index],
        reverse=True,
    )
    for index in order[:remainder]:
        sizes[index] += 1
    for empty_index, count in enumerate(sizes):
        if count == 0:
            donor = max(range(3), key=sizes.__getitem__)
            if sizes[donor] <= 1:
                raise ValueError("Could not allocate all three non-empty data splits.")
            sizes[donor] -= 1
            sizes[empty_index] = 1
    return sizes


def evaluate_model(
    model: MultimodalMTLModel,
    loader: DataLoader,
    device: torch.device,
    split_name: str,
) -> float:
    """Calculate sample-weighted loss without updating model parameters."""
    model.eval()
    total_loss = 0.0
    sample_count = 0
    with torch.no_grad():
        for batch in loader:
            output = model(
                batch["image"].to(device),
                move_to_device(batch["context"], device),
                move_to_device(batch["targets"], device),
            )
            loss = output["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {split_name} loss.")
            batch_size = int(batch["image"].shape[0])
            total_loss += float(loss.cpu()) * batch_size
            sample_count += batch_size
    if sample_count == 0:
        raise RuntimeError(f"The {split_name} split is empty.")
    return total_loss / sample_count


def train_model(
    context_mode: str,
    epochs: int,
    batch_size: int,
    checkpoint_path: Path,
    confirm_overwrite: bool,
    train_fraction: float,
    eval_fraction: float,
    test_fraction: float,
) -> None:
    """Train and evaluate on deterministic, patient-disjoint partitions."""
    guard_output(checkpoint_path, confirm_overwrite)
    dataset = StackedLumbarDataset(
        volume_root=STACK_ROOT,
        labels_csv=LABELS_CSV,
        data_root=ROOT,
        context_mode=context_mode,
    )
    split_lengths = compute_split_sizes(
        len(dataset), train_fraction, eval_fraction, test_fraction
    )
    generator = torch.Generator().manual_seed(7)
    train_set, eval_set, test_set = torch.utils.data.random_split(
        dataset, split_lengths, generator=generator
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(eval_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    train_indices = set(train_set.indices)
    eval_indices = set(eval_set.indices)
    test_indices = set(test_set.indices)
    if (
        train_indices & eval_indices
        or train_indices & test_indices
        or eval_indices & test_indices
    ):
        raise RuntimeError("Patient leakage detected between dataset partitions.")
    print(
        "Patient split sizes: "
        f"train={len(train_set)}, eval={len(eval_set)}, test={len(test_set)}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(dataset, context_mode).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    losses: List[float] = []
    eval_losses: List[float] = []
    for epoch in range(epochs):
        epoch_losses: List[float] = []
        model.train()
        for batch in train_loader:
            output = model(
                batch["image"].to(device),
                move_to_device(batch["context"], device),
                move_to_device(batch["targets"], device),
            )
            loss = output["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite MTL loss; checkpoint not written.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        if not epoch_losses:
            raise RuntimeError(f"No training samples in epoch {epoch + 1}.")
        mean_loss = sum(epoch_losses) / len(epoch_losses)
        losses.append(mean_loss)
        eval_loss = evaluate_model(model, eval_loader, device, "evaluation")
        eval_losses.append(eval_loss)
        print(
            f"Epoch {epoch + 1}/{epochs}: "
            f"train_loss={mean_loss:.6f}, eval_loss={eval_loss:.6f}"
        )

    test_loss = evaluate_model(model, test_loader, device, "test")
    print(f"Held-out test loss: {test_loss:.6f}")

    guard_output(checkpoint_path, confirm_overwrite)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "context_mode": context_mode,
            "context_feature_names": dataset.context_feature_names,
            "series": dataset.series,
            "image_size": dataset.image_size,
            "epoch_losses": losses,
            "eval_losses": eval_losses,
            "test_loss": test_loss,
            "split_sizes": {
                "train": len(train_set),
                "eval": len(eval_set),
                "test": len(test_set),
            },
            "split_seed": 7,
            "split_fractions": {
                "train": train_fraction,
                "eval": eval_fraction,
                "test": test_fraction,
            },
        },
        checkpoint_path,
    )
    print(f"Checkpoint saved: {checkpoint_path}")


def parse_args(arguments: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line options for guarded preparation and training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("preview", "export", "stack", "train", "all"),
        default="preview",
    )
    parser.add_argument(
        "--context-mode",
        choices=("clinical_bert", "csv_labels"),
        default="csv_labels",
    )
    parser.add_argument(
        "--stack-method", choices=("stack", "mean", "median", "max"), default="stack"
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--eval-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints") / "lumbar_mtl.pt"
    )
    parser.add_argument(
        "--confirm-overwrite",
        action="store_true",
        help="Explicitly allow APIs to write into existing output paths.",
    )
    parsed = parser.parse_args(arguments)
    if parsed.epochs < 1 or parsed.batch_size < 1 or parsed.image_size < 1:
        parser.error("epochs, batch-size, and image-size must be positive.")
    if any(
        fraction <= 0 or fraction >= 1
        for fraction in (
            parsed.train_fraction,
            parsed.eval_fraction,
            parsed.test_fraction,
        )
    ):
        parser.error("All split fractions must be strictly between zero and one.")
    if abs(
        parsed.train_fraction + parsed.eval_fraction + parsed.test_fraction - 1.0
    ) > 1e-8:
        parser.error("Train, eval, and test fractions must sum to 1.")
    return parsed


def main(arguments: Optional[Sequence[str]] = None) -> None:
    """Validate local inputs, execute requested repository APIs, and train."""
    args = parse_args(arguments)
    validate_relative_paths()
    require_source_and_labels(args.stage)

    if args.stage in ("preview", "export", "stack", "all"):
        api = load_process_api()
        run_preview(api)
        if args.stage in ("export", "all"):
            run_export(api, args.confirm_overwrite)
        if args.stage in ("stack", "all"):
            run_stacking(
                api, args.confirm_overwrite, args.stack_method, args.image_size
            )
    if args.stage in ("train", "all"):
        if not LABELS_CSV.is_file():
            raise FileNotFoundError(f"Patient label CSV not found: {LABELS_CSV}")
        train_model(
            args.context_mode,
            args.epochs,
            args.batch_size,
            args.checkpoint,
            args.confirm_overwrite,
            args.train_fraction,
            args.eval_fraction,
            args.test_fraction,
        )


if __name__ == "__main__":
    main()
