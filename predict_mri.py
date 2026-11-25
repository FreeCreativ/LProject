"""Run a trained lumbar pathology model on one patient's MRI scan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.inference import predict_mri


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Patient directory containing raw series folders or exported series.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/lumbar_pathology.pt"),
        help="Trained checkpoint created by train_dynamic.py.",
    )
    parser.add_argument(
        "--patient-id",
        help="Override the ID inferred from the input directory name.",
    )
    parser.add_argument(
        "--slice-numbers-csv",
        type=Path,
        help="Headerless CSV mapping patient ID to D3, D4, and D5 axial slice indices.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON file for the per-level model scores.",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        help="Inference device; defaults to CUDA when available, otherwise CPU.",
    )
    args = parser.parse_args()

    result = predict_mri(
        args.input,
        args.checkpoint,
        patient_id=args.patient_id,
        slice_numbers_csv=args.slice_numbers_csv,
        output_json=args.output,
        device=args.device,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
