#!/usr/bin/env python3
"""
Generate a dataset validation report for Task101_Knee3D in nnU-Net format.

The report is intentionally minimal and machine-readable so it can be uploaded
to S3 and consumed by MLOps before training.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import nibabel as nib
import numpy as np

EXPECTED_LABELS = {
    "0": "background",
    "1": "femur",
    "2": "tibia",
    "3": "patella",
    "4": "femoral_cartilage",
    "5": "tibial_cartilage",
    "6": "fibula",
    "7": "ACL",
    "8": "PCL",
    "9": "LEL",
    "10": "LIL",
    "11": "internal_meniscus",
    "12": "external_meniscus",
}

CASE_IMAGE_RE = re.compile(r"^knee3d_\d{3}_0000\.nii\.gz$")
CASE_LABEL_RE = re.compile(r"^knee3d_\d{3}\.nii\.gz$")


def _load_json(path: Path) -> dict:
    with path.open() as fh:
        return json.load(fh)


def _load_mapping_count(path: Path) -> int | None:
    if not path.exists():
        return None
    with path.open(newline="") as fh:
        return sum(1 for _ in csv.DictReader(fh))


def _extract_case_id_from_image_name(name: str) -> str:
    return name.removesuffix("_0000.nii.gz")


def _extract_case_id_from_label_name(name: str) -> str:
    return name.removesuffix(".nii.gz")


def _scan_training_cases(dataset_dir: Path, dataset_json: dict) -> tuple[list[str], list[str], list[str], list[int], list[int]]:
    errors: list[str] = []
    warnings: list[str] = []
    unique_labels_present: set[int] = set()
    image_shapes: list[int] = []
    label_shapes: list[int] = []

    for item in dataset_json.get("training", []):
        image_rel = item["image"].replace("./", "")
        label_rel = item["label"].replace("./", "")
        image_path = dataset_dir / image_rel
        label_path = dataset_dir / label_rel

        image_name = image_path.name
        label_name = label_path.name

        if not CASE_IMAGE_RE.match(image_name):
            errors.append(f"Invalid image filename: {image_name}")
            continue
        if not CASE_LABEL_RE.match(label_name):
            errors.append(f"Invalid label filename: {label_name}")
            continue

        if _extract_case_id_from_image_name(image_name) != _extract_case_id_from_label_name(label_name):
            errors.append(f"Mismatched case IDs for image/label pair: {image_name} vs {label_name}")
            continue

        if not image_path.exists():
            errors.append(f"Missing image file: {image_rel}")
            continue
        if not label_path.exists():
            errors.append(f"Missing label file: {label_rel}")
            continue

        image_nifti = nib.load(str(image_path))
        label_nifti = nib.load(str(label_path))

        image_shape = tuple(int(v) for v in image_nifti.shape)
        label_shape = tuple(int(v) for v in label_nifti.shape)
        image_shapes.append(int(np.prod(image_shape)))
        label_shapes.append(int(np.prod(label_shape)))

        if image_shape != label_shape:
            errors.append(
                f"Shape mismatch for {image_name}: image {image_shape} vs label {label_shape}"
            )

        label_values = np.unique(np.asanyarray(label_nifti.dataobj).astype(np.int16, copy=False))
        invalid_values = [int(v) for v in label_values if str(int(v)) not in EXPECTED_LABELS]
        if invalid_values:
            errors.append(f"Unexpected label values in {label_name}: {invalid_values}")
        unique_labels_present.update(int(v) for v in label_values)

        if len(label_values) == 1 and int(label_values[0]) == 0:
            warnings.append(f"Label file contains background only: {label_name}")

    return errors, warnings, sorted(unique_labels_present), image_shapes, label_shapes


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate validation_report.json for Task101_Knee3D")
    parser.add_argument(
        "--dataset-dir",
        required=True,
        help="Path to the nnU-Net dataset directory (e.g. /tmp/Task101_Knee3D)",
    )
    parser.add_argument(
        "--split-file",
        default=None,
        help="Optional split file path (default: <dataset-dir>/split-v1.json)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path (default: <dataset-dir>/validation_report.json)",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    dataset_json_path = dataset_dir / "dataset.json"
    mapping_csv_path = dataset_dir / "name_mapping.csv"
    split_path = Path(args.split_file) if args.split_file else dataset_dir / "split-v1.json"
    output_path = Path(args.output) if args.output else dataset_dir / "validation_report.json"

    dataset_json = _load_json(dataset_json_path)
    split_payload = _load_json(split_path) if split_path.exists() else None

    training_entries = dataset_json.get("training", [])
    image_dir = dataset_dir / "imagesTr"
    label_dir = dataset_dir / "labelsTr"
    image_files = sorted(path.name for path in image_dir.glob("*.nii.gz"))
    label_files = sorted(path.name for path in label_dir.glob("*.nii.gz"))

    errors: list[str] = []
    warnings: list[str] = []

    if dataset_json.get("labels") != EXPECTED_LABELS:
        errors.append("dataset.json labels do not match expected Knee3D label definitions")

    if dataset_json.get("numTraining") != len(training_entries):
        errors.append(
            f"dataset.json numTraining={dataset_json.get('numTraining')} does not match training entries={len(training_entries)}"
        )

    if len(image_files) != len(label_files):
        errors.append(f"imagesTr/labelsTr count mismatch: {len(image_files)} vs {len(label_files)}")

    if len(image_files) != len(training_entries):
        errors.append(f"imagesTr count {len(image_files)} does not match dataset.json training count {len(training_entries)}")

    mapping_count = _load_mapping_count(mapping_csv_path)
    if mapping_count is not None and mapping_count != len(training_entries):
        errors.append(f"name_mapping.csv count {mapping_count} does not match dataset.json training count {len(training_entries)}")

    if split_payload:
        split_total = len(split_payload.get("train", [])) + len(split_payload.get("val", []))
        if split_total != len(training_entries):
            errors.append(f"split file total {split_total} does not match dataset.json training count {len(training_entries)}")

    scan_errors, scan_warnings, unique_labels_present, image_voxel_counts, label_voxel_counts = _scan_training_cases(
        dataset_dir,
        dataset_json,
    )
    errors.extend(scan_errors)
    warnings.extend(scan_warnings)

    status = "passed" if not errors else "failed"
    payload = {
        "status": status,
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset_name": dataset_json.get("name", dataset_dir.name),
        "dataset_dir": str(dataset_dir),
        "checks": {
            "dataset_json_exists": dataset_json_path.exists(),
            "imagesTr_exists": image_dir.exists(),
            "labelsTr_exists": label_dir.exists(),
            "name_mapping_exists": mapping_csv_path.exists(),
            "split_exists": split_path.exists(),
        },
        "counts": {
            "dataset_json_num_training": dataset_json.get("numTraining"),
            "dataset_json_training_entries": len(training_entries),
            "imagesTr_files": len(image_files),
            "labelsTr_files": len(label_files),
            "name_mapping_rows": mapping_count,
            "split_train": len(split_payload.get("train", [])) if split_payload else None,
            "split_val": len(split_payload.get("val", [])) if split_payload else None,
        },
        "labels": {
            "expected": EXPECTED_LABELS,
            "present_values": unique_labels_present,
        },
        "shape_stats": {
            "image_voxel_count_min": min(image_voxel_counts) if image_voxel_counts else None,
            "image_voxel_count_max": max(image_voxel_counts) if image_voxel_counts else None,
            "label_voxel_count_min": min(label_voxel_counts) if label_voxel_counts else None,
            "label_voxel_count_max": max(label_voxel_counts) if label_voxel_counts else None,
        },
        "errors": errors,
        "warnings": warnings,
    }

    with output_path.open("w") as fh:
        json.dump(payload, fh, indent=2)

    print(f"Generated validation report: {output_path}")
    print(f"Status: {status}")
    print(f"Errors: {len(errors)}")
    print(f"Warnings: {len(warnings)}")


if __name__ == "__main__":
    main()
