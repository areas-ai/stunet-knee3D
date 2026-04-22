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
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import boto3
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


class S3Ref(tuple):
    __slots__ = ()

    @property
    def bucket(self) -> str:
        return self[0]

    @property
    def key(self) -> str:
        return self[1]


def _is_s3_path(path: str) -> bool:
    return path.startswith("s3://")


def _parse_s3_uri(s3_uri: str) -> S3Ref:
    parsed = urlparse(s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {s3_uri}")
    return S3Ref((parsed.netloc, parsed.path.lstrip("/")))


def _build_s3_uri(dataset_source: str, relative_path: str) -> str:
    return f"{dataset_source.rstrip('/')}/{relative_path.lstrip('./')}"


def _load_json(path: str, s3_client) -> dict:
    if _is_s3_path(path):
        s3_ref = _parse_s3_uri(path)
        response = s3_client.get_object(Bucket=s3_ref.bucket, Key=s3_ref.key)
        return json.loads(response["Body"].read().decode("utf-8"))
    with Path(path).open() as fh:
        return json.load(fh)


def _load_mapping_count(path: str, s3_client) -> int | None:
    if _is_s3_path(path):
        try:
            s3_ref = _parse_s3_uri(path)
            response = s3_client.get_object(Bucket=s3_ref.bucket, Key=s3_ref.key)
        except s3_client.exceptions.NoSuchKey:
            return None
        return sum(1 for _ in csv.DictReader(response["Body"].read().decode("utf-8").splitlines()))
    local_path = Path(path)
    if not local_path.exists():
        return None
    with local_path.open(newline="") as fh:
        return sum(1 for _ in csv.DictReader(fh))


def _list_local_files(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.glob("*.nii.gz"))


def _list_s3_files(s3_client, dataset_source: str, subdir: str) -> list[str]:
    s3_ref = _parse_s3_uri(_build_s3_uri(dataset_source, subdir))
    paginator = s3_client.get_paginator("list_objects_v2")
    files: list[str] = []
    for page in paginator.paginate(Bucket=s3_ref.bucket, Prefix=s3_ref.key.rstrip("/") + "/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".nii.gz"):
                files.append(Path(key).name)
    return sorted(files)


def _path_exists(path: str, s3_client) -> bool:
    if _is_s3_path(path):
        s3_ref = _parse_s3_uri(path)
        try:
            s3_client.head_object(Bucket=s3_ref.bucket, Key=s3_ref.key)
            return True
        except Exception:
            return False
    return Path(path).exists()


def _download_to_temp(s3_client, s3_uri: str, temp_dir: Path) -> Path:
    s3_ref = _parse_s3_uri(s3_uri)
    local_path = temp_dir / Path(s3_ref.key).name
    s3_client.download_file(s3_ref.bucket, s3_ref.key, str(local_path))
    return local_path


def _write_json(output_path: str, payload: dict, s3_client) -> None:
    if _is_s3_path(output_path):
        s3_ref = _parse_s3_uri(output_path)
        s3_client.put_object(
            Bucket=s3_ref.bucket,
            Key=s3_ref.key,
            Body=json.dumps(payload, indent=2).encode("utf-8"),
            ContentType="application/json",
        )
        return
    local_output_path = Path(output_path)
    local_output_path.parent.mkdir(parents=True, exist_ok=True)
    with local_output_path.open("w") as fh:
        json.dump(payload, fh, indent=2)


def _extract_case_id_from_image_name(name: str) -> str:
    return name.removesuffix("_0000.nii.gz")


def _extract_case_id_from_label_name(name: str) -> str:
    return name.removesuffix(".nii.gz")


def _scan_training_cases(dataset_source: str, dataset_json: dict, s3_client) -> tuple[list[str], list[str], list[int], list[int], list[int]]:
    errors: list[str] = []
    warnings: list[str] = []
    unique_labels_present: set[int] = set()
    image_shapes: list[int] = []
    label_shapes: list[int] = []

    with tempfile.TemporaryDirectory(prefix="task101_knee3d_validation_") as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        for item in dataset_json.get("training", []):
            image_rel = item["image"].replace("./", "")
            label_rel = item["label"].replace("./", "")
            image_name = Path(image_rel).name
            label_name = Path(label_rel).name

            if not CASE_IMAGE_RE.match(image_name):
                errors.append(f"Invalid image filename: {image_name}")
                continue
            if not CASE_LABEL_RE.match(label_name):
                errors.append(f"Invalid label filename: {label_name}")
                continue

            if _extract_case_id_from_image_name(image_name) != _extract_case_id_from_label_name(label_name):
                errors.append(f"Mismatched case IDs for image/label pair: {image_name} vs {label_name}")
                continue

            if _is_s3_path(dataset_source):
                image_path = _build_s3_uri(dataset_source, image_rel)
                label_path = _build_s3_uri(dataset_source, label_rel)
            else:
                image_path = str(Path(dataset_source) / image_rel)
                label_path = str(Path(dataset_source) / label_rel)

            if not _path_exists(image_path, s3_client):
                errors.append(f"Missing image file: {image_rel}")
                continue
            if not _path_exists(label_path, s3_client):
                errors.append(f"Missing label file: {label_rel}")
                continue

            resolved_image_path = _download_to_temp(s3_client, image_path, temp_dir) if _is_s3_path(image_path) else Path(image_path)
            resolved_label_path = _download_to_temp(s3_client, label_path, temp_dir) if _is_s3_path(label_path) else Path(label_path)

            image_nifti = nib.load(str(resolved_image_path))
            label_nifti = nib.load(str(resolved_label_path))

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
        help="Path or S3 URI to the nnU-Net dataset directory (e.g. /tmp/Task101_Knee3D or s3://stu-net/datasets/Task101_Knee3D/v1/)",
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
    parser.add_argument(
        "--profile",
        default=None,
        help="Optional AWS profile for S3 access",
    )
    parser.add_argument(
        "--region",
        default=None,
        help="Optional AWS region for S3 access",
    )
    args = parser.parse_args()

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    s3_client = session.client("s3")

    dataset_json_path = _build_s3_uri(args.dataset_dir, "dataset.json") if _is_s3_path(args.dataset_dir) else str(Path(args.dataset_dir) / "dataset.json")
    mapping_csv_path = _build_s3_uri(args.dataset_dir, "name_mapping.csv") if _is_s3_path(args.dataset_dir) else str(Path(args.dataset_dir) / "name_mapping.csv")
    split_path = args.split_file or (_build_s3_uri(args.dataset_dir, "split-v1.json") if _is_s3_path(args.dataset_dir) else str(Path(args.dataset_dir) / "split-v1.json"))
    output_path = args.output or (_build_s3_uri(args.dataset_dir, "validation_report.json") if _is_s3_path(args.dataset_dir) else str(Path(args.dataset_dir) / "validation_report.json"))

    dataset_json = _load_json(dataset_json_path, s3_client)
    split_payload = _load_json(split_path, s3_client) if _path_exists(split_path, s3_client) else None

    training_entries = dataset_json.get("training", [])
    if _is_s3_path(args.dataset_dir):
        image_files = _list_s3_files(s3_client, args.dataset_dir, "imagesTr")
        label_files = _list_s3_files(s3_client, args.dataset_dir, "labelsTr")
        images_dir_exists = True
        labels_dir_exists = True
    else:
        image_dir = Path(args.dataset_dir) / "imagesTr"
        label_dir = Path(args.dataset_dir) / "labelsTr"
        image_files = _list_local_files(image_dir)
        label_files = _list_local_files(label_dir)
        images_dir_exists = image_dir.exists()
        labels_dir_exists = label_dir.exists()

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

    mapping_count = _load_mapping_count(mapping_csv_path, s3_client)
    if mapping_count is not None and mapping_count != len(training_entries):
        errors.append(f"name_mapping.csv count {mapping_count} does not match dataset.json training count {len(training_entries)}")

    if split_payload:
        split_total = len(split_payload.get("train", [])) + len(split_payload.get("val", []))
        if split_total != len(training_entries):
            errors.append(f"split file total {split_total} does not match dataset.json training count {len(training_entries)}")

    scan_errors, scan_warnings, unique_labels_present, image_voxel_counts, label_voxel_counts = _scan_training_cases(
        args.dataset_dir,
        dataset_json,
        s3_client,
    )
    errors.extend(scan_errors)
    warnings.extend(scan_warnings)

    status = "passed" if not errors else "failed"
    payload = {
        "status": status,
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset_name": dataset_json.get("name", Path(args.dataset_dir.rstrip("/")).name),
        "dataset_dir": args.dataset_dir,
        "checks": {
            "dataset_json_exists": _path_exists(dataset_json_path, s3_client),
            "imagesTr_exists": images_dir_exists,
            "labelsTr_exists": labels_dir_exists,
            "name_mapping_exists": _path_exists(mapping_csv_path, s3_client),
            "split_exists": _path_exists(split_path, s3_client),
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

    _write_json(output_path, payload, s3_client)

    print(f"Generated validation report: {output_path}")
    print(f"Status: {status}")
    print(f"Errors: {len(errors)}")
    print(f"Warnings: {len(warnings)}")


if __name__ == "__main__":
    main()
