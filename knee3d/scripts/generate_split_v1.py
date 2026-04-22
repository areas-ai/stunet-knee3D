#!/usr/bin/env python3
"""
Generate a versioned train/val split for the nnU-Net Knee3D dataset.

The split mirrors the current areas-python-knee3d strategy:
  - deterministic ordering of cases
  - validation split = 0.2
  - random_seed = 42
  - sklearn train_test_split
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import boto3
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class CaseEntry:
    case_id: str
    image: str
    label: str
    original_uid: str | None = None
    original_image_name: str | None = None
    original_label_name: str | None = None


@dataclass(frozen=True)
class S3Ref:
    bucket: str
    key: str


def _is_s3_path(path: str) -> bool:
    return path.startswith("s3://")


def _parse_s3_uri(s3_uri: str) -> S3Ref:
    parsed = urlparse(s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {s3_uri}")
    return S3Ref(bucket=parsed.netloc, key=parsed.path.lstrip("/"))


def _load_json_from_s3(s3_client, s3_uri: str) -> dict:
    s3_ref = _parse_s3_uri(s3_uri)
    response = s3_client.get_object(Bucket=s3_ref.bucket, Key=s3_ref.key)
    return json.loads(response["Body"].read().decode("utf-8"))


def _load_csv_rows_from_s3(s3_client, s3_uri: str) -> list[dict[str, str]]:
    s3_ref = _parse_s3_uri(s3_uri)
    response = s3_client.get_object(Bucket=s3_ref.bucket, Key=s3_ref.key)
    content = response["Body"].read().decode("utf-8").splitlines()
    return list(csv.DictReader(content))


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


def _extract_case_id_from_image(image_path: str) -> str:
    image_name = Path(image_path).name
    if not image_name.endswith("_0000.nii.gz"):
        raise ValueError(f"Unexpected nnU-Net image name: {image_name}")
    return image_name.removesuffix("_0000.nii.gz")


def _build_mapping_by_case_id(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {f"knee3d_{row['case_id']}": row for row in rows}


def _load_cases(dataset_source: str, s3_client) -> tuple[str, list[CaseEntry]]:
    if _is_s3_path(dataset_source):
        dataset_ref = _parse_s3_uri(dataset_source)
        dataset_name = Path(dataset_ref.key.rstrip("/")).name
        dataset_json = _load_json_from_s3(s3_client, f"{dataset_source.rstrip('/')}/dataset.json")
        try:
            mapping_rows = _load_csv_rows_from_s3(s3_client, f"{dataset_source.rstrip('/')}/name_mapping.csv")
        except s3_client.exceptions.NoSuchKey:
            mapping_rows = []
    else:
        dataset_dir = Path(dataset_source)
        dataset_name = dataset_dir.name
        dataset_json_path = dataset_dir / "dataset.json"
        if not dataset_json_path.exists():
            raise FileNotFoundError(f"Missing dataset.json: {dataset_json_path}")
        with dataset_json_path.open() as fh:
            dataset_json = json.load(fh)
        mapping_csv_path = dataset_dir / "name_mapping.csv"
        if mapping_csv_path.exists():
            with mapping_csv_path.open(newline="") as fh:
                mapping_rows = list(csv.DictReader(fh))
        else:
            mapping_rows = []

    mapping_by_case_id = _build_mapping_by_case_id(mapping_rows)
    cases: list[CaseEntry] = []

    for item in sorted(dataset_json.get("training", []), key=lambda row: row["image"]):
        case_id = _extract_case_id_from_image(item["image"])
        mapping = mapping_by_case_id.get(case_id, {})
        cases.append(
            CaseEntry(
                case_id=case_id,
                image=item["image"],
                label=item["label"],
                original_uid=mapping.get("original_uid"),
                original_image_name=mapping.get("original_image_name"),
                original_label_name=mapping.get("original_label_name"),
            )
        )

    if not cases:
        raise ValueError(f"No training cases found in dataset source: {dataset_source}")

    return dataset_name, cases


def _serialize_cases(cases: list[CaseEntry]) -> list[dict[str, str]]:
    serialized: list[dict[str, str]] = []
    for case in cases:
        row = {
            "case_id": case.case_id,
            "image": case.image,
            "label": case.label,
        }
        if case.original_uid:
            row["original_uid"] = case.original_uid
        if case.original_image_name:
            row["original_image_name"] = case.original_image_name
        if case.original_label_name:
            row["original_label_name"] = case.original_label_name
        serialized.append(row)
    return serialized


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate split-v1.json for Task101_Knee3D")
    parser.add_argument(
        "--dataset-dir",
        required=True,
        help="Path or S3 URI to the nnU-Net dataset directory (e.g. /tmp/Task101_Knee3D or s3://stu-net/datasets/Task101_Knee3D/v1/)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path (default: <dataset-dir>/split-v1.json)",
    )
    parser.add_argument(
        "--validation-split",
        type=float,
        default=0.2,
        help="Validation split ratio, mirroring areas-python-knee3d (default: 0.2)",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed, mirroring areas-python-knee3d (default: 42)",
    )
    parser.add_argument(
        "--split-version",
        default="split-v1",
        help="Version name to embed in the output (default: split-v1)",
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
    output_path = args.output or f"{args.dataset_dir.rstrip('/')}/{args.split_version}.json"

    dataset_name, cases = _load_cases(args.dataset_dir, s3_client)
    train_cases, val_cases = train_test_split(
        cases,
        test_size=args.validation_split,
        random_state=args.random_seed,
    )

    train_cases = sorted(train_cases, key=lambda case: case.case_id)
    val_cases = sorted(val_cases, key=lambda case: case.case_id)

    payload = {
        "split_version": args.split_version,
        "dataset_name": dataset_name,
        "generated_at": datetime.now(UTC).isoformat(),
        "source": {
            "strategy": "areas-python-knee3d-compatible",
            "validation_split": args.validation_split,
            "random_seed": args.random_seed,
            "implementation": "sklearn.model_selection.train_test_split",
        },
        "counts": {
            "total": len(cases),
            "train": len(train_cases),
            "val": len(val_cases),
        },
        "train": _serialize_cases(train_cases),
        "val": _serialize_cases(val_cases),
    }

    _write_json(output_path, payload, s3_client)

    print(f"Generated split file: {output_path}")
    print(f"Train cases: {len(train_cases)}")
    print(f"Val cases: {len(val_cases)}")


if __name__ == "__main__":
    main()
