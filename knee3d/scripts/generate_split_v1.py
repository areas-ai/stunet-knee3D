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

from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class CaseEntry:
    case_id: str
    image: str
    label: str
    original_uid: str | None = None
    original_image_name: str | None = None
    original_label_name: str | None = None


def _extract_case_id_from_image(image_path: str) -> str:
    image_name = Path(image_path).name
    if not image_name.endswith("_0000.nii.gz"):
        raise ValueError(f"Unexpected nnU-Net image name: {image_name}")
    return image_name.removesuffix("_0000.nii.gz")


def _load_mapping_by_case_id(mapping_csv_path: Path) -> dict[str, dict[str, str]]:
    if not mapping_csv_path.exists():
        return {}

    with mapping_csv_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        return {
            f"knee3d_{row['case_id']}": row
            for row in reader
        }


def _load_cases(dataset_dir: Path) -> list[CaseEntry]:
    dataset_json_path = dataset_dir / "dataset.json"
    if not dataset_json_path.exists():
        raise FileNotFoundError(f"Missing dataset.json: {dataset_json_path}")

    with dataset_json_path.open() as fh:
        dataset_json = json.load(fh)

    mapping_by_case_id = _load_mapping_by_case_id(dataset_dir / "name_mapping.csv")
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
        raise ValueError(f"No training cases found in {dataset_json_path}")

    return cases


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
        help="Path to the nnU-Net dataset directory (e.g. /tmp/Task101_Knee3D)",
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
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    output_path = Path(args.output) if args.output else dataset_dir / f"{args.split_version}.json"

    cases = _load_cases(dataset_dir)
    train_cases, val_cases = train_test_split(
        cases,
        test_size=args.validation_split,
        random_state=args.random_seed,
    )

    train_cases = sorted(train_cases, key=lambda case: case.case_id)
    val_cases = sorted(val_cases, key=lambda case: case.case_id)

    payload = {
        "split_version": args.split_version,
        "dataset_name": dataset_dir.name,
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

    with output_path.open("w") as fh:
        json.dump(payload, fh, indent=2)

    print(f"Generated split file: {output_path}")
    print(f"Train cases: {len(train_cases)}")
    print(f"Val cases: {len(val_cases)}")


if __name__ == "__main__":
    main()
