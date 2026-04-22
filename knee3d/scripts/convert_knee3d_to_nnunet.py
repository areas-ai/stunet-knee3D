#!/usr/bin/env python3
"""
Convert Knee3D dataset from S3 to nnU-Net format.

Downloads images and labels from the Knee3D S3 bucket, renames them
to nnU-Net conventions, generates a dataset.json, and produces a
CSV mapping file for full traceability between original and new names.

Usage:
    python convert_knee3d_to_nnunet.py \
        --profile mlops-lab \
        --source-bucket knee3d-datasets \
        --source-prefix full-knees/v1/train \
        --output-dir /tmp/Task101_Knee3D \
        --task-id 101

Output structure:
    /tmp/Task101_Knee3D/
    ├── imagesTr/
    │   ├── knee3d_001_0000.nii.gz
    │   └── ...
    ├── labelsTr/
    │   ├── knee3d_001.nii.gz
    │   └── ...
    ├── dataset.json
    └── name_mapping.csv
"""

import argparse
import csv
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path

import boto3

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Knee3D label definitions (must match KneeStructuresLabels in areas-python-knee3d)
KNEE3D_LABELS = {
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

S3_IMAGES_SUFFIX = "niftis/"
S3_LABELS_SUFFIX = "segmentation-manual/"
LABEL_FILE_SUFFIX = "_seg"


def list_s3_nifti_files(s3_client, bucket: str, prefix: str) -> list[str]:
    """List all .nii.gz files under an S3 prefix."""
    files = []
    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".nii.gz"):
                files.append(key)
    return sorted(files)


def download_file(s3_client, bucket: str, key: str, local_path: str) -> None:
    """Download a single file from S3."""
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    s3_client.download_file(bucket, key, local_path)


def build_mapping(image_keys: list[str], label_keys: list[str]) -> list[dict]:
    """
    Build mapping between original S3 names and nnU-Net names.

    Returns a list of dicts with keys:
        - case_id: nnU-Net case ID (e.g., "001")
        - original_image_name: original image filename
        - original_label_name: original label filename
        - nnunet_image_name: nnU-Net image filename
        - nnunet_label_name: nnU-Net label filename
        - original_image_s3_key: full S3 key for image
        - original_label_s3_key: full S3 key for label
    """
    # Build a dict from base UID -> label key
    label_by_uid = {}
    for lk in label_keys:
        label_name = os.path.basename(lk)
        # Remove _seg.nii.gz to get the UID
        uid = label_name.replace(LABEL_FILE_SUFFIX + ".nii.gz", ".nii.gz").replace(".nii.gz", "")
        label_by_uid[uid] = lk

    mapping = []
    for idx, img_key in enumerate(image_keys, start=1):
        img_name = os.path.basename(img_key)
        uid = img_name.replace(".nii.gz", "")

        if uid not in label_by_uid:
            logger.warning(f"No label found for image {img_name}, skipping")
            continue

        label_key = label_by_uid[uid]
        label_name = os.path.basename(label_key)
        case_id = f"{idx:03d}"

        mapping.append(
            {
                "case_id": case_id,
                "original_uid": uid,
                "original_image_name": img_name,
                "original_label_name": label_name,
                "nnunet_image_name": f"knee3d_{case_id}_0000.nii.gz",
                "nnunet_label_name": f"knee3d_{case_id}.nii.gz",
                "original_image_s3_key": img_key,
                "original_label_s3_key": label_key,
            }
        )

    return mapping


def generate_dataset_json(
    output_dir: Path,
    mapping: list[dict],
    task_name: str = "Knee3D",
    modality: str = "MR",
) -> None:
    """Generate nnU-Net dataset.json."""
    dataset_json = {
        "name": task_name,
        "description": "3D Knee MRI Segmentation - 13 classes (12 structures + background)",
        "tensorImageSize": "3D",
        "reference": "Areas AI - Knee3D project",
        "licence": "proprietary",
        "modality": {"0": modality},
        "labels": KNEE3D_LABELS,
        "numTraining": len(mapping),
        "numTest": 0,
        "training": [
            {
                "image": f"./imagesTr/{m['nnunet_image_name']}",
                "label": f"./labelsTr/{m['nnunet_label_name']}",
            }
            for m in mapping
        ],
        "test": [],
    }

    json_path = output_dir / "dataset.json"
    with open(json_path, "w") as f:
        json.dump(dataset_json, f, indent=2)
    logger.info(f"Generated {json_path}")


def save_mapping_csv(output_dir: Path, mapping: list[dict]) -> None:
    """Save the name mapping as CSV for traceability."""
    csv_path = output_dir / "name_mapping.csv"
    fieldnames = [
        "case_id",
        "original_uid",
        "original_image_name",
        "original_label_name",
        "nnunet_image_name",
        "nnunet_label_name",
        "original_image_s3_key",
        "original_label_s3_key",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(mapping)
    logger.info(f"Saved mapping to {csv_path} ({len(mapping)} entries)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Knee3D dataset from S3 to nnU-Net format"
    )
    parser.add_argument(
        "--profile",
        default="mlops-lab",
        help="AWS profile name (default: mlops-lab)",
    )
    parser.add_argument(
        "--region",
        default="eu-central-1",
        help="AWS region (default: eu-central-1)",
    )
    parser.add_argument(
        "--source-bucket",
        default="knee3d-datasets",
        help="Source S3 bucket (default: knee3d-datasets)",
    )
    parser.add_argument(
        "--source-prefix",
        default="full-knees/v1/train",
        help="Source S3 prefix (default: full-knees/v1/train)",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Local output directory for nnU-Net formatted dataset",
    )
    parser.add_argument(
        "--task-id",
        type=int,
        default=101,
        help="nnU-Net task ID (default: 101)",
    )
    parser.add_argument(
        "--upload-bucket",
        default=None,
        help="Optional: S3 bucket to upload converted dataset (e.g., stu-net)",
    )
    parser.add_argument(
        "--upload-prefix",
        default=None,
        help="Optional: S3 prefix for upload (e.g., datasets/Task101_Knee3D)",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    images_dir = output_dir / "imagesTr"
    labels_dir = output_dir / "labelsTr"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    # Connect to S3
    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    s3 = session.client("s3")

    source_prefix = args.source_prefix.rstrip("/")
    images_prefix = f"{source_prefix}/{S3_IMAGES_SUFFIX}"
    labels_prefix = f"{source_prefix}/{S3_LABELS_SUFFIX}"

    # List files
    logger.info(f"Listing images from s3://{args.source_bucket}/{images_prefix}")
    image_keys = list_s3_nifti_files(s3, args.source_bucket, images_prefix)
    logger.info(f"Found {len(image_keys)} images")

    logger.info(f"Listing labels from s3://{args.source_bucket}/{labels_prefix}")
    label_keys = list_s3_nifti_files(s3, args.source_bucket, labels_prefix)
    logger.info(f"Found {len(label_keys)} labels")

    # Build mapping
    mapping = build_mapping(image_keys, label_keys)
    logger.info(f"Matched {len(mapping)} image/label pairs")

    if not mapping:
        logger.error("No matching pairs found. Check S3 paths and naming conventions.")
        return

    upload_prefix = None
    if args.upload_bucket:
        upload_prefix = args.upload_prefix or f"datasets/Task{args.task_id}_Knee3D"

    # Download, rename, and optionally stream-upload each file to save disk space
    for i, m in enumerate(mapping, start=1):
        logger.info(
            f"[{i}/{len(mapping)}] Processing {m['original_image_name']} -> {m['nnunet_image_name']}"
        )
        img_path = str(images_dir / m["nnunet_image_name"])
        lbl_path = str(labels_dir / m["nnunet_label_name"])

        download_file(s3, args.source_bucket, m["original_image_s3_key"], img_path)
        download_file(s3, args.source_bucket, m["original_label_s3_key"], lbl_path)

        if upload_prefix:
            s3.upload_file(img_path, args.upload_bucket, f"{upload_prefix}/imagesTr/{m['nnunet_image_name']}")
            s3.upload_file(lbl_path, args.upload_bucket, f"{upload_prefix}/labelsTr/{m['nnunet_label_name']}")
            # Remove local files to free disk space
            os.remove(img_path)
            os.remove(lbl_path)

    # Generate metadata
    generate_dataset_json(output_dir, mapping)
    save_mapping_csv(output_dir, mapping)

    logger.info(f"Conversion complete: {len(mapping)} cases in {output_dir}")

    # Upload metadata files
    if upload_prefix:
        for meta_file in ["dataset.json", "name_mapping.csv"]:
            local_path = str(output_dir / meta_file)
            s3.upload_file(local_path, args.upload_bucket, f"{upload_prefix}/{meta_file}")
            logger.info(f"  Uploaded {meta_file}")
        logger.info(f"Upload complete to s3://{args.upload_bucket}/{upload_prefix}/")


if __name__ == "__main__":
    main()
