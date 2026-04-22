#!/usr/bin/env python3
"""
Container wrapper for STU-Net inference.

Maps container environment variables to the repo launcher CLI.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


TRUE_VALUES = {"1", "true", "t", "yes", "y"}


def _get_required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _is_truthy(name: str) -> bool:
    value = os.environ.get(name, "")
    return value.lower() in TRUE_VALUES


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    launcher = repo_root / "knee3d" / "scripts" / "launch_stunet_inference.py"

    cmd = [
        sys.executable,
        str(launcher),
        "--model-source",
        _get_required_env("STUNET_MODEL_SOURCE_S3_URI"),
        "--input-source",
        _get_required_env("STUNET_INPUT_SOURCE_S3_URI"),
        "--workdir",
        os.environ.get("STUNET_WORKDIR", "/opt/ml/processing/stunet-workdir"),
    ]

    output_s3_uri = os.environ.get("STUNET_OUTPUT_S3_URI")
    if output_s3_uri:
        cmd.extend(["--output-s3-uri", output_s3_uri])

    checkpoint_name = os.environ.get("STUNET_CHECKPOINT_NAME")
    if checkpoint_name:
        cmd.extend(["--checkpoint-name", checkpoint_name])

    folds = os.environ.get("STUNET_FOLDS", "0")
    cmd.extend(["--folds", *[fold.strip() for fold in folds.split(",") if fold.strip()]])

    device = os.environ.get("STUNET_DEVICE")
    if device:
        cmd.extend(["--device", device])

    npp = os.environ.get("STUNET_NUM_PROCESSES_PREPROCESSING")
    if npp:
        cmd.extend(["--num-processes-preprocessing", npp])

    nps = os.environ.get("STUNET_NUM_PROCESSES_SEGMENTATION_EXPORT")
    if nps:
        cmd.extend(["--num-processes-segmentation-export", nps])

    aws_profile = os.environ.get("AWS_PROFILE")
    if aws_profile:
        cmd.extend(["--profile", aws_profile])

    aws_region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    if aws_region:
        cmd.extend(["--region", aws_region])

    if _is_truthy("STUNET_DISABLE_TTA"):
        cmd.append("--disable-tta")
    if _is_truthy("STUNET_SAVE_PROBABILITIES"):
        cmd.append("--save-probabilities")
    if _is_truthy("STUNET_CONTINUE_PREDICTION"):
        cmd.append("--continue-prediction")
    if _is_truthy("STUNET_VERBOSE"):
        cmd.append("--verbose")

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(repo_root), check=True)


if __name__ == "__main__":
    main()
