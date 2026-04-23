#!/usr/bin/env python3
"""
Container entrypoint wrapper for STU-Net training.

This script translates container environment variables into the CLI contract of
`launch_stunet_training.py`.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _optional_env(name: str) -> str | None:
    value = os.environ.get(name)
    if not value:
        return None
    return value


def _flag_from_env(name: str) -> bool:
    return os.environ.get(name, "false").lower() in {"1", "true", "yes", "on"}


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    launcher = repo_root / "knee3d" / "scripts" / "launch_stunet_training.py"

    cmd = [
        sys.executable,
        str(launcher),
        "--dataset-source",
        _require_env("STUNET_DATASET_SOURCE_S3_URI"),
        "--workdir",
        _require_env("STUNET_WORKDIR"),
        "--model-size",
        os.environ.get("STUNET_MODEL_SIZE", "base"),
        "--configuration",
        os.environ.get("STUNET_CONFIGURATION", "3d_fullres"),
        "--fold",
        os.environ.get("STUNET_FOLD", "0"),
        "--split-source",
        _require_env("STUNET_SPLIT_SOURCE_S3_URI"),
        "--pretrained-weights",
        _require_env("STUNET_PRETRAINED_WEIGHTS_S3_URI"),
        "--num-gpus",
        os.environ.get("STUNET_NUM_GPUS", "1"),
    ]

    validation_report_source = _optional_env("STUNET_VALIDATION_REPORT_SOURCE_S3_URI")
    if validation_report_source:
        cmd.extend(["--validation-report-source", validation_report_source])

    output_s3_uri = os.environ.get("STUNET_OUTPUT_S3_URI")
    if output_s3_uri:
        cmd.extend(["--output-s3-uri", output_s3_uri])

    aws_profile = os.environ.get("AWS_PROFILE")
    if aws_profile:
        cmd.extend(["--profile", aws_profile])

    aws_region = os.environ.get("AWS_DEFAULT_REGION") or os.environ.get("AWS_REGION")
    if aws_region:
        cmd.extend(["--region", aws_region])

    if _flag_from_env("STUNET_VERIFY_DATASET_INTEGRITY"):
        cmd.append("--verify-dataset-integrity")
    if _flag_from_env("STUNET_SKIP_PREPROCESS"):
        cmd.append("--skip-preprocess")
    if _flag_from_env("STUNET_ALLOW_FAILED_VALIDATION_REPORT"):
        cmd.append("--allow-failed-validation-report")

    subprocess.run(cmd, check=True, cwd=str(repo_root))


if __name__ == "__main__":
    main()
