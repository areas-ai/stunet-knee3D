#!/usr/bin/env python3
"""
Minimal Knee3D launcher for STU-Net batch inference.

Responsibilities:
- hydrate a local inference workspace from local folders or S3 prefixes
- resolve a fine-tuned nnU-Net/STU-Net model directory from local or S3
- run nnU-Net inference from a trained model folder
- optionally upload predictions back to S3
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import boto3


DEFAULT_CHECKPOINT_NAME = "checkpoint_final.pth"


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


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _sync_s3_prefix_to_local(s3_client, s3_prefix: str, local_dir: Path) -> None:
    s3_ref = _parse_s3_uri(s3_prefix)
    prefix = s3_ref.key.rstrip("/") + "/"
    paginator = s3_client.get_paginator("list_objects_v2")

    found_objects = False
    for page in paginator.paginate(Bucket=s3_ref.bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            found_objects = True
            rel_path = Path(key.removeprefix(prefix))
            target_path = local_dir / rel_path
            _ensure_dir(target_path.parent)
            s3_client.download_file(s3_ref.bucket, key, str(target_path))

    if not found_objects:
        raise FileNotFoundError(f"No objects found under {s3_prefix}")


def _upload_local_dir_to_s3(s3_client, local_dir: Path, s3_prefix: str) -> None:
    s3_ref = _parse_s3_uri(s3_prefix)
    prefix = s3_ref.key.rstrip("/")
    for path in local_dir.rglob("*"):
        if not path.is_file():
            continue
        rel_path = path.relative_to(local_dir).as_posix()
        s3_client.upload_file(str(path), s3_ref.bucket, f"{prefix}/{rel_path}")


def _hydrate_directory(source: str, target: Path, s3_client) -> None:
    if target.exists():
        shutil.rmtree(target)
    _ensure_dir(target)

    if _is_s3_path(source):
        _sync_s3_prefix_to_local(s3_client, source, target)
    else:
        shutil.copytree(source, target, dirs_exist_ok=True)


def _build_env(local_workspace: Path, repo_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["nnUNet_raw"] = str(local_workspace / "nnUNet_raw")
    env["nnUNet_preprocessed"] = str(local_workspace / "nnUNet_preprocessed")
    env["nnUNet_results"] = str(local_workspace / "nnUNet_results")
    existing_pythonpath = env.get("PYTHONPATH")
    pythonpath_parts = [str(repo_root / "nnUNet-2.2")]
    if existing_pythonpath:
        pythonpath_parts.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)
    return env


def _run_command(cmd: list[str], env: dict[str, str], cwd: Path) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch STU-Net batch inference for Knee3D")
    parser.add_argument("--model-source", required=True, help="Local path or S3 URI to a trained nnU-Net/STU-Net model folder")
    parser.add_argument("--input-source", required=True, help="Local path or S3 URI to a folder of nnU-Net-formatted inference inputs")
    parser.add_argument("--workdir", required=True, help="Local working directory used as inference workspace")
    parser.add_argument("--output-s3-uri", default=None, help="Optional S3 prefix to upload predictions after inference")
    parser.add_argument("--checkpoint-name", default=DEFAULT_CHECKPOINT_NAME)
    parser.add_argument("--folds", nargs="+", default=["0"], help="One or more folds to use for prediction")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    parser.add_argument("--num-processes-preprocessing", type=int, default=3)
    parser.add_argument("--num-processes-segmentation-export", type=int, default=3)
    parser.add_argument("--disable-tta", action="store_true", default=False)
    parser.add_argument("--save-probabilities", action="store_true", default=False)
    parser.add_argument("--continue-prediction", action="store_true", default=False)
    parser.add_argument("--verbose", action="store_true", default=False)
    parser.add_argument("--profile", default=None, help="Optional AWS profile")
    parser.add_argument("--region", default=None, help="Optional AWS region")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    local_workspace = Path(args.workdir).resolve()
    _ensure_dir(local_workspace)

    session_kwargs = {}
    if args.profile:
        session_kwargs["profile_name"] = args.profile
    if args.region:
        session_kwargs["region_name"] = args.region
    session = boto3.Session(**session_kwargs)
    s3_client = session.client("s3")

    model_dir = local_workspace / "model"
    input_dir = local_workspace / "input"
    output_dir = local_workspace / "output"

    print(f"Hydrating model from {args.model_source} to {model_dir}")
    _hydrate_directory(args.model_source, model_dir, s3_client)
    print(f"Hydrating inference inputs from {args.input_source} to {input_dir}")
    _hydrate_directory(args.input_source, input_dir, s3_client)
    _ensure_dir(output_dir)

    env = _build_env(local_workspace, repo_root)
    cmd = [
        sys.executable,
        str(repo_root / "nnUNet-2.2" / "nnunetv2" / "inference" / "predict_from_raw_data.py"),
        "-i",
        str(input_dir),
        "-o",
        str(output_dir),
        "-m",
        str(model_dir),
        "-f",
        *args.folds,
        "-chk",
        args.checkpoint_name,
        "-npp",
        str(args.num_processes_preprocessing),
        "-nps",
        str(args.num_processes_segmentation_export),
        "-device",
        args.device,
    ]
    if args.disable_tta:
        cmd.append("--disable_tta")
    if args.save_probabilities:
        cmd.append("--save_probabilities")
    if args.continue_prediction:
        cmd.append("--continue_prediction")
    if args.verbose:
        cmd.append("--verbose")

    _run_command(cmd, env, repo_root)

    if args.output_s3_uri:
        print(f"Uploading predictions to {args.output_s3_uri}")
        _upload_local_dir_to_s3(s3_client, output_dir, args.output_s3_uri)


if __name__ == "__main__":
    main()
