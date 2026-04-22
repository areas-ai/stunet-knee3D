#!/usr/bin/env python3
"""
Minimal Knee3D launcher for STU-Net fine-tuning.

Responsibilities:
- hydrate a local nnU-Net workspace from a local folder or S3 dataset prefix
- optionally validate the upstream validation report status
- prepare a custom nnU-Net splits_final.json from split-v1.json
- run nnU-Net planning/preprocessing when required
- launch STU-Net fine-tuning with the requested model size
- optionally upload training outputs back to S3
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import boto3


DATASET_ID = 101
DEFAULT_DATASET_NAME = "Dataset101_Knee3D"
DEFAULT_CONFIGURATION = "3d_fullres"
DEFAULT_MODEL_SIZE = "base"
DEFAULT_SPLIT_VERSION = "split-v1"
MODEL_SIZE_TO_TRAINER = {
    "small": "STUNetTrainer_small_ft",
    "base": "STUNetTrainer_base_ft",
    "large": "STUNetTrainer_large_ft",
    "huge": "STUNetTrainer_huge_ft",
}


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


def _load_json(path: str, s3_client) -> dict:
    if _is_s3_path(path):
        s3_ref = _parse_s3_uri(path)
        response = s3_client.get_object(Bucket=s3_ref.bucket, Key=s3_ref.key)
        return json.loads(response["Body"].read().decode("utf-8"))
    with Path(path).open() as fh:
        return json.load(fh)


def _download_s3_object(s3_client, s3_uri: str, local_path: Path) -> None:
    s3_ref = _parse_s3_uri(s3_uri)
    _ensure_dir(local_path.parent)
    s3_client.download_file(s3_ref.bucket, s3_ref.key, str(local_path))


def _sync_s3_prefix_to_local(s3_client, s3_prefix: str, local_dir: Path) -> None:
    s3_ref = _parse_s3_uri(s3_prefix)
    prefix = s3_ref.key.rstrip("/") + "/"
    paginator = s3_client.get_paginator("list_objects_v2")

    for page in paginator.paginate(Bucket=s3_ref.bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            rel_path = Path(key.removeprefix(prefix))
            target_path = local_dir / rel_path
            _ensure_dir(target_path.parent)
            s3_client.download_file(s3_ref.bucket, key, str(target_path))


def _upload_local_dir_to_s3(s3_client, local_dir: Path, s3_prefix: str) -> None:
    s3_ref = _parse_s3_uri(s3_prefix)
    prefix = s3_ref.key.rstrip("/")
    for path in local_dir.rglob("*"):
        if not path.is_file():
            continue
        rel_path = path.relative_to(local_dir).as_posix()
        key = f"{prefix}/{rel_path}"
        s3_client.upload_file(str(path), s3_ref.bucket, key)


def _dataset_root_from_source(dataset_source: str, local_workspace: Path) -> Path:
    return local_workspace / "nnUNet_raw" / DEFAULT_DATASET_NAME


def _default_split_source(dataset_source: str) -> str:
    return f"{dataset_source.rstrip('/')}/{DEFAULT_SPLIT_VERSION}.json" if _is_s3_path(dataset_source) else str(Path(dataset_source) / f"{DEFAULT_SPLIT_VERSION}.json")


def _default_validation_report_source(dataset_source: str) -> str:
    return f"{dataset_source.rstrip('/')}/validation_report.json" if _is_s3_path(dataset_source) else str(Path(dataset_source) / "validation_report.json")


def _hydrate_dataset(dataset_source: str, dataset_target: Path, s3_client) -> None:
    if dataset_target.exists():
        shutil.rmtree(dataset_target)
    _ensure_dir(dataset_target)

    if _is_s3_path(dataset_source):
        _sync_s3_prefix_to_local(s3_client, dataset_source, dataset_target)
    else:
        shutil.copytree(dataset_source, dataset_target, dirs_exist_ok=True)


def _load_and_check_validation_report(report_source: str, s3_client, allow_failed: bool) -> None:
    report = _load_json(report_source, s3_client)
    status = report.get("status")
    if status != "passed" and not allow_failed:
        raise RuntimeError(
            f"Validation report is not passing ({status}). Refusing to train. "
            "Use --allow-failed-validation-report to override."
        )


def _write_splits_final_json(split_source: str, preprocessed_dataset_dir: Path, s3_client) -> Path:
    split_payload = _load_json(split_source, s3_client)
    split = {
        "train": sorted(entry["case_id"] for entry in split_payload.get("train", [])),
        "val": sorted(entry["case_id"] for entry in split_payload.get("val", [])),
    }
    _ensure_dir(preprocessed_dataset_dir)
    output_path = preprocessed_dataset_dir / "splits_final.json"
    with output_path.open("w") as fh:
        json.dump([split], fh, indent=2)
    return output_path


def _resolve_pretrained_weights(model_size: str, pretrained_weights: str | None) -> str:
    if pretrained_weights:
        return pretrained_weights
    return f"s3://stu-net/models/pretrained/TotalSegmentator_ep4k/{model_size}_ep4k.model"


def _prepare_pretrained_weights(pretrained_source: str, local_workspace: Path, s3_client) -> Path:
    weights_dir = local_workspace / "pretrained"
    _ensure_dir(weights_dir)
    local_path = weights_dir / Path(pretrained_source).name
    if _is_s3_path(pretrained_source):
        _download_s3_object(s3_client, pretrained_source, local_path)
    else:
        shutil.copy2(pretrained_source, local_path)
    return local_path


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


def _ensure_preprocessed(dataset_name: str, configuration: str, local_workspace: Path, repo_root: Path, env: dict[str, str], verify_dataset_integrity: bool) -> None:
    preprocessed_dataset_dir = local_workspace / "nnUNet_preprocessed" / dataset_name
    plans_file = preprocessed_dataset_dir / "nnUNetPlans.json"
    config_dir = preprocessed_dataset_dir / configuration
    if plans_file.exists() and config_dir.exists():
        print(f"Preprocessed data already present for {dataset_name}/{configuration}, skipping planning.")
        return

    cmd = [
        sys.executable,
        str(repo_root / "nnUNet-2.2" / "nnunetv2" / "experiment_planning" / "plan_and_preprocess_entrypoints.py"),
        "-d",
        str(DATASET_ID),
        "-c",
        configuration,
    ]
    if verify_dataset_integrity:
        cmd.append("--verify_dataset_integrity")
    _run_command(cmd, env, repo_root)


def _trainer_output_dir(local_workspace: Path, dataset_name: str, trainer: str, configuration: str) -> Path:
    return (
        local_workspace
        / "nnUNet_results"
        / dataset_name
        / f"{trainer}__nnUNetPlans__{configuration}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch STU-Net fine-tuning for Knee3D")
    parser.add_argument("--dataset-source", required=True, help="Local path or S3 URI to the nnU-Net dataset root")
    parser.add_argument("--workdir", required=True, help="Local working directory used as nnU-Net workspace")
    parser.add_argument("--model-size", choices=sorted(MODEL_SIZE_TO_TRAINER), default=DEFAULT_MODEL_SIZE)
    parser.add_argument("--configuration", default=DEFAULT_CONFIGURATION)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--split-source", default=None, help="Optional local path or S3 URI to split-v1.json")
    parser.add_argument("--validation-report-source", default=None, help="Optional local path or S3 URI to validation_report.json")
    parser.add_argument("--allow-failed-validation-report", action="store_true", default=False)
    parser.add_argument("--pretrained-weights", default=None, help="Optional local path or S3 URI to the pretrained STU-Net weights")
    parser.add_argument("--output-s3-uri", default=None, help="Optional S3 prefix to upload the trainer output directory after training")
    parser.add_argument("--verify-dataset-integrity", action="store_true", default=False)
    parser.add_argument("--skip-preprocess", action="store_true", default=False)
    parser.add_argument("--profile", default=None, help="Optional AWS profile")
    parser.add_argument("--region", default=None, help="Optional AWS region")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--disable-checkpointing", action="store_true", default=False)
    parser.add_argument("--continue-training", action="store_true", default=False)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    local_workspace = Path(args.workdir).resolve()
    _ensure_dir(local_workspace)

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    s3_client = session.client("s3")

    dataset_name = DEFAULT_DATASET_NAME
    dataset_target = _dataset_root_from_source(args.dataset_source, local_workspace)
    split_source = args.split_source or _default_split_source(args.dataset_source)
    validation_report_source = args.validation_report_source or _default_validation_report_source(args.dataset_source)
    trainer = MODEL_SIZE_TO_TRAINER[args.model_size]
    pretrained_source = _resolve_pretrained_weights(args.model_size, args.pretrained_weights)

    print(f"Hydrating dataset from {args.dataset_source} to {dataset_target}")
    _hydrate_dataset(args.dataset_source, dataset_target, s3_client)

    if args.validation_report_source or _is_s3_path(validation_report_source) or Path(validation_report_source).exists():
        print(f"Checking validation report: {validation_report_source}")
        _load_and_check_validation_report(validation_report_source, s3_client, args.allow_failed_validation_report)
    else:
        print("No validation report found, proceeding without validation gate.")

    local_pretrained = _prepare_pretrained_weights(pretrained_source, local_workspace, s3_client)
    env = _build_env(local_workspace, repo_root)

    if not args.skip_preprocess:
        _ensure_preprocessed(dataset_name, args.configuration, local_workspace, repo_root, env, args.verify_dataset_integrity)

    splits_path = _write_splits_final_json(split_source, local_workspace / "nnUNet_preprocessed" / dataset_name, s3_client)
    print(f"Wrote nnU-Net split file: {splits_path}")

    train_cmd = [
        sys.executable,
        str(repo_root / "nnUNet-2.2" / "nnunetv2" / "run" / "run_finetuning_stunet.py"),
        dataset_name,
        args.configuration,
        str(args.fold),
        "-pretrained_weights",
        str(local_pretrained),
        "-tr",
        trainer,
        "-num_gpus",
        str(args.num_gpus),
    ]
    if args.disable_checkpointing:
        train_cmd.append("--disable_checkpointing")
    if args.continue_training:
        train_cmd.append("--c")

    _run_command(train_cmd, env, repo_root)

    trainer_output_dir = _trainer_output_dir(local_workspace, dataset_name, trainer, args.configuration)
    print(f"Training outputs available in: {trainer_output_dir}")

    if args.output_s3_uri:
        print(f"Uploading training outputs to {args.output_s3_uri}")
        _upload_local_dir_to_s3(s3_client, trainer_output_dir, args.output_s3_uri)


if __name__ == "__main__":
    main()
