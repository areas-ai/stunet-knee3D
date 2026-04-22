#!/bin/bash
set -euo pipefail

case "${1:-}" in
  train)
    echo "Running STU-Net training launcher"
    exec python knee3d/scripts/run_training_from_env.py
    ;;
  infer)
    echo "Running STU-Net inference launcher"
    exec python knee3d/scripts/run_inference_from_env.py
    ;;
  debug)
    echo "Starting debug shell"
    exec bash
    ;;
  *)
    echo "Unknown command: ${1:-}"
    echo "Usage: ./start.sh {train|infer|debug}"
    exit 1
    ;;
esac
