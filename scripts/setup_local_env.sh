#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PATH="${REPO_ROOT}/.venv"
PYTHON_BIN="${PYTHON:-python3}"
WITH_NNUNET="${WITH_NNUNET:-0}"
SHARED_SITE_PACKAGES="${SHARED_SITE_PACKAGES:-}"

if [[ -n "${SHARED_SITE_PACKAGES}" ]]; then
  "${PYTHON_BIN}" -m venv --clear --without-pip "${VENV_PATH}"
else
  "${PYTHON_BIN}" -m venv --clear "${VENV_PATH}"
fi

source "${VENV_PATH}/bin/activate"

if [[ -n "${SHARED_SITE_PACKAGES}" ]]; then
  if [[ ! -d "${SHARED_SITE_PACKAGES}" ]]; then
    echo "Shared site-packages directory not found: ${SHARED_SITE_PACKAGES}" >&2
    exit 1
  fi
  PURELIB_PATH="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  echo "${SHARED_SITE_PACKAGES}" > "${PURELIB_PATH}/_stunet_shared_site_packages.pth"
else
  python -m pip install --upgrade pip setuptools wheel
  python -m pip install -r "${REPO_ROOT}/requirements-knee3d-local.txt"

  if [[ "${WITH_NNUNET}" == "1" ]]; then
    python -m pip install -e "${REPO_ROOT}/nnUNet-2.2"
  fi
fi

echo "STU-Net local environment ready at ${VENV_PATH}"
echo "Activate it with: source ${VENV_PATH}/bin/activate"
if [[ -n "${SHARED_SITE_PACKAGES}" ]]; then
  echo "Using shared site-packages from: ${SHARED_SITE_PACKAGES}"
elif [[ "${WITH_NNUNET}" == "1" ]]; then
  echo "nnUNet v2 extras installed: yes"
else
  echo "nnUNet v2 extras installed: no"
  echo "To add them later: WITH_NNUNET=1 bash scripts/setup_local_env.sh"
fi
