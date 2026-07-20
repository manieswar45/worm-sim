#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODE="${1:-ui}"

if [[ "${MODE}" == "train" ]]; then
    shift
    REQUIREMENTS_FILE="${SCRIPT_DIR}/requirements-train.txt"
    PROGRAM="${SCRIPT_DIR}/train_worm.py"
else
    REQUIREMENTS_FILE="${SCRIPT_DIR}/requirements.txt"
    PROGRAM="${SCRIPT_DIR}/pygame_app.py"
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "Python executable not found: ${PYTHON_BIN}" >&2
    echo "Set PYTHON_BIN to a Python 3 executable and try again." >&2
    exit 1
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "Creating virtual environment at ${VENV_DIR}"
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

echo "Installing dependencies"
"${VENV_DIR}/bin/python" -m pip install -r "${REQUIREMENTS_FILE}"

if [[ "${MODE}" == "train" ]]; then
    echo "Starting worm training"
else
    echo "Starting Worm Observatory"
fi
export PYTHONUNBUFFERED=1
exec "${VENV_DIR}/bin/python" "${PROGRAM}" "$@"
