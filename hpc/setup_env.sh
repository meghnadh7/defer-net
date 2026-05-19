#!/bin/bash
# Run once on a login node to create the Python venv and install DeferNet.
# Usage: bash hpc/setup_env.sh

set -e

module load python/3.13.5

VENV_PATH=~/.venvs/defernet

echo "Creating virtual environment at $VENV_PATH ..."
python -m venv $VENV_PATH
source $VENV_PATH/bin/activate

pip install --upgrade pip

# Install from project root
cd "$(dirname "$0")/.."
pip install -e ".[dev]"

echo ""
echo "Environment ready. Activate with:"
echo "  source $VENV_PATH/bin/activate"
