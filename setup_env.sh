#!/bin/bash

# MemoryLens Environment Setup Script using Miniforge/Conda

ENV_NAME="memorylens"

echo "Creating Conda environment: $ENV_NAME"

# Check if conda is installed
if ! command -v conda &> /dev/null; then
    echo "Conda could not be found. Please install Miniforge or Anaconda first."
    exit 1
fi

# Create environment with Python 3.10
conda create -n $ENV_NAME python=3.12 -y

# Activate environment
echo "Activating environment..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate $ENV_NAME

# Install dependencies
echo "Installing dependencies from requirements.txt..."
pip install -r requirements.txt

echo "Setup complete! To activate the environment, run:"
echo "conda activate $ENV_NAME"
