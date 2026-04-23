#!/bin/bash

# Create conda environment named "mqtools"
echo "Creating conda environment 'mqtools'..."
conda create -n mqtools python=3.13 -y

# Activate the environment
# Need to use source to activate within a script
echo "Activating 'mqtools' environment..."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mqtools

# Install pip requirements if requirements.txt exists
if [ -f requirements.txt ]; then
    echo "Installing requirements from requirements.txt..."
    pip install -r requirements.txt
elif [ -f requirements.in ]; then
    echo "Installing requirements from requirements.in..."
    pip install -r requirements.in
else
    echo "No requirements files found!"
fi

echo "Environment setup complete!"
echo "To activate it in the future, use: conda activate mqtools"
