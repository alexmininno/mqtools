#!/usr/bin/env bash

# mqtools installation script
set -e

echo "=========================================="
echo "    Installing mqtools (via bash)         "
echo "=========================================="

# Resolve Python via pyenv shims (preferred) or fallback to python3
if command -v python &>/dev/null; then
    PYTHON_CMD="python"
elif command -v python3 &>/dev/null; then
    PYTHON_CMD="python3"
else
    echo "Python not found. Please ensure pyenv is installed and configured."
    echo "Run: brew install pyenv && pyenv install 3.13.3 && pyenv global 3.13.3"
    exit 1
fi

echo "Using Python: $($PYTHON_CMD --version) at $(which $PYTHON_CMD)"

echo "Creating virtual environment: mqtools_venv..."
$PYTHON_CMD -m venv mqtools_venv
echo "Virtual environment created."

echo "Activating virtual environment..."
source mqtools_venv/bin/activate

echo "Upgrading pip..."
pip install --upgrade pip

echo "Installing requirements..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt || echo "Some packages failed. Try 'pip install networkx numpy sympy matplotlib scipy' manually."
else
    echo "requirements.txt not found! Installing base dependencies..."
    pip install numpy scipy networkx sympy matplotlib
fi

echo "Installing mqtools package in editable mode..."
pip install -e .

echo "=========================================="
echo " mqtools installation complete!           "
echo "=========================================="

# Create the absolute path alias for global activation
ABS_ENV_PATH="$(pwd)/mqtools_venv/bin/activate"
ALIAS_CMD="alias mqtools_env='source \"${ABS_ENV_PATH}\"'"

# Function to add alias if it doesn't exist
add_alias_if_missing() {
    local rc_file=$1
    if [ -f "$rc_file" ]; then
        if ! grep -q "alias mqtools_env" "$rc_file"; then
            echo "$ALIAS_CMD" >> "$rc_file"
            echo "Added 'mqtools_env' alias to $rc_file"
        else
            # Update the alias in case the path changed
            sed -i '' "s|alias mqtools_env=.*|$ALIAS_CMD|" "$rc_file"
            echo "Updated 'mqtools_env' alias in $rc_file"
        fi
    fi
}

echo "Setting up global terminal commands..."
add_alias_if_missing "$HOME/.zshrc"
add_alias_if_missing "$HOME/.bashrc"
add_alias_if_missing "$HOME/.bash_profile"

source ~/.zshrc 2>/dev/null || true

echo ""
echo "You can now open a new terminal anywhere on your Mac and type:"
echo "    mqtools_env"
echo "to activate the mqtools environment globally!"
echo ""
echo "Python version in use: $($PYTHON_CMD --version)"
