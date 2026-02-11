#!/usr/bin/env bash
# =============================================================================
# CacheOptimate - Dependency Installer
# =============================================================================
#
# WHAT THIS DOES:
#   Installs all Python packages and Arduino libraries needed for the project.
#   Run this once when you first set up the project.
#
# USAGE:
#   chmod +x setup/install_deps.sh
#   ./setup/install_deps.sh
#
# WHY SEPARATE INSTALL SCRIPT?
#   Reproducibility - anyone cloning this project can get the exact same
#   environment. This is a best practice for any project with dependencies.
# =============================================================================

set -e  # Exit immediately if any command fails

echo "============================================="
echo "  CacheOptimate - Installing Dependencies"
echo "============================================="
echo ""

# ---------------------------------------------------------------------------
# Step 1: Python packages
# ---------------------------------------------------------------------------
echo "[1/3] Installing Python packages..."
echo "      These provide: serial comms, system monitoring, ML training"
echo ""

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1)
echo "      Found: $PYTHON_VERSION"

pip3 install --user -r "$(dirname "$0")/../requirements.txt"
echo ""
echo "      Python packages installed successfully."
echo ""

# ---------------------------------------------------------------------------
# Step 2: Arduino libraries for ESP32 TFLite Micro
# ---------------------------------------------------------------------------
echo "[2/3] Installing Arduino libraries..."
echo ""

# TensorFlowLite_ESP32 - This is the key library that enables running
# neural network inference directly on the ESP32 microcontroller.
# It's a port of TensorFlow Lite for Microcontrollers optimized for ESP32.
echo "      Installing Chirale_TensorFLowLite (TFLite Micro for ESP32)..."
arduino-cli lib install "Chirale_TensorFLowLite" 2>/dev/null || {
    echo "      WARNING: Could not install TFLite Micro library automatically."
    echo "      You may need to install it manually. See firmware/README.md"
}

# ArduinoJson - For parsing JSON messages over serial.
# We use JSON because it's human-readable and easy to debug,
# which matters more than raw speed for an educational project.
echo "      Installing ArduinoJson..."
arduino-cli lib install "ArduinoJson"
echo ""
echo "      Arduino libraries installed."
echo ""

# ---------------------------------------------------------------------------
# Step 3: Verify ESP32 board package
# ---------------------------------------------------------------------------
echo "[3/3] Verifying ESP32 board support..."
echo ""

if arduino-cli board listall 2>/dev/null | grep -q "ESP32 Dev Module"; then
    echo "      ESP32 board package: FOUND"
else
    echo "      ESP32 board package not found. Installing..."
    arduino-cli core install esp32:esp32
fi

echo ""
echo "============================================="
echo "  All dependencies installed successfully!"
echo "============================================="
echo ""
echo "  Next steps:"
echo "    1. Plug in your ESP32 via USB"
echo "    2. Run: python3 setup/check_system.py"
echo "    3. Follow the README.md learning path"
echo ""
