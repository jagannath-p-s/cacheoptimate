#!/usr/bin/env bash
# =============================================================================
# CacheOptimate - Sudoers Whitelist Setup
# =============================================================================
#
# WHAT THIS DOES:
#   Creates a sudoers file that allows ONLY specific, whitelisted commands to
#   run without a password. This is how the ESP32's recommendations get
#   applied to the system - but safely, with no ability to run anything else.
#
# SECURITY MODEL:
#   The ESP32 communicates via USB serial ONLY. It cannot execute commands
#   directly on the host. The Python script (apply_optimizations.py) reads
#   the ESP32's JSON recommendation and translates it into specific commands.
#   
#   This sudoers file restricts those commands to ONLY:
#   1. sysctl -w vm.swappiness=<number>     (change swap behavior)
#   2. sysctl -w vm.vfs_cache_pressure=<number>  (change cache behavior)
#   3. tee /sys/devices/.../scaling_governor  (change CPU governor)
#
#   Even if someone found a way to inject commands through the serial
#   interface, they could ONLY change these three specific parameters.
#   No shell access, no file modification, no privilege escalation.
#
# HOW SUDOERS WORKS:
#   /etc/sudoers.d/ is a directory where you can drop additional sudoers
#   rules. Each file in this directory is included by the main /etc/sudoers.
#   This is cleaner than editing /etc/sudoers directly because:
#   - Changes are isolated in their own file
#   - Easy to remove (just delete the file)
#   - Won't break your system if the file has an error (visudo validates)
#
# NOPASSWD TAG:
#   Normally, sudo asks for your password. NOPASSWD skips this for the
#   specified commands only. This is necessary because the Python script
#   runs in an automated loop - it can't type a password every 2 seconds.
#
# USAGE:
#   sudo bash setup/setup_sudoers.sh
#
# TO REMOVE:
#   sudo rm /etc/sudoers.d/cacheoptimate
# =============================================================================

set -e

# Must be run as root
if [ "$EUID" -ne 0 ]; then
    echo "ERROR: This script must be run with sudo."
    echo "Usage: sudo bash setup/setup_sudoers.sh"
    exit 1
fi

# Get the actual user (not root, since we're running with sudo)
REAL_USER="${SUDO_USER:-$USER}"
if [ "$REAL_USER" = "root" ]; then
    echo "ERROR: Run this with 'sudo', not as the root user directly."
    echo "We need to know your regular username to set permissions."
    exit 1
fi

echo "============================================="
echo "  CacheOptimate - Sudoers Whitelist Setup"
echo "============================================="
echo ""
echo "  User: $REAL_USER"
echo ""

# ---------------------------------------------------------------------------
# Define the sudoers rules
# ---------------------------------------------------------------------------
# SECURITY NOTE: Each command is specified with its FULL PATH.
# This prevents PATH manipulation attacks where someone creates a fake
# 'sysctl' in another directory.

SUDOERS_FILE="/etc/sudoers.d/cacheoptimate"

# Find the actual paths to the commands we need
SYSCTL_PATH=$(which sysctl 2>/dev/null || echo "/usr/sbin/sysctl")
TEE_PATH=$(which tee 2>/dev/null || echo "/usr/bin/tee")

# Verify commands exist
if [ ! -x "$SYSCTL_PATH" ]; then
    echo "ERROR: sysctl not found at $SYSCTL_PATH"
    exit 1
fi
if [ ! -x "$TEE_PATH" ]; then
    echo "ERROR: tee not found at $TEE_PATH"
    exit 1
fi

echo "  Commands to whitelist:"
echo "    $SYSCTL_PATH -w vm.swappiness=<0-100>"
echo "    $SYSCTL_PATH -w vm.vfs_cache_pressure=<50-500>"
echo "    $TEE_PATH /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"
echo ""

# ---------------------------------------------------------------------------
# Create the sudoers file
# ---------------------------------------------------------------------------
# IMPORTANT: We write to a temp file first, then validate with visudo.
# If the syntax is wrong, visudo catches it before it can break sudo.

TEMP_FILE=$(mktemp)

cat > "$TEMP_FILE" << SUDOERS_EOF
# =============================================================================
# CacheOptimate - Whitelisted commands for system performance tuning
# =============================================================================
# Created by: setup/setup_sudoers.sh
# Purpose: Allow the CacheOptimate ESP32 optimizer to adjust kernel parameters
# Security: ONLY the commands below are permitted without password
#
# To remove: sudo rm /etc/sudoers.d/cacheoptimate
# =============================================================================

# Allow changing vm.swappiness (controls swap eagerness, range 0-100)
$REAL_USER ALL=(root) NOPASSWD: $SYSCTL_PATH -w vm.swappiness=[0-9]*

# Allow changing vm.vfs_cache_pressure (controls cache reclaim, range 0-500+)
$REAL_USER ALL=(root) NOPASSWD: $SYSCTL_PATH -w vm.vfs_cache_pressure=[0-9]*

# Allow changing CPU frequency governor via tee
# tee is used because 'echo > file' doesn't work with sudo (redirection
# happens in the user's shell, not root's shell). tee writes stdin to a file.
$REAL_USER ALL=(root) NOPASSWD: $TEE_PATH /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor

SUDOERS_EOF

# ---------------------------------------------------------------------------
# Validate and install
# ---------------------------------------------------------------------------
echo "  Validating sudoers syntax..."

# visudo -c -f checks the syntax of a sudoers file without installing it.
# This is the same validation that 'visudo' does when you edit /etc/sudoers.
if visudo -c -f "$TEMP_FILE" 2>/dev/null; then
    echo "  Syntax: VALID"
else
    echo "  ERROR: Generated sudoers file has syntax errors!"
    echo "  This is a bug in the setup script. Please report it."
    rm -f "$TEMP_FILE"
    exit 1
fi

# Install the validated file
cp "$TEMP_FILE" "$SUDOERS_FILE"
chmod 0440 "$SUDOERS_FILE"  # Standard sudoers file permissions
rm -f "$TEMP_FILE"

echo ""
echo "  Installed: $SUDOERS_FILE"
echo ""

# ---------------------------------------------------------------------------
# Verify it works
# ---------------------------------------------------------------------------
echo "  Testing whitelisted commands..."

# Test 1: Read current swappiness (should work without sudo)
CURRENT_SWAPPINESS=$(sysctl -n vm.swappiness)
echo "    Current vm.swappiness = $CURRENT_SWAPPINESS"

# Test 2: Try setting it to the same value (tests sudo works)
if sudo -u "$REAL_USER" sudo -n $SYSCTL_PATH -w vm.swappiness=$CURRENT_SWAPPINESS >/dev/null 2>&1; then
    echo "    sudo sysctl vm.swappiness: WORKS (no password needed)"
else
    echo "    sudo sysctl vm.swappiness: NEEDS TESTING"
    echo "    (Try running as $REAL_USER: sudo sysctl -w vm.swappiness=$CURRENT_SWAPPINESS)"
fi

echo ""
echo "============================================="
echo "  Sudoers whitelist installed successfully!"
echo "============================================="
echo ""
echo "  What was created:"
echo "    $SUDOERS_FILE"
echo ""
echo "  What's allowed (no password needed):"
echo "    sudo sysctl -w vm.swappiness=<value>"
echo "    sudo sysctl -w vm.vfs_cache_pressure=<value>"
echo "    sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"
echo ""
echo "  Everything else still requires a password."
echo ""
echo "  To remove this whitelist:"
echo "    sudo rm $SUDOERS_FILE"
echo ""
