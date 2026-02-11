# CacheOptimate - Step-by-Step Setup Guide

Complete instructions for running on a **fresh Kali Linux** or **fresh Raspberry Pi OS** install.
Both are Linux so the project code is identical -- only the initial system setup differs.

---

## TABLE OF CONTENTS

- [Part A: Kali Linux Setup](#part-a-kali-linux-setup)
- [Part B: Raspberry Pi Setup](#part-b-raspberry-pi-setup)
- [Part C: Project Setup (Same for Both)](#part-c-project-setup-same-for-both)
- [Part D: Step 1 -- Verify ESP32 Connection](#part-d-step-1----verify-esp32-connection)
- [Part E: Step 2 -- Collect Training Data](#part-e-step-2----collect-training-data)
- [Part F: Step 3 -- Train the TinyML Model](#part-f-step-3----train-the-tinyml-model)
- [Part G: Step 4 -- Deploy to ESP32](#part-g-step-4----deploy-to-esp32)
- [Part H: Step 5 -- Run the Live Optimizer](#part-h-step-5----run-the-live-optimizer)
- [Part I: Step 6 -- Benchmark Results](#part-i-step-6----benchmark-results)
- [Troubleshooting](#troubleshooting)

---

## Part A: Kali Linux Setup

Starting from a fresh Kali Linux install (2024.x or 2025.x).

### A1. Update your system

```bash
sudo apt update && sudo apt upgrade -y
```

### A2. Install system packages

Kali already has Python 3 and git. Install the extras we need:

```bash
sudo apt install -y \
    python3-pip \
    python3-venv \
    python3-dev \
    curl \
    wget \
    build-essential \
    linux-cpupower
```

**What these are:**
- `python3-pip` -- Python package installer
- `python3-venv` -- Virtual environments (isolates project dependencies)
- `python3-dev` -- Python headers (needed to compile some pip packages)
- `curl`, `wget` -- Download tools (needed by Arduino CLI installer)
- `build-essential` -- C/C++ compiler (needed by some Python packages)
- `linux-cpupower` -- CPU frequency tools (`cpupower` command)

### A3. Install Arduino CLI

```bash
curl -fsSL https://raw.githubusercontent.com/arduino/arduino-cli/master/install.sh | sh
```

This installs `arduino-cli` to `./bin/`. Move it to your PATH:

```bash
sudo mv bin/arduino-cli /usr/local/bin/
```

Verify it works:

```bash
arduino-cli version
```

You should see something like `arduino-cli Version: 1.x.x`.

### A4. Install ESP32 board support

Tell Arduino CLI where to find ESP32 boards:

```bash
arduino-cli config init
arduino-cli config add board_manager.additional_urls \
    https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
```

Download and install the ESP32 board package (this takes a few minutes):

```bash
arduino-cli core update-index
arduino-cli core install esp32:esp32
```

Verify ESP32 is available:

```bash
arduino-cli board listall | grep "ESP32 Dev Module"
```

You should see: `ESP32 Dev Module    esp32:esp32:esp32`

### A5. Add yourself to the serial port group

Linux restricts serial port access. Add your user to the `dialout` group:

```bash
sudo usermod -aG dialout $USER
```

**IMPORTANT:** You must log out and log back in (or reboot) for this to take effect.

```bash
# After logging back in, verify:
groups | grep dialout
```

### A6. Done with Kali setup

Skip to [Part C: Project Setup](#part-c-project-setup-same-for-both).

---

## Part B: Raspberry Pi Setup

Starting from a fresh Raspberry Pi OS (Bookworm, 32-bit or 64-bit).
Tested on Raspberry Pi 3B+, 4, and 5.

### B1. Update your system

```bash
sudo apt update && sudo apt upgrade -y
```

This may take a while on a Pi. Let it finish completely.

### B2. Install system packages

```bash
sudo apt install -y \
    python3-pip \
    python3-venv \
    python3-dev \
    python3-numpy \
    curl \
    wget \
    build-essential \
    git \
    cpufrequtils
```

**Pi-specific note:** We install `python3-numpy` from apt because compiling
numpy from pip on a Pi takes 30+ minutes. The apt version is pre-compiled.

`cpufrequtils` provides `cpufreq-info` and `cpufreq-set` for governor control.
On Pi, you get `ondemand`, `powersave`, `performance`, and `conservative` governors.

### B3. Install Arduino CLI (ARM version)

The Pi uses ARM, so we need the ARM build:

```bash
curl -fsSL https://raw.githubusercontent.com/arduino/arduino-cli/master/install.sh | sh
sudo mv bin/arduino-cli /usr/local/bin/
arduino-cli version
```

The install script auto-detects ARM and downloads the right binary.

### B4. Install ESP32 board support

Same as Kali:

```bash
arduino-cli config init
arduino-cli config add board_manager.additional_urls \
    https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
arduino-cli core update-index
arduino-cli core install esp32:esp32
```

**Note:** This downloads ~300MB and takes 5-10 minutes on a Pi.

### B5. Add yourself to the serial port group

```bash
sudo usermod -aG dialout $USER
```

Log out and back in, then verify:

```bash
groups | grep dialout
```

### B6. Increase swap (recommended for Pi 3B+ and models with 1GB RAM)

TensorFlow training can use a lot of memory. If your Pi has 1GB RAM:

```bash
# Edit swap config
sudo nano /etc/dphys-swapfile

# Change CONF_SWAPSIZE from 100 to 1024:
# CONF_SWAPSIZE=1024

# Restart swap
sudo systemctl restart dphys-swapfile
```

On Pi 4/5 with 4-8GB RAM, skip this step.

### B7. Done with Pi setup

Continue to Part C below.

---

## Part C: Project Setup (Same for Both)

From here on, every command is identical on Kali and Raspberry Pi.

### C1. Get the project

If you have the project on a USB drive or have cloned it:

```bash
cd ~/Desktop
# If cloning from git:
# git clone <your-repo-url> cacheoptimate
cd cacheoptimate
```

If you already have the folder on your Desktop:

```bash
cd ~/Desktop/cacheoptimate
```

### C2. Create a Python virtual environment

A virtual environment keeps project packages isolated from your system Python:

```bash
python3 -m venv myenv
source myenv/bin/activate
```

Your prompt should now show `(myenv)` at the start. **Every time you open a new
terminal to work on this project, you need to activate the venv again:**

```bash
cd ~/Desktop/cacheoptimate
source myenv/bin/activate
```

### C3. Install Python dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**On Raspberry Pi:** If tensorflow fails to install, use tflite-runtime instead:

```bash
# Only if 'pip install tensorflow' fails on Pi:
pip install tflite-runtime
```

The training scripts will still work. If you want to train on the Pi directly
and full TensorFlow won't install, train on your Kali machine and copy the
model files to the Pi.

**Verify key packages installed:**

```bash
python3 -c "import serial; print('pyserial:', serial.__version__)"
python3 -c "import psutil; print('psutil:', psutil.__version__)" 2>/dev/null || echo "psutil: not needed (we read /proc directly)"
python3 -c "import numpy; print('numpy:', numpy.__version__)"
```

### C4. Install Arduino libraries

```bash
arduino-cli lib install "ArduinoJson"
arduino-cli lib install "Chirale_TensorFLowLite"
```

### C5. Run the system check

```bash
python3 setup/check_system.py
```

This reports what your system supports. Look for:
- **[OK]** next to OS, Python, CPU
- Available governors listed (Kali: `performance, schedutil`; Pi: `ondemand, powersave, performance, conservative`)
- Thermal sensor detected
- If ESP32 is plugged in, it should show `/dev/ttyUSB0`

### C6. Set up the sudoers whitelist

This allows the optimizer to change kernel parameters without typing your password
each time. It ONLY allows three specific commands -- nothing else:

```bash
sudo bash setup/setup_sudoers.sh
```

Verify it works (should not ask for a password):

```bash
sudo sysctl -w vm.swappiness=60
```

If it asks for a password, log out and back in, then try again.

---

## Part D: Step 1 -- Verify ESP32 Connection

### D1. Plug in the ESP32

Connect your ESP32 to a USB port. **Use a data cable** -- many USB cables are
charge-only and won't work for serial communication.

### D2. Check that Linux sees it

```bash
ls /dev/ttyUSB*
```

You should see `/dev/ttyUSB0`. If nothing appears:
- Try a different USB cable
- Try a different USB port
- Run `dmesg | tail -20` to see USB connection messages

### D3. Compile and upload the test firmware

```bash
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/step1_hello_esp32/
arduino-cli upload --fqbn esp32:esp32:esp32 --port /dev/ttyUSB0 firmware/step1_hello_esp32/
```

**If upload fails with "Failed to connect":**
- Hold the **BOOT** button on the ESP32 while the upload starts
- Release it after you see "Connecting..." in the output
- Some boards do this automatically; some don't

### D4. Run the connection verifier

```bash
python3 host/verify_esp32.py
```

You should see:
- `ESP32 is alive and sending data!`
- `PING 1/5: PONG received in Xms`
- `RESULT: ALL TESTS PASSED`

If it passed, your ESP32 is working. Move to Step 2.

---

## Part E: Step 2 -- Collect Training Data

### E1. Compile and upload the serial bridge firmware

```bash
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/step2_serial_bridge/
arduino-cli upload --fqbn esp32:esp32:esp32 --port /dev/ttyUSB0 firmware/step2_serial_bridge/
```

### E2. Quick test -- run the serial bridge

```bash
python3 host/serial_bridge.py --port /dev/ttyUSB0 --interval 2
```

You should see lines like:
```
[   1]  CPU:48°C (20%/18%/31%/22%)  MEM:59%  IO:R0/W0  ESP32:ok(1200us)  [45ms]
```

Press `Ctrl+C` to stop. This proves metrics are flowing to the ESP32 and back.

### E3. Collect training data under different workloads

Open one terminal for the data collector. In another terminal, generate the workload.

**Collect IDLE data (just sitting there):**

```bash
source myenv/bin/activate
python3 host/collect_metrics.py --duration 120 --label idle
```

Wait 2 minutes. Don't touch the computer.

**Collect WEB BROWSING data:**

```bash
python3 host/collect_metrics.py --duration 120 --label web_browsing
```

While this runs, open Firefox and browse websites normally for 2 minutes.

**Collect COMPILATION data:**

```bash
python3 host/collect_metrics.py --duration 120 --label compilation
```

While this runs, in another terminal, compile something CPU-heavy. Example:

```bash
# If you have any C project, compile it. Or generate a synthetic load:
for i in $(seq 1 4); do
    python3 -c "
import hashlib
for i in range(5000000):
    hashlib.sha256(str(i).encode())
" &
done
wait
```

**Collect I/O HEAVY data:**

```bash
python3 host/collect_metrics.py --duration 120 --label io_heavy
```

While this runs, generate disk I/O in another terminal:

```bash
dd if=/dev/urandom of=/tmp/testfile bs=1M count=500 oflag=direct 2>/dev/null
rm /tmp/testfile
```

**Collect MEMORY HEAVY data:**

```bash
python3 host/collect_metrics.py --duration 120 --label memory_heavy
```

While this runs, eat up RAM in another terminal:

```bash
python3 -c "
data = []
for i in range(50):
    data.append(bytearray(50 * 1024 * 1024))  # 50MB chunks
    import time; time.sleep(2)
"
```

(Adjust the chunk count based on your available RAM. Stop if system gets sluggish.)

### E4. Verify collected data

```bash
ls -la data/
```

You should have 5 CSV files, one per workload. Each should be a few hundred KB.

### E5. (Optional) Watch the live dashboard

```bash
python3 host/dashboard.py
```

Press `q` to quit. This shows a nice real-time view of all 20 metrics.

---

## Part F: Step 3 -- Train the TinyML Model

### F1. Prepare the dataset

This loads all your CSV files, cleans the data, generates optimal target labels,
normalizes everything to [0,1], and splits into train/validation/test sets:

```bash
python3 training/prepare_dataset.py
```

If you don't have enough real data yet, use synthetic data to test the pipeline:

```bash
python3 training/prepare_dataset.py --synthetic
```

### F2. Train the model

```bash
python3 training/train_model.py
```

This trains a small neural network (20 inputs -> 32 -> 16 -> 3 outputs).
Training takes 1-5 minutes depending on your hardware.

Watch for:
- `val_loss` should decrease over time
- Training stops automatically when validation loss stops improving
- Final message shows the best validation MAE

**On Raspberry Pi:** Training may be slow (10-20 minutes). This is normal --
the Pi has limited CPU for ML training. The ESP32 inference will be fast though.

### F3. Evaluate the model

```bash
python3 training/evaluate_model.py --plot
```

This shows per-target accuracy. Look for:
- R-squared > 0.5 is adequate
- R-squared > 0.8 is good
- Real MAE tells you the average error in actual parameter units

### F4. Convert to TFLite and export for ESP32

```bash
python3 training/convert_to_tflite.py
```

This:
1. Converts the Keras model to TensorFlow Lite format
2. Quantizes to int8 (4x smaller, 2-3x faster on ESP32)
3. Exports as a C header file at `firmware/step3_tinyml_optimizer/model_data.h`

Look for the output showing model size (should be 2-5 KB).

---

## Part G: Step 4 -- Deploy to ESP32

### G1. Compile the inference firmware

This uses the model you just exported:

```bash
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/step3_tinyml_optimizer/
```

**First compile takes 5-15 minutes** because TFLite Micro has many source files.
Subsequent compiles are much faster (only recompiles changed files).

Expected output: `Sketch uses ~590000 bytes (45%)` -- well within ESP32 limits.

### G2. Upload to ESP32

```bash
arduino-cli upload --fqbn esp32:esp32:esp32 --port /dev/ttyUSB0 firmware/step3_tinyml_optimizer/
```

### G3. Verify the model loaded

```bash
python3 host/verify_esp32.py
```

Watch the boot messages. You should see:
```
{"status":"boot","firmware":"step3_tinyml_optimizer"}
{"status":"model_ready","arena_used":XXXX,"heap_free":XXXXXX}
```

If you see `model_error`, the placeholder model_data.h is still in place.
Go back to Step F4 and ensure `convert_to_tflite.py` ran successfully.

---

## Part H: Step 5 -- Run the Live Optimizer

### H1. Monitor mode (see recommendations without applying)

```bash
python3 host/serial_bridge.py --port /dev/ttyUSB0
```

Watch the output. You should see the ESP32 responding with recommendations:
```
[   1]  CPU:48°C (20%/18%/31%/22%)  MEM:59%  IO:R0/W0  ESP32:ok(850us)  [42ms]
```

The `850us` is the ESP32's inference time -- under 1ms!

### H2. Auto-apply mode (let it tune your system)

```bash
python3 host/serial_bridge.py --port /dev/ttyUSB0 --apply
```

Now the ESP32's recommendations are applied to your kernel in real-time.
You can watch `vm.swappiness`, `vfs_cache_pressure`, and the governor change
as your workload changes.

### H3. Log a session

```bash
python3 host/serial_bridge.py --port /dev/ttyUSB0 --apply --log session.jsonl
```

Every cycle is logged to `session.jsonl` for later analysis.

Press `Ctrl+C` to stop.

---

## Part I: Step 6 -- Benchmark Results

### I1. Run the full benchmark

This measures performance with your default kernel settings, then with the
optimized settings, and generates a comparison report:

```bash
python3 benchmark/run_benchmarks.py
```

This takes about 10 minutes (runs 5 workloads x 3 iterations x 2 configurations).

### I2. Quick benchmark (shorter)

```bash
python3 benchmark/run_benchmarks.py --quick
```

Takes about 3 minutes.

### I3. Custom optimized parameters

If you want to test specific values instead of the defaults:

```bash
python3 benchmark/run_benchmarks.py --swappiness 10 --cache-pressure 80 --governor performance
```

### I4. Read the results

The benchmark prints a comparison table:

```
  Workload         Baseline   Optimized   Change  Assessment
  cpu                XX.X       XX.X       +X.X%  Moderate improvement
  memory             XX.X       XX.X       +X.X%  Marginal improvement
  io                 XX.X       XX.X      +XX.X%  SIGNIFICANT improvement
  mixed              XX.X       XX.X       +X.X%  Moderate improvement
```

Results are also saved in `benchmark/results/`.

### I5. What to expect

Realistic improvements:
- **CPU workload:** 0-5% (governor switch helps if not already at max)
- **Memory workload:** 2-10% (swappiness tuning)
- **I/O workload:** 5-15% (cache pressure tuning has the biggest impact)
- **Mixed workload:** 3-8% (balanced benefit)

These are modest but real improvements. The main value is learning HOW and WHY
these parameters affect performance.

---

## Troubleshooting

### "Permission denied: /dev/ttyUSB0"

```bash
sudo usermod -aG dialout $USER
# Then log out and back in
```

### "No module named 'serial'"

You forgot to activate the virtual environment:

```bash
source myenv/bin/activate
```

### arduino-cli: command not found

```bash
# Reinstall
curl -fsSL https://raw.githubusercontent.com/arduino/arduino-cli/master/install.sh | sh
sudo mv bin/arduino-cli /usr/local/bin/
```

### ESP32 upload fails with "Failed to connect"

Hold the BOOT button on the ESP32 board while upload starts. Release after
you see "Connecting..." in the output.

### "ModuleNotFoundError: No module named 'tensorflow'"

On Raspberry Pi, full TensorFlow may not install. Options:

```bash
# Option 1: Use tflite-runtime (enough for conversion)
pip install tflite-runtime

# Option 2: Train on your Kali machine, copy model to Pi
# On Kali:
scp training/models/* pi@raspberrypi:~/Desktop/cacheoptimate/training/models/
scp firmware/step3_tinyml_optimizer/model_data.h pi@raspberrypi:~/Desktop/cacheoptimate/firmware/step3_tinyml_optimizer/
```

### "sysctl: permission denied"

The sudoers whitelist isn't set up:

```bash
sudo bash setup/setup_sudoers.sh
```

### Dashboard shows "Terminal too small"

Make your terminal window at least 60 columns wide and 20 rows tall.

### ESP32 shows "model_error" on boot

The placeholder model_data.h is still in place. Run the training pipeline:

```bash
python3 training/prepare_dataset.py --synthetic
python3 training/train_model.py
python3 training/convert_to_tflite.py
```

Then recompile and re-upload:

```bash
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/step3_tinyml_optimizer/
arduino-cli upload --fqbn esp32:esp32:esp32 --port /dev/ttyUSB0 firmware/step3_tinyml_optimizer/
```

### Benchmark shows negative improvement (regression)

This can happen when:
- The optimized settings don't suit the workload (model needs more training data)
- The baseline settings were already optimal
- System had background noise (other processes running)

Try collecting more training data and retraining.

---

## Quick Reference -- Command Cheat Sheet

```bash
# Always start with:
cd ~/Desktop/cacheoptimate
source myenv/bin/activate

# System check
python3 setup/check_system.py

# ESP32 connection test
python3 host/verify_esp32.py

# Compile & upload firmware (change step number as needed)
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/step1_hello_esp32/
arduino-cli upload --fqbn esp32:esp32:esp32 --port /dev/ttyUSB0 firmware/step1_hello_esp32/

# Collect data
python3 host/collect_metrics.py --duration 120 --label idle

# Live dashboard
python3 host/dashboard.py

# Train model
python3 training/prepare_dataset.py
python3 training/train_model.py
python3 training/convert_to_tflite.py
python3 training/evaluate_model.py --plot

# Run optimizer
python3 host/serial_bridge.py --port /dev/ttyUSB0 --apply

# Benchmark
python3 benchmark/run_benchmarks.py --quick

# View current kernel config
python3 host/apply_optimizations.py --show
```
