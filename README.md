# CacheOptimate - TinyML System Performance Optimizer

An educational project that uses an ESP32 microcontroller as a plug-and-play Linux
system optimizer. The ESP32 receives real-time system metrics over USB serial, runs a
tiny neural network (TinyML) to predict optimal kernel parameters, and sends back
tuning recommendations that get applied automatically.

```
┌─────────────────────────────┐     USB Serial (JSON)     ┌──────────────────────┐
│       Linux Host            │◄──────────────────────────►│       ESP32          │
│                             │                            │                      │
│  collect_metrics.py         │   {"cpu_temp": 62, ...}    │  Receive metrics     │
│  - reads /proc, /sys        │ ─────────────────────────► │  Run TFLite model    │
│  - CPU, memory, I/O stats   │                            │  (neural network)    │
│                             │  {"swappiness": 30, ...}   │                      │
│  apply_optimizations.py     │ ◄───────────────────────── │  Return predictions  │
│  - sysctl vm.swappiness     │                            │                      │
│  - sysctl vfs_cache_pressure│                            │                      │
│  - CPU governor switching   │                            │                      │
└─────────────────────────────┘                            └──────────────────────┘
```

## What This Project Actually Does (Honest Expectations)

This is primarily a **learning project**. Here's what you'll learn and what to expect:

**What you WILL learn:**
- How Linux kernel performance parameters work (vm.swappiness, vfs_cache_pressure, CPU governors)
- How to read system metrics from /proc and /sys virtual filesystems
- ESP32 serial communication and embedded programming
- TinyML: training a neural network and deploying it on a microcontroller
- Benchmarking methodology - measuring actual performance changes

**Realistic performance improvements:**
- 5-15% improvement in specific I/O-heavy or memory-heavy scenarios
- Noticeable improvement when switching governors under the right workload
- Negligible improvement for pure CPU-bound tasks already running at max frequency
- The ESP32 adds ~50ms inference latency (fine for system tuning, which changes slowly)

**Why an ESP32?** You could run the model on the host directly. The ESP32 approach
demonstrates real embedded ML deployment - a skill applicable to IoT, robotics, and
edge computing. The ESP32 acts as a dedicated "optimization coprocessor."

## Prerequisites

- **Hardware:** ESP32 DevKit with CP2102 USB-UART (Silicon Labs)
- **OS:** Linux (tested on Kali Linux, designed for Raspberry Pi too)
- **Software:** Python 3.8+, Arduino CLI with ESP32 board package

## Quick Start

```bash
# 1. Install dependencies
chmod +x setup/install_deps.sh
./setup/install_deps.sh

# 2. Check your system's capabilities
python3 setup/check_system.py

# 3. Set up sudoers whitelist (one-time, requires sudo)
sudo bash setup/setup_sudoers.sh

# 4. Plug in ESP32, flash step 1 firmware, verify connection
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/step1_hello_esp32/
arduino-cli upload --fqbn esp32:esp32:esp32 --port /dev/ttyUSB0 firmware/step1_hello_esp32/
python3 host/verify_esp32.py

# 5. Collect training data (run under different workloads)
python3 host/collect_metrics.py --duration 300 --label idle
python3 host/collect_metrics.py --duration 300 --label compilation
python3 host/collect_metrics.py --duration 300 --label io_heavy

# 6. Train the TinyML model
python3 training/prepare_dataset.py
python3 training/train_model.py
python3 training/convert_to_tflite.py

# 7. Flash the inference firmware to ESP32
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/step3_tinyml_optimizer/
arduino-cli upload --fqbn esp32:esp32:esp32 --port /dev/ttyUSB0 firmware/step3_tinyml_optimizer/

# 8. Run the live optimizer
python3 host/serial_bridge.py --port /dev/ttyUSB0 --apply

# 9. Benchmark the results
python3 benchmark/run_benchmarks.py
```

## Learning Path (Recommended Order)

### Phase 1: Understanding Your System
- Read `setup/check_system.py` - learn how Linux exposes hardware info
- Run it and understand each metric it reports
- Read about `/proc` and `/sys` virtual filesystems

### Phase 2: ESP32 Communication
- Flash `firmware/step1_hello_esp32/` - basic serial connection test
- Run `host/verify_esp32.py` - understand USB-serial communication
- Flash `firmware/step2_serial_bridge/` - JSON message passing

### Phase 3: Data Collection
- Study `host/collect_metrics.py` - how to read Linux system metrics
- Collect data under different workloads using the labeling feature
- Watch `host/dashboard.py` to see metrics in real-time

### Phase 4: Model Training
- `training/prepare_dataset.py` - data normalization and splitting
- `training/train_model.py` - tiny neural network architecture
- `training/convert_to_tflite.py` - quantization for microcontrollers

### Phase 5: Deployment
- `firmware/step3_tinyml_optimizer/` - TFLite Micro on ESP32
- `host/serial_bridge.py` - full inference loop
- `host/apply_optimizations.py` - safe parameter application

### Phase 6: Validation
- `benchmark/run_benchmarks.py` - measure actual improvements
- Compare before/after across different workloads

## What Gets Tuned (and Why)

### vm.swappiness (range: 0-100, default: 60)
Controls how eagerly the kernel moves memory pages to swap space.
- **Low (10-30):** Keep more in RAM, better for interactive workloads
- **High (60-100):** More aggressive swapping, frees RAM for page cache

### vm.vfs_cache_pressure (range: 50-500, default: 100)
Controls how aggressively the kernel reclaims inode/dentry cache.
- **Low (50-80):** Keep filesystem metadata cached, good for many small files
- **High (200-500):** Reclaim cache aggressively, good for large sequential reads

### CPU Governor
Controls CPU frequency scaling strategy.
- **performance:** Max frequency always (fastest, most power/heat)
- **schedutil:** Kernel scheduler decides (balanced, modern default)
- **powersave:** Min frequency always (slowest, coolest) *(Raspberry Pi only)*

## Security Model

The ESP32 communicates via USB serial only. It cannot execute commands directly.
The `setup/setup_sudoers.sh` script creates a whitelist allowing ONLY these specific
commands without a password:

```
sysctl -w vm.swappiness=<value>
sysctl -w vm.vfs_cache_pressure=<value>  
tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

No other sudo commands are whitelisted. The ESP32 has zero ability to run
arbitrary commands - it only sends JSON recommendations that the host script
validates before applying.

## Project Structure

```
cacheoptimate/
├── README.md                 ← You are here
├── requirements.txt          ← Python dependencies
├── setup/                    ← One-time setup scripts
├── firmware/                 ← ESP32 Arduino sketches (3 progressive steps)
├── host/                     ← Python scripts that run on your Linux machine
├── training/                 ← ML model training pipeline
├── benchmark/                ← Performance measurement tools
└── data/                     ← Collected metrics (CSV files)
```

## Hardware Notes

**ESP32 with CP2102 (Silicon Labs USB-UART):**
- Appears as `/dev/ttyUSB0` on Linux
- Baud rate: 115200
- If you get "Permission denied," add yourself to the dialout group:
  `sudo usermod -aG dialout $USER` (then log out and back in)

**Raspberry Pi deployment:**
- Same code works identically (both are Linux)
- Additional governors available (ondemand, powersave)
- Temperature from `/sys/class/thermal/thermal_zone0/temp`
- May need `raspi-config` to enable certain features

## License

Educational use. Learn, modify, experiment, break things, fix them.
