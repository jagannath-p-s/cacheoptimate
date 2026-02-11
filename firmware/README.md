# CacheOptimate - ESP32 Firmware Guide

## Hardware Setup

**What you need:**
- ESP32 DevKit board with CP2102 (Silicon Labs) USB-UART bridge
- USB cable (must be a **data** cable, not charge-only)
- Linux machine (Kali, Raspberry Pi, Ubuntu, etc.)

**Connecting:**
1. Plug the ESP32 into any USB port
2. Check it's detected: `ls /dev/ttyUSB*` (should show `/dev/ttyUSB0`)
3. If no device appears:
   - Try a different USB cable (charge-only cables are common!)
   - Try a different USB port
   - Check `dmesg | tail -20` for USB connection messages

**Serial permissions:**
If you get "Permission denied" errors:
```bash
sudo usermod -aG dialout $USER
```
Then log out and back in (or reboot).

## The Three Firmware Steps

The firmware is organized as three progressive sketches. Each builds on the
previous one, and each is independently useful.

### Step 1: Hello ESP32 (`step1_hello_esp32/`)

**Purpose:** Verify the ESP32 is alive and USB serial works.

**What it does:**
- Blinks the onboard LED (GPIO 2)
- Sends "HELLO" messages over serial every second
- Responds to PING with PONG (tests bidirectional communication)

**Upload and test:**
```bash
# Compile
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/step1_hello_esp32/

# Upload (replace /dev/ttyUSB0 with your port)
arduino-cli upload --fqbn esp32:esp32:esp32 --port /dev/ttyUSB0 firmware/step1_hello_esp32/

# Test with serial monitor
arduino-cli monitor --port /dev/ttyUSB0 --config baudrate=115200

# Or test with the Python verifier
python3 host/verify_esp32.py
```

**Expected serial output:**
```
CACHEOPTIMATE:BOOT:step1_hello_esp32
CACHEOPTIMATE:INFO:Free heap bytes=286720
CACHEOPTIMATE:HELLO:1000
CACHEOPTIMATE:HELLO:2000
```

### Step 2: Serial Bridge (`step2_serial_bridge/`)

**Purpose:** Receive JSON metrics from the host and parse them.

**What it does:**
- Receives JSON system metrics over serial
- Parses the JSON using ArduinoJson library
- Sends back a confirmation with summary statistics
- Reports parsing time (useful for performance profiling)

**Upload and test:**
```bash
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/step2_serial_bridge/
arduino-cli upload --fqbn esp32:esp32:esp32 --port /dev/ttyUSB0 firmware/step2_serial_bridge/

# Test with the serial bridge
python3 host/serial_bridge.py --port /dev/ttyUSB0
```

**Requirements:** ArduinoJson library
```bash
arduino-cli lib install "ArduinoJson"
```

### Step 3: TinyML Optimizer (`step3_tinyml_optimizer/`)

**Purpose:** Full inference firmware - runs the neural network on ESP32.

**What it does:**
- Everything from Step 2 (receive metrics, parse JSON)
- Normalizes input features to [0,1] range
- Runs TFLite Micro inference (the neural network)
- Denormalizes outputs to real parameter values
- Sends optimization recommendations as JSON

**Before uploading:** You need a trained model!
```bash
# Generate training data and train the model
python3 training/prepare_dataset.py --synthetic
python3 training/train_model.py
python3 training/convert_to_tflite.py
# This generates firmware/step3_tinyml_optimizer/model_data.h
```

**Upload and test:**
```bash
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/step3_tinyml_optimizer/
arduino-cli upload --fqbn esp32:esp32:esp32 --port /dev/ttyUSB0 firmware/step3_tinyml_optimizer/

# Run the full optimization loop
python3 host/serial_bridge.py --port /dev/ttyUSB0 --apply
```

**Requirements:** Chirale_TensorFLowLite (TFLite Micro) and ArduinoJson
```bash
arduino-cli lib install "ArduinoJson"
arduino-cli lib install "Chirale_TensorFLowLite"
```

## Troubleshooting

**"No such file or directory: /dev/ttyUSB0"**
- ESP32 not plugged in, or using a charge-only USB cable
- Try: `lsusb` to see if the CP2102 chip is detected

**"Permission denied: /dev/ttyUSB0"**
- Your user isn't in the `dialout` group
- Fix: `sudo usermod -aG dialout $USER` then log out/in

**Compile error: "ArduinoJson.h: No such file"**
- Library not installed: `arduino-cli lib install "ArduinoJson"`

**Compile error: "Chirale_TensorFlowLite.h: No such file"**
- Library not installed. Try: `arduino-cli lib install "Chirale_TensorFLowLite"`
- Alternative: `arduino-cli lib install "EloquentTinyML"`

**Upload fails with "Failed to connect"**
- Hold the BOOT button on ESP32 while uploading
- Try a different USB port
- Some boards need GPIO 0 held LOW during upload

**"Model error" on boot (Step 3)**
- The placeholder model_data.h doesn't contain a real model
- Run the training pipeline first: `python3 training/convert_to_tflite.py`

**ESP32 resets when serial port opens**
- This is normal! Opening a serial port sends a DTR signal that resets the ESP32
- The firmware handles this - just wait 1-2 seconds after connecting

## ESP32 Memory Map (Educational Reference)

```
ESP32 WROOM-32 Memory:
┌─────────────────────────┐
│   Flash (4 MB)          │  Firmware code + TFLite model
│   - Program: ~300 KB    │  (model_data.h lives here)
│   - Model: ~2-4 KB      │
│   - Unused: ~3.7 MB     │
├─────────────────────────┤
│   SRAM (520 KB)         │
│   - Stack: ~8 KB        │  Function calls, local variables
│   - Heap: ~280 KB       │  Dynamic allocation (we minimize this)
│   - Tensor Arena: 8 KB  │  TFLite inference workspace
│   - Buffers: ~2 KB      │  Serial RX, JSON parsing
│   - System: ~220 KB     │  WiFi/BT stack (we don't use these)
└─────────────────────────┘
```

Note: WiFi and Bluetooth are disabled in our firmware (we only use USB serial),
so their RAM allocation could theoretically be reclaimed for a larger model.
