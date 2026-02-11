#!/usr/bin/env python3
"""
=============================================================================
CacheOptimate - Step 1: ESP32 Connection Verifier
=============================================================================

WHAT THIS DOES:
    Automatically finds your ESP32 on USB, opens a serial connection, and
    verifies two-way communication by exchanging test messages.

WHY THIS MATTERS:
    Before collecting metrics or deploying models, we need to prove that:
    1. The ESP32 is physically connected and recognized by Linux
    2. We can SEND data to it (host -> ESP32)
    3. We can RECEIVE data from it (ESP32 -> host)
    4. The serial link is reliable (no garbled data)

HOW IT WORKS:
    1. Scans /dev/ttyUSB* and /dev/ttyACM* for serial devices
    2. Opens each one at 115200 baud
    3. Listens for "CACHEOPTIMATE:HELLO" messages (proves ESP32 is running)
    4. Sends "PING" and waits for "CACHEOPTIMATE:PONG" (proves bidirectional)
    5. Reports timing statistics (round-trip latency)

USAGE:
    python3 host/verify_esp32.py                  # Auto-detect port
    python3 host/verify_esp32.py --port /dev/ttyUSB0  # Specify port

PREREQUISITES:
    - ESP32 flashed with firmware/step1_hello_esp32/
    - ESP32 connected via USB
    - pyserial installed (pip install pyserial)
=============================================================================
"""

import argparse
import glob
import sys
import time

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    print("ERROR: pyserial not installed. Run: pip install pyserial")
    sys.exit(1)


# Serial configuration - must match the ESP32 firmware
BAUD_RATE = 115200
# How long to wait for the ESP32 to respond (seconds)
TIMEOUT = 3.0
# How many PING/PONG cycles to test
PING_COUNT = 5


def find_esp32_port() -> str | None:
    """
    Auto-detect the ESP32 serial port.
    
    HOW THIS WORKS:
        Linux creates device files in /dev/ for each USB-serial adapter.
        The CP2102 chip on your ESP32 typically creates /dev/ttyUSB0.
        
        We also check the USB device description using pyserial's
        list_ports utility, which can identify "CP2102" or "Silicon Labs"
        in the device metadata.
    
    Returns:
        Port path (e.g., '/dev/ttyUSB0') or None if not found.
    """
    print("Scanning for ESP32...")
    
    # Method 1: Check pyserial's port listing (most reliable)
    # This reads USB device descriptors, which contain manufacturer info
    ports = serial.tools.list_ports.comports()
    for port in ports:
        desc = (port.description or "").lower()
        mfg = (port.manufacturer or "").lower()
        
        if any(keyword in desc + mfg for keyword in ["cp210", "silicon", "esp32", "uart"]):
            print(f"  Found: {port.device} ({port.description})")
            return port.device
    
    # Method 2: Fall back to checking /dev/ttyUSB* and /dev/ttyACM*
    # These are the standard Linux device paths for USB-serial adapters
    candidates = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    if candidates:
        print(f"  Found serial device(s): {', '.join(candidates)}")
        print(f"  Using first one: {candidates[0]}")
        return candidates[0]
    
    return None


def test_connection(port: str) -> bool:
    """
    Test bidirectional serial communication with the ESP32.
    
    PROTOCOL:
        1. Open serial port at 115200 baud
        2. Wait for HELLO messages (ESP32 sends these every second)
        3. Send PING commands and verify PONG responses
        4. Measure round-trip timing
    
    WHY WE WAIT AFTER OPENING:
        Opening a serial port on ESP32 triggers a hardware reset (the DTR signal).
        The ESP32 takes ~1-2 seconds to boot and start its firmware.
        We must wait for the boot to complete before sending commands.
    """
    print(f"\nConnecting to {port} at {BAUD_RATE} baud...")
    
    try:
        # Open the serial port
        # timeout=TIMEOUT means read() will wait up to TIMEOUT seconds for data
        ser = serial.Serial(port, BAUD_RATE, timeout=TIMEOUT)
    except serial.SerialException as e:
        print(f"  ERROR: Cannot open {port}: {e}")
        print("  HINT: Check permissions (sudo usermod -aG dialout $USER)")
        return False
    
    try:
        # --- Phase 1: Wait for ESP32 to boot and send HELLO ---
        print("\n[Phase 1] Waiting for ESP32 boot message...")
        print("  (ESP32 resets when serial port opens - this is normal)")
        
        # Flush any stale data in the serial buffer
        ser.reset_input_buffer()
        
        boot_received = False
        hello_received = False
        start_time = time.time()
        
        while time.time() - start_time < 5.0:  # Wait up to 5 seconds
            if ser.in_waiting > 0:
                line = ser.readline().decode("utf-8", errors="replace").strip()
                if line:
                    print(f"  ← ESP32: {line}")
                    if "BOOT" in line:
                        boot_received = True
                    if "HELLO" in line:
                        hello_received = True
                        break
        
        if not hello_received:
            print("  WARNING: No HELLO received. Is step1_hello_esp32 flashed?")
            print("  Continuing anyway to test PING/PONG...")
        else:
            print("  ESP32 is alive and sending data!")
        
        # --- Phase 2: PING/PONG bidirectional test ---
        print(f"\n[Phase 2] Testing bidirectional communication ({PING_COUNT} pings)...")
        
        successes = 0
        latencies = []
        
        for i in range(PING_COUNT):
            # Clear any pending data
            ser.reset_input_buffer()
            
            # Send PING
            ping_time = time.time()
            ser.write(b"PING\n")
            ser.flush()
            
            # Wait for PONG response
            pong_received = False
            deadline = time.time() + TIMEOUT
            
            while time.time() < deadline:
                if ser.in_waiting > 0:
                    line = ser.readline().decode("utf-8", errors="replace").strip()
                    if "PONG" in line:
                        latency_ms = (time.time() - ping_time) * 1000
                        latencies.append(latency_ms)
                        print(f"  PING {i+1}/{PING_COUNT}: PONG received in {latency_ms:.1f}ms")
                        pong_received = True
                        successes += 1
                        break
            
            if not pong_received:
                print(f"  PING {i+1}/{PING_COUNT}: TIMEOUT (no PONG after {TIMEOUT}s)")
            
            time.sleep(0.1)  # Small delay between pings
        
        # --- Phase 3: Request STATUS ---
        print("\n[Phase 3] Requesting ESP32 status...")
        ser.reset_input_buffer()
        ser.write(b"STATUS\n")
        ser.flush()
        
        deadline = time.time() + TIMEOUT
        while time.time() < deadline:
            if ser.in_waiting > 0:
                line = ser.readline().decode("utf-8", errors="replace").strip()
                if line:
                    print(f"  ← ESP32: {line}")
                    if "STATUS" in line:
                        break
        
        # --- Results ---
        print(f"\n{'=' * 50}")
        print(f"  Connection Test Results")
        print(f"{'=' * 50}")
        print(f"  Port:           {port}")
        print(f"  Baud Rate:      {BAUD_RATE}")
        print(f"  Boot Message:   {'YES' if boot_received else 'NO'}")
        print(f"  HELLO Messages: {'YES' if hello_received else 'NO'}")
        print(f"  PING/PONG:      {successes}/{PING_COUNT} successful")
        
        if latencies:
            avg_latency = sum(latencies) / len(latencies)
            min_latency = min(latencies)
            max_latency = max(latencies)
            print(f"  Avg Latency:    {avg_latency:.1f}ms")
            print(f"  Min Latency:    {min_latency:.1f}ms")
            print(f"  Max Latency:    {max_latency:.1f}ms")
        
        if successes == PING_COUNT:
            print(f"\n  RESULT: ALL TESTS PASSED - ESP32 communication is working!")
            print(f"  You're ready for Step 2.")
            return True
        elif successes > 0:
            print(f"\n  RESULT: PARTIAL SUCCESS - Communication works but has errors.")
            print(f"  Try: shorter USB cable, different USB port, lower baud rate.")
            return True
        else:
            print(f"\n  RESULT: COMMUNICATION FAILED")
            print(f"  Check: Is step1_hello_esp32 flashed? Is the right port selected?")
            return False
    
    finally:
        ser.close()
        print(f"\n  Serial port closed.")


def main():
    parser = argparse.ArgumentParser(
        description="CacheOptimate - Verify ESP32 USB serial connection"
    )
    parser.add_argument(
        "--port", type=str, default=None,
        help="Serial port (e.g., /dev/ttyUSB0). Auto-detected if not specified."
    )
    args = parser.parse_args()
    
    print("=" * 50)
    print("  CacheOptimate - ESP32 Connection Verifier")
    print("=" * 50)
    
    # Find port
    port = args.port or find_esp32_port()
    if not port:
        print("\nERROR: No ESP32 found!")
        print("Checklist:")
        print("  1. Is the ESP32 plugged in via USB?")
        print("  2. Does 'ls /dev/ttyUSB*' show a device?")
        print("  3. Is the USB cable a DATA cable (not charge-only)?")
        print("  4. Try: sudo dmesg | tail -20  (look for USB connect messages)")
        sys.exit(1)
    
    # Run tests
    success = test_connection(port)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
