#!/usr/bin/env python3
"""
=============================================================================
CacheOptimate - Serial Bridge (Host <-> ESP32 Communication)
=============================================================================

WHAT THIS DOES:
    Manages the bidirectional communication link between the Linux host and
    the ESP32 over USB serial. It:
    1. Collects system metrics (using collect_metrics.py)
    2. Packages them as JSON and sends to ESP32
    3. Receives ESP32's response (confirmation in Step 2, recommendations in Step 3)
    4. Optionally applies optimization recommendations

HOW THE SERIAL PROTOCOL WORKS:
    - Each message is a single line of JSON terminated by newline (\\n)
    - This is called "line-delimited JSON" or "NDJSON"
    - Simple, robust, easy to debug with any serial monitor
    - No binary framing, no checksums (USB already handles error correction)

    Flow:
    ┌────────┐           ┌────────┐
    │  Host  │──metrics──►│  ESP32 │
    │        │◄──response─│        │
    └────────┘           └────────┘
    
    Host sends: {"cpu_temp": 62.5, "cpu": [45, 30, 80, 22], ...}
    ESP32 responds: {"status": "ok", "rec_swappiness": 30, ...}

USAGE:
    # Basic monitoring (collect and send metrics, print responses)
    python3 host/serial_bridge.py --port /dev/ttyUSB0

    # With auto-apply (apply ESP32's recommendations via sudoers whitelist)
    python3 host/serial_bridge.py --port /dev/ttyUSB0 --apply

    # Custom interval (send metrics every 5 seconds instead of default 2)
    python3 host/serial_bridge.py --port /dev/ttyUSB0 --interval 5

    # Save session log
    python3 host/serial_bridge.py --port /dev/ttyUSB0 --log session.jsonl
=============================================================================
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    print("ERROR: pyserial not installed. Run: pip install pyserial")
    sys.exit(1)

# Import our metrics collector (same directory)
sys.path.insert(0, os.path.dirname(__file__))
from collect_metrics import MetricsCollector, GOVERNOR_ENCODING

# Serial configuration
BAUD_RATE = 115200
SERIAL_TIMEOUT = 2.0  # seconds


def find_esp32_port() -> str | None:
    """Auto-detect ESP32 serial port. Same logic as verify_esp32.py."""
    ports = serial.tools.list_ports.comports()
    for port in ports:
        desc = (port.description or "").lower()
        mfg = (port.manufacturer or "").lower()
        if any(kw in desc + mfg for kw in ["cp210", "silicon", "esp32", "uart"]):
            return port.device
    
    import glob
    candidates = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    return candidates[0] if candidates else None


def metrics_to_json(snapshot: dict) -> str:
    """
    Convert a metrics snapshot to the compact JSON format expected by ESP32.
    
    WHY COMPACT FORMAT:
        The ESP32 has limited RAM for JSON parsing. We use short field names
        and arrays instead of named fields where possible to keep the message
        small (~200 bytes instead of ~500 bytes with full field names).
        
        This is a common practice in embedded systems - optimize the wire
        format for the constrained device, not for human readability.
        (Though JSON is still readable enough for debugging.)
    """
    return json.dumps({
        "cpu_temp": snapshot["cpu_temp"],
        "cpu": [
            snapshot["cpu_usage_0"],
            snapshot["cpu_usage_1"],
            snapshot["cpu_usage_2"],
            snapshot["cpu_usage_3"],
        ],
        "load": [snapshot["load_1m"], snapshot["load_5m"], snapshot["load_15m"]],
        "mem_pct": snapshot["mem_used_pct"],
        "mem_avail": snapshot["mem_available_mb"],
        "swap_pct": snapshot["swap_used_pct"],
        "cache_mb": snapshot["page_cache_mb"],
        "io_r": snapshot["disk_read_kbps"],
        "io_w": snapshot["disk_write_kbps"],
        "dirty_kb": snapshot["dirty_pages_kb"],
        "ctx_sw": snapshot["ctx_switches_ps"],
        "swappiness": snapshot["cur_swappiness"],
        "cache_press": snapshot["cur_cache_pressure"],
        "governor": snapshot["cur_governor"],
        "procs": snapshot["process_count"],
    }, separators=(",", ":"))  # Compact JSON (no spaces)


def run_bridge(port: str, interval: float, apply_optimizations: bool,
               log_path: str | None = None):
    """
    Main bridge loop: collect -> send -> receive -> (optionally apply).
    
    This is the heart of the CacheOptimate system. It runs continuously:
    1. Every `interval` seconds, collect a metrics snapshot
    2. Serialize it to JSON and send to ESP32 over serial
    3. Read ESP32's response
    4. If --apply is set and ESP32 returns recommendations, apply them
    """
    print(f"Opening serial port {port} at {BAUD_RATE} baud...")
    
    try:
        ser = serial.Serial(port, BAUD_RATE, timeout=SERIAL_TIMEOUT)
    except serial.SerialException as e:
        print(f"ERROR: Cannot open {port}: {e}")
        sys.exit(1)
    
    collector = MetricsCollector()
    
    # Log file for recording the session
    log_file = None
    if log_path:
        log_file = open(log_path, "a")
        print(f"Logging session to: {log_path}")
    
    print(f"\nWaiting for ESP32 to boot...")
    time.sleep(2)
    ser.reset_input_buffer()
    
    # Read boot message if available
    while ser.in_waiting > 0:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if line:
            print(f"  ESP32: {line}")
    
    print(f"\nBridge active! Sending metrics every {interval}s")
    print(f"Apply optimizations: {'YES' if apply_optimizations else 'NO'}")
    print(f"Press Ctrl+C to stop.\n")
    
    # Take initial reading for delta baselines
    collector.collect_snapshot("bridge")
    time.sleep(1)
    
    cycle = 0
    try:
        while True:
            cycle += 1
            cycle_start = time.time()
            
            # --- Step 1: Collect metrics ---
            snapshot = collector.collect_snapshot("bridge")
            
            # --- Step 2: Send to ESP32 ---
            msg = metrics_to_json(snapshot)
            ser.write((msg + "\n").encode("utf-8"))
            ser.flush()
            
            # --- Step 3: Read response ---
            response_json = None
            deadline = time.time() + SERIAL_TIMEOUT
            while time.time() < deadline:
                if ser.in_waiting > 0:
                    line = ser.readline().decode("utf-8", errors="replace").strip()
                    if line and line.startswith("{"):
                        try:
                            response_json = json.loads(line)
                            break
                        except json.JSONDecodeError:
                            pass
            
            # --- Step 4: Display status ---
            elapsed_ms = (time.time() - cycle_start) * 1000
            
            status_parts = [
                f"[{cycle:4d}]",
                f"CPU:{snapshot['cpu_temp']:.0f}°C",
                f"({snapshot['cpu_usage_0']:.0f}%/{snapshot['cpu_usage_1']:.0f}%/"
                f"{snapshot['cpu_usage_2']:.0f}%/{snapshot['cpu_usage_3']:.0f}%)",
                f"MEM:{snapshot['mem_used_pct']:.0f}%",
                f"IO:R{snapshot['disk_read_kbps']:.0f}/W{snapshot['disk_write_kbps']:.0f}",
            ]
            
            if response_json:
                status = response_json.get("status", "?")
                parse_us = response_json.get("parse_us", 0)
                status_parts.append(f"ESP32:{status}({parse_us}us)")
                
                # Check for optimization recommendations (Step 3 firmware)
                if apply_optimizations and "rec_swappiness" in response_json:
                    _apply_recommendations(response_json)
                    status_parts.append("APPLIED")
            else:
                status_parts.append("ESP32:no_response")
            
            status_parts.append(f"[{elapsed_ms:.0f}ms]")
            print("  ".join(status_parts))
            
            # --- Log if enabled ---
            if log_file:
                log_entry = {
                    "timestamp": datetime.now().isoformat(),
                    "cycle": cycle,
                    "metrics": snapshot,
                    "response": response_json,
                    "cycle_ms": round(elapsed_ms, 1),
                }
                log_file.write(json.dumps(log_entry) + "\n")
                log_file.flush()
            
            # --- Wait for next interval ---
            sleep_time = max(0, interval - (time.time() - cycle_start))
            if sleep_time > 0:
                time.sleep(sleep_time)
    
    except KeyboardInterrupt:
        print("\n\nBridge stopped by user.")
    finally:
        ser.close()
        if log_file:
            log_file.close()
        print(f"Completed {cycle} cycles.")


def _apply_recommendations(response: dict):
    """
    Apply ESP32's optimization recommendations.
    Delegates to apply_optimizations.py module.
    """
    try:
        from apply_optimizations import apply_recommendation
        apply_recommendation(response)
    except ImportError:
        pass  # apply_optimizations.py not yet available (that's OK during Step 2)
    except Exception as e:
        print(f"  [WARN] Failed to apply recommendation: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="CacheOptimate - ESP32 Serial Bridge"
    )
    parser.add_argument(
        "--port", type=str, default=None,
        help="Serial port (auto-detect if not specified)"
    )
    parser.add_argument(
        "--interval", type=float, default=2.0,
        help="Seconds between metric sends (default: 2.0)"
    )
    parser.add_argument(
        "--apply", action="store_true",
        help="Apply ESP32's optimization recommendations"
    )
    parser.add_argument(
        "--log", type=str, default=None,
        help="Path to save session log (JSONL format)"
    )
    args = parser.parse_args()
    
    print("=" * 55)
    print("  CacheOptimate - Serial Bridge")
    print("=" * 55)
    
    port = args.port or find_esp32_port()
    if not port:
        print("ERROR: No ESP32 found. Plug in and retry, or use --port.")
        sys.exit(1)
    
    run_bridge(port, args.interval, args.apply, args.log)


if __name__ == "__main__":
    main()
