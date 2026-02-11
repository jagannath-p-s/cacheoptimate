#!/usr/bin/env python3
"""
=============================================================================
CacheOptimate - System Capability Checker
=============================================================================

WHAT THIS DOES:
    Scans your Linux system to discover what performance knobs are available.
    This is the first thing to run - it tells you exactly what your system
    supports before you try to tune anything.

WHY THIS MATTERS:
    Different Linux systems expose different tuning capabilities:
    - Desktop Intel CPUs use 'intel_pstate' driver (governors: performance, schedutil)
    - Raspberry Pi uses 'cpufreq' driver (governors: ondemand, powersave, performance)
    - Virtual machines may not expose thermal sensors at all
    
    This script detects YOUR system's capabilities so the rest of the project
    can adapt accordingly.

USAGE:
    python3 setup/check_system.py

EDUCATIONAL NOTES:
    Linux exposes hardware information through two virtual filesystems:
    - /proc : Process and kernel information (CPU stats, memory, etc.)
    - /sys  : Hardware device attributes (thermal sensors, CPU governors, etc.)
    These aren't real files on disk - the kernel generates them on-the-fly
    when you read them. This is a core Linux concept called "everything is a file."
=============================================================================
"""

import os
import glob
import platform
import subprocess
import sys


def print_header(title: str) -> None:
    """Print a formatted section header."""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def print_check(label: str, value: str, status: str = "ok") -> None:
    """Print a single check result with status indicator."""
    symbols = {"ok": "[OK]", "warn": "[!!]", "fail": "[XX]", "info": "[--]"}
    symbol = symbols.get(status, "[??]")
    print(f"  {symbol} {label}: {value}")


def check_platform() -> None:
    """
    Check basic platform information.
    
    We need Linux for this project because we read directly from /proc and /sys,
    which are Linux-specific virtual filesystems. macOS and Windows use completely
    different mechanisms for system monitoring.
    """
    print_header("Platform Information")
    
    print_check("OS", platform.system(),
                "ok" if platform.system() == "Linux" else "fail")
    print_check("Distribution", platform.freedesktop_os_release().get("PRETTY_NAME", "Unknown"))
    print_check("Kernel", platform.release())
    print_check("Architecture", platform.machine())
    print_check("Python", platform.python_version(),
                "ok" if sys.version_info >= (3, 8) else "fail")
    
    if platform.system() != "Linux":
        print("\n  FATAL: This project requires Linux (Kali, Raspberry Pi OS, Ubuntu, etc.)")
        sys.exit(1)


def check_cpu() -> dict:
    """
    Detect CPU information and available frequency governors.
    
    CPU governors control how the CPU scales its frequency:
    - 'performance': Always run at maximum frequency (fastest, most power)
    - 'powersave':   Always run at minimum frequency (slowest, least power)  
    - 'schedutil':   Let the kernel scheduler decide (balanced, modern default)
    - 'ondemand':    Scale up when busy, scale down when idle (legacy balanced)
    
    The governor choice directly affects application performance and is one of
    the parameters our TinyML model will learn to optimize.
    """
    print_header("CPU Information")
    
    result = {"cores": 0, "governors": [], "driver": "unknown"}
    
    # CPU model name from /proc/cpuinfo
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if "model name" in line:
                    model = line.split(":")[1].strip()
                    print_check("CPU Model", model)
                    break
    except Exception as e:
        print_check("CPU Model", f"Error reading: {e}", "fail")
    
    # Core count
    try:
        cores = os.cpu_count() or 0
        result["cores"] = cores
        print_check("CPU Cores", str(cores))
    except Exception:
        print_check("CPU Cores", "Unknown", "warn")
    
    # CPU frequency scaling driver
    # This tells us HOW the CPU frequency is controlled.
    # 'intel_pstate' is common on Intel CPUs, 'acpi-cpufreq' on AMD/older systems
    driver_path = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_driver"
    try:
        with open(driver_path) as f:
            driver = f.read().strip()
            result["driver"] = driver
            print_check("Frequency Driver", driver)
    except FileNotFoundError:
        print_check("Frequency Driver", "Not available (VM or container?)", "warn")
    
    # Available governors - these are what we can actually set
    gov_path = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors"
    try:
        with open(gov_path) as f:
            governors = f.read().strip().split()
            result["governors"] = governors
            print_check("Available Governors", ", ".join(governors))
    except FileNotFoundError:
        print_check("Available Governors", "None (frequency scaling not supported)", "warn")
    
    # Current governor
    cur_gov_path = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
    try:
        with open(cur_gov_path) as f:
            current = f.read().strip()
            print_check("Current Governor", current, "info")
    except FileNotFoundError:
        print_check("Current Governor", "Unknown", "warn")
    
    return result


def check_thermal() -> dict:
    """
    Detect available thermal sensors.
    
    CPU temperature is a crucial input for our model because:
    - High temps may indicate the system should scale BACK performance
    - Low temps indicate headroom to push performance higher
    - Thermal throttling (automatic slowdown at ~100C) hurts performance badly
    
    Linux exposes thermal sensors via /sys/class/thermal/thermal_zone*/
    Each zone has a 'type' (what it measures) and 'temp' (millidegrees Celsius).
    """
    print_header("Thermal Sensors")
    
    result = {"zones": []}
    zones = sorted(glob.glob("/sys/class/thermal/thermal_zone*"))
    
    if not zones:
        print_check("Thermal Zones", "None found (temperature monitoring unavailable)", "warn")
        return result
    
    for zone_path in zones:
        zone_name = os.path.basename(zone_path)
        try:
            with open(os.path.join(zone_path, "type")) as f:
                sensor_type = f.read().strip()
            with open(os.path.join(zone_path, "temp")) as f:
                # Temperature is in millidegrees Celsius (e.g., 62000 = 62.0°C)
                temp_mc = int(f.read().strip())
                temp_c = temp_mc / 1000.0
            
            result["zones"].append({"path": zone_path, "type": sensor_type})
            print_check(f"{zone_name} ({sensor_type})", f"{temp_c:.1f}°C")
        except Exception as e:
            print_check(zone_name, f"Error: {e}", "warn")
    
    return result


def check_memory() -> None:
    """
    Check memory and swap configuration.
    
    Two key kernel parameters we'll tune:
    - vm.swappiness (0-100): How eager the kernel is to move memory pages to swap.
      Lower = prefer keeping things in RAM. Higher = more willing to swap out.
    - vm.vfs_cache_pressure (0-500+): How eager the kernel is to reclaim inode/dentry
      cache memory. Lower = keep filesystem metadata cached longer.
      
    These directly affect performance depending on the workload:
    - Compilation: benefits from high vfs_cache_pressure (lots of file lookups)
    - Databases: benefits from low swappiness (keep data in RAM)
    """
    print_header("Memory Configuration")
    
    try:
        with open("/proc/meminfo") as f:
            meminfo = {}
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    key = parts[0].strip()
                    val = parts[1].strip().split()[0]  # Value in kB
                    meminfo[key] = int(val)
        
        total_gb = meminfo.get("MemTotal", 0) / 1024 / 1024
        available_gb = meminfo.get("MemAvailable", 0) / 1024 / 1024
        cached_mb = meminfo.get("Cached", 0) / 1024
        swap_total_gb = meminfo.get("SwapTotal", 0) / 1024 / 1024
        
        print_check("Total RAM", f"{total_gb:.1f} GB")
        print_check("Available RAM", f"{available_gb:.1f} GB")
        print_check("Page Cache", f"{cached_mb:.0f} MB",
                     "info")
        print_check("Swap Total", f"{swap_total_gb:.1f} GB",
                     "ok" if swap_total_gb > 0 else "warn")
    except Exception as e:
        print_check("Memory", f"Error: {e}", "fail")
    
    # Current tunable values
    try:
        result = subprocess.run(["sysctl", "vm.swappiness"], capture_output=True, text=True)
        swappiness = result.stdout.strip().split("=")[-1].strip()
        print_check("vm.swappiness", swappiness, "info")
    except Exception:
        print_check("vm.swappiness", "Cannot read", "warn")
    
    try:
        result = subprocess.run(["sysctl", "vm.vfs_cache_pressure"], capture_output=True, text=True)
        cache_pressure = result.stdout.strip().split("=")[-1].strip()
        print_check("vm.vfs_cache_pressure", cache_pressure, "info")
    except Exception:
        print_check("vm.vfs_cache_pressure", "Cannot read", "warn")


def check_esp32() -> None:
    """
    Check if an ESP32 is connected via USB.
    
    The ESP32 with a CP2102 (Silicon Labs) USB-UART bridge typically appears as:
    - /dev/ttyUSB0 on most Linux systems
    - The lsusb output shows 'Silicon Labs CP210x' or similar
    
    If the ESP32 isn't plugged in, that's fine - this check just tells you
    the current state.
    """
    print_header("ESP32 Connection")
    
    # Check for serial devices
    usb_devices = glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*")
    
    if usb_devices:
        for dev in usb_devices:
            print_check("Serial Device", dev)
    else:
        print_check("Serial Devices", "None found - plug in your ESP32!", "warn")
    
    # Check lsusb for Silicon Labs / CP2102
    try:
        result = subprocess.run(["lsusb"], capture_output=True, text=True)
        found_esp = False
        for line in result.stdout.strip().split("\n"):
            lower = line.lower()
            if "cp210" in lower or "silicon" in lower or "esp" in lower:
                print_check("USB Device", line.strip())
                found_esp = True
        if not found_esp:
            print_check("USB Device", "No CP2102/ESP32 detected in lsusb", "warn")
    except FileNotFoundError:
        print_check("lsusb", "Command not found", "warn")
    
    # Check user permissions for serial ports
    import grp
    username = os.environ.get("USER", "unknown")
    try:
        dialout_members = grp.getgrnam("dialout").gr_mem
        if username in dialout_members:
            print_check("Serial Permission", f"User '{username}' is in 'dialout' group")
        else:
            print_check("Serial Permission",
                        f"User '{username}' NOT in 'dialout' group - run: sudo usermod -aG dialout {username}",
                        "warn")
    except KeyError:
        # Some distros use 'uucp' instead of 'dialout'
        try:
            uucp_members = grp.getgrnam("uucp").gr_mem
            if username in uucp_members:
                print_check("Serial Permission", f"User '{username}' is in 'uucp' group")
            else:
                print_check("Serial Permission", f"Check group permissions for serial access", "warn")
        except KeyError:
            print_check("Serial Permission", "Could not determine serial group", "warn")


def check_io() -> None:
    """
    Check disk I/O capabilities.
    
    We monitor disk I/O because it directly affects how useful page cache
    tuning is. On fast SSDs, cache misses are cheap. On slow HDDs, having
    the right cache settings can make a huge difference.
    """
    print_header("Disk I/O")
    
    try:
        with open("/proc/diskstats") as f:
            lines = f.readlines()
        
        # Find main block devices (skip partitions and loop devices)
        for line in lines:
            parts = line.split()
            if len(parts) >= 14:
                device = parts[2]
                # Skip loop devices and partitions (names ending in digits for non-nvme)
                if device.startswith("loop") or device.startswith("ram"):
                    continue
                # Only show main devices (sda, nvme0n1, etc.)
                if device.startswith("sd") and device[-1].isdigit():
                    continue
                if device.startswith("nvme") and "p" in device:
                    continue
                
                reads = int(parts[5])   # Sectors read
                writes = int(parts[9])  # Sectors written
                print_check(f"/dev/{device}", f"reads={reads} sectors, writes={writes} sectors", "info")
    except Exception as e:
        print_check("Disk Stats", f"Error: {e}", "warn")


def main():
    """Run all system checks and print a summary."""
    print("\n" + "=" * 60)
    print("  CacheOptimate - System Capability Report")
    print("=" * 60)
    print("  This report shows what your system supports.")
    print("  Green [OK] = ready, Yellow [!!] = warning, Red [XX] = problem")
    
    check_platform()
    cpu_info = check_cpu()
    thermal_info = check_thermal()
    check_memory()
    check_io()
    check_esp32()
    
    # Summary
    print_header("Summary - What CacheOptimate Can Tune On This System")
    
    if cpu_info["governors"]:
        print(f"  - CPU Governor: can switch between {', '.join(cpu_info['governors'])}")
    else:
        print("  - CPU Governor: NOT available on this system")
    
    print("  - vm.swappiness: adjustable (controls swap eagerness)")
    print("  - vm.vfs_cache_pressure: adjustable (controls filesystem cache reclaim)")
    
    if thermal_info["zones"]:
        print(f"  - Temperature monitoring: {len(thermal_info['zones'])} sensor(s) available")
    else:
        print("  - Temperature monitoring: NOT available")
    
    print(f"\n  System has {cpu_info['cores']} CPU cores for affinity tuning")
    print(f"  CPU frequency driver: {cpu_info['driver']}")
    
    print("\n" + "=" * 60)
    print("  System check complete. See warnings above if any.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
