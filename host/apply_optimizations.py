#!/usr/bin/env python3
"""
=============================================================================
CacheOptimate - Apply Optimization Recommendations
=============================================================================

WHAT THIS DOES:
    Takes the ESP32's optimization recommendations (received as JSON) and
    applies them to the Linux kernel using the whitelisted sudo commands.

SECURITY LAYERS:
    Layer 1: ESP32 can only send JSON text - no command execution capability
    Layer 2: This script validates every value before applying
    Layer 3: Sudoers whitelist only allows 3 specific commands
    Layer 4: Values are range-checked (swappiness 0-100, etc.)
    Layer 5: Changes are logged for auditing

HOW KERNEL PARAMETER CHANGES WORK:
    Linux has two ways to change kernel parameters at runtime:
    
    1. sysctl: Changes parameters in /proc/sys/
       Example: 'sysctl -w vm.swappiness=30' writes 30 to /proc/sys/vm/swappiness
       These changes are TEMPORARY - they reset on reboot.
       This is perfect for us: if the optimizer makes a bad choice, reboot fixes it.
    
    2. Writing to /sys/: Changes hardware-related settings
       Example: Writing "performance" to /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
       Also temporary - resets on reboot.
    
    WHY TEMPORARY IS GOOD:
       If we accidentally set swappiness to 0 and the system runs out of RAM,
       a reboot restores the defaults. No permanent damage possible.

USAGE:
    # Usually called by serial_bridge.py automatically, but can test manually:
    python3 host/apply_optimizations.py --swappiness 30
    python3 host/apply_optimizations.py --cache-pressure 150
    python3 host/apply_optimizations.py --governor performance
    python3 host/apply_optimizations.py --swappiness 30 --cache-pressure 150 --governor schedutil

PREREQUISITES:
    Run setup/setup_sudoers.sh first to create the whitelist.
=============================================================================
"""

import argparse
import logging
import os
import subprocess
import sys
from datetime import datetime

# ---------------------------------------------------------------------------
# Value ranges for safety validation
# ---------------------------------------------------------------------------

# vm.swappiness: 0 = never swap, 100 = swap aggressively
# Values outside 0-100 are technically possible but meaningless
SWAPPINESS_MIN = 0
SWAPPINESS_MAX = 100

# vm.vfs_cache_pressure: 0 = never reclaim, 500+ = very aggressive reclaim
# The kernel default is 100. We allow 10-500 as a reasonable range.
CACHE_PRESSURE_MIN = 10
CACHE_PRESSURE_MAX = 500

# Valid CPU governor names
# These are the governors available on most Linux systems.
# Not all systems support all governors - we check before applying.
VALID_GOVERNORS = {"performance", "schedutil", "ondemand", "powersave", "conservative"}

# Governor index -> name mapping (matches collect_metrics.py encoding)
GOVERNOR_NAMES = {
    0: "performance",
    1: "schedutil",
    2: "ondemand",
    3: "powersave",
    4: "conservative",
}

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("apply_optimizations")


def validate_swappiness(value: int) -> bool:
    """Validate swappiness value is in safe range."""
    return SWAPPINESS_MIN <= value <= SWAPPINESS_MAX


def validate_cache_pressure(value: int) -> bool:
    """Validate cache pressure value is in safe range."""
    return CACHE_PRESSURE_MIN <= value <= CACHE_PRESSURE_MAX


def validate_governor(name: str) -> bool:
    """Check if governor is valid AND available on this system."""
    if name not in VALID_GOVERNORS:
        return False
    
    # Check what governors this system actually supports
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors") as f:
            available = f.read().strip().split()
            return name in available
    except (IOError, OSError):
        return False


def apply_swappiness(value: int) -> bool:
    """
    Set vm.swappiness via sysctl.
    
    WHAT vm.swappiness DOES:
        Controls the kernel's tendency to move memory pages to swap space.
        
        value=0:   Kernel avoids swapping almost entirely. Good when you have
                   plenty of RAM and want maximum performance (RAM is ~1000x
                   faster than SSD for random access).
        
        value=60:  Default. Balanced between RAM usage and swap.
        
        value=100: Kernel aggressively moves inactive pages to swap, freeing
                   RAM for page cache. Good for I/O-heavy workloads where
                   caching files in RAM matters more than keeping old memory.
    """
    if not validate_swappiness(value):
        log.error(f"Swappiness {value} out of range [{SWAPPINESS_MIN}-{SWAPPINESS_MAX}]")
        return False
    
    try:
        result = subprocess.run(
            ["sudo", "sysctl", "-w", f"vm.swappiness={value}"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            log.info(f"Set vm.swappiness = {value}")
            return True
        else:
            log.error(f"sysctl failed: {result.stderr.strip()}")
            return False
    except subprocess.TimeoutExpired:
        log.error("sysctl timed out")
        return False
    except OSError as e:
        log.error(f"Cannot run sysctl: {e}")
        return False


def apply_cache_pressure(value: int) -> bool:
    """
    Set vm.vfs_cache_pressure via sysctl.
    
    WHAT vm.vfs_cache_pressure DOES:
        Controls how aggressively the kernel reclaims memory used for
        directory and inode caches (filesystem metadata).
        
        value=50:  Keep filesystem metadata in cache longer. Good when you're
                   accessing many small files repeatedly (e.g., compilation
                   with thousands of header files).
        
        value=100: Default. Balanced reclaim rate.
        
        value=200+: Aggressively reclaim metadata cache. Good for workloads
                    that do large sequential reads (databases, video editing)
                    where freeing that memory for page cache helps more.
    """
    if not validate_cache_pressure(value):
        log.error(f"Cache pressure {value} out of range [{CACHE_PRESSURE_MIN}-{CACHE_PRESSURE_MAX}]")
        return False
    
    try:
        result = subprocess.run(
            ["sudo", "sysctl", "-w", f"vm.vfs_cache_pressure={value}"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            log.info(f"Set vm.vfs_cache_pressure = {value}")
            return True
        else:
            log.error(f"sysctl failed: {result.stderr.strip()}")
            return False
    except subprocess.TimeoutExpired:
        log.error("sysctl timed out")
        return False
    except OSError as e:
        log.error(f"Cannot run sysctl: {e}")
        return False


def apply_governor(name: str) -> bool:
    """
    Set the CPU frequency governor for all cores.
    
    WHAT CPU GOVERNORS DO:
        The governor controls how the CPU scales its clock frequency.
        Higher frequency = faster but more power and heat.
        
        'performance':  Always max frequency. Best raw speed.
                       Use for: benchmarks, compilation, gaming.
        
        'schedutil':    Kernel scheduler decides frequency based on workload.
                       Use for: general usage (modern, efficient default).
        
        'ondemand':     Scale up quickly when CPU is busy, scale down when idle.
                       Use for: servers, variable workloads (legacy alternative
                       to schedutil, common on Raspberry Pi).
        
        'powersave':    Always minimum frequency. Saves power and heat.
                       Use for: laptops on battery, overheating systems.
    
    HOW WE SET IT:
        We write the governor name to each CPU core's scaling_governor file.
        Can't use 'echo >' with sudo (shell redirection), so we use 'tee'
        which reads from stdin and writes to a file.
    """
    if not validate_governor(name):
        log.error(f"Governor '{name}' is not valid or not available on this system")
        return False
    
    success = True
    num_cores = os.cpu_count() or 1
    
    for core in range(num_cores):
        gov_path = f"/sys/devices/system/cpu/cpu{core}/cpufreq/scaling_governor"
        
        if not os.path.exists(gov_path):
            continue  # Some cores might be offline
        
        try:
            result = subprocess.run(
                ["sudo", "tee", gov_path],
                input=name, capture_output=True, text=True, timeout=5
            )
            if result.returncode != 0:
                log.error(f"Failed to set governor for cpu{core}: {result.stderr.strip()}")
                success = False
        except (subprocess.TimeoutExpired, OSError) as e:
            log.error(f"Error setting governor for cpu{core}: {e}")
            success = False
    
    if success:
        log.info(f"Set CPU governor = {name} (all {num_cores} cores)")
    
    return success


def apply_recommendation(recommendation: dict) -> dict:
    """
    Apply a complete recommendation from the ESP32.
    
    Expected format (from ESP32 step3 firmware):
    {
        "rec_swappiness": 30,
        "rec_cache_pressure": 150,
        "rec_governor": 1,        # Index: 0=performance, 1=schedutil, etc.
        "confidence": 0.85
    }
    
    Returns a dict with applied status for each parameter.
    """
    results = {"applied": [], "skipped": [], "failed": []}
    
    # --- Apply swappiness ---
    if "rec_swappiness" in recommendation:
        value = int(recommendation["rec_swappiness"])
        if apply_swappiness(value):
            results["applied"].append(f"swappiness={value}")
        else:
            results["failed"].append(f"swappiness={value}")
    
    # --- Apply cache pressure ---
    if "rec_cache_pressure" in recommendation:
        value = int(recommendation["rec_cache_pressure"])
        if apply_cache_pressure(value):
            results["applied"].append(f"cache_pressure={value}")
        else:
            results["failed"].append(f"cache_pressure={value}")
    
    # --- Apply governor ---
    if "rec_governor" in recommendation:
        gov_idx = int(recommendation["rec_governor"])
        gov_name = GOVERNOR_NAMES.get(gov_idx)
        if gov_name:
            if apply_governor(gov_name):
                results["applied"].append(f"governor={gov_name}")
            else:
                results["failed"].append(f"governor={gov_name}")
        else:
            results["skipped"].append(f"governor_index={gov_idx} (unknown)")
    
    return results


def get_current_config() -> dict:
    """Read the current kernel configuration (for display/comparison)."""
    config = {}
    
    try:
        r = subprocess.run(["sysctl", "-n", "vm.swappiness"],
                           capture_output=True, text=True, timeout=2)
        config["swappiness"] = int(r.stdout.strip())
    except (subprocess.TimeoutExpired, ValueError, OSError):
        config["swappiness"] = "unknown"
    
    try:
        r = subprocess.run(["sysctl", "-n", "vm.vfs_cache_pressure"],
                           capture_output=True, text=True, timeout=2)
        config["cache_pressure"] = int(r.stdout.strip())
    except (subprocess.TimeoutExpired, ValueError, OSError):
        config["cache_pressure"] = "unknown"
    
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") as f:
            config["governor"] = f.read().strip()
    except (IOError, OSError):
        config["governor"] = "unknown"
    
    return config


def main():
    """CLI interface for manual testing of optimizations."""
    parser = argparse.ArgumentParser(
        description="CacheOptimate - Apply system optimizations"
    )
    parser.add_argument(
        "--swappiness", type=int, default=None,
        help=f"Set vm.swappiness ({SWAPPINESS_MIN}-{SWAPPINESS_MAX})"
    )
    parser.add_argument(
        "--cache-pressure", type=int, default=None,
        help=f"Set vm.vfs_cache_pressure ({CACHE_PRESSURE_MIN}-{CACHE_PRESSURE_MAX})"
    )
    parser.add_argument(
        "--governor", type=str, default=None,
        choices=sorted(VALID_GOVERNORS),
        help="Set CPU frequency governor"
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Show current configuration and exit"
    )
    args = parser.parse_args()
    
    print("=" * 50)
    print("  CacheOptimate - Apply Optimizations")
    print("=" * 50)
    
    # Show current config
    current = get_current_config()
    print(f"\n  Current configuration:")
    print(f"    vm.swappiness        = {current['swappiness']}")
    print(f"    vm.vfs_cache_pressure = {current['cache_pressure']}")
    print(f"    CPU governor         = {current['governor']}")
    
    if args.show:
        return
    
    if args.swappiness is None and args.cache_pressure is None and args.governor is None:
        print("\n  No changes requested. Use --swappiness, --cache-pressure, or --governor.")
        print("  Use --show to display current values.")
        return
    
    print(f"\n  Applying changes:")
    
    if args.swappiness is not None:
        apply_swappiness(args.swappiness)
    
    if args.cache_pressure is not None:
        apply_cache_pressure(args.cache_pressure)
    
    if args.governor is not None:
        apply_governor(args.governor)
    
    # Show updated config
    updated = get_current_config()
    print(f"\n  Updated configuration:")
    print(f"    vm.swappiness        = {updated['swappiness']}")
    print(f"    vm.vfs_cache_pressure = {updated['cache_pressure']}")
    print(f"    CPU governor         = {updated['governor']}")


if __name__ == "__main__":
    main()
