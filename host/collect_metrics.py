#!/usr/bin/env python3
"""
=============================================================================
CacheOptimate - System Metrics Collector
=============================================================================

WHAT THIS DOES:
    Reads 20 real-time system performance metrics from Linux virtual filesystems
    (/proc and /sys) and saves them as labeled CSV data for TinyML training.

THE 20 METRICS WE COLLECT:
    CPU (5 features):
        1.  cpu_temp        - CPU package temperature in Celsius
        2.  cpu_usage_0     - Core 0 usage percentage (0-100)
        3.  cpu_usage_1     - Core 1 usage percentage (0-100)
        4.  cpu_usage_2     - Core 2 usage percentage (0-100)
        5.  cpu_usage_3     - Core 3 usage percentage (0-100)
    
    Load (3 features):
        6.  load_1m         - 1-minute load average
        7.  load_5m         - 5-minute load average
        8.  load_15m        - 15-minute load average
    
    Memory (4 features):
        9.  mem_used_pct    - RAM usage percentage
        10. mem_available_mb - Available RAM in MB
        11. swap_used_pct   - Swap usage percentage
        12. page_cache_mb   - Page cache size in MB
    
    I/O (4 features):
        13. disk_read_kbps  - Disk read speed (KB/s)
        14. disk_write_kbps - Disk write speed (KB/s)
        15. dirty_pages_kb  - Dirty (unwritten) pages in KB
        16. ctx_switches_ps - Context switches per second
    
    Current Config (4 features):
        17. cur_swappiness      - Current vm.swappiness value
        18. cur_cache_pressure  - Current vm.vfs_cache_pressure value
        19. cur_governor        - Current CPU governor (encoded as integer)
        20. process_count       - Number of running processes

WHY THESE SPECIFIC METRICS:
    Each metric gives the ML model a different "view" of system state:
    - CPU metrics: Is the system compute-bound?
    - Memory metrics: Is there memory pressure? Is swapping happening?
    - I/O metrics: Are we disk-bound? Would better caching help?
    - Load averages: What's the overall system demand trend?
    - Current config: What are the current tuning parameters? (baseline)

    Together, these 20 numbers form a "snapshot" of system health that the
    model learns to map to optimal tuning parameters.

HOW LINUX EXPOSES THESE:
    /proc/stat         - CPU time counters (user, system, idle per core)
    /proc/meminfo      - Memory statistics (total, free, cached, swap, etc.)
    /proc/loadavg      - Load averages and process counts
    /proc/diskstats    - Disk I/O counters (reads, writes, sectors)
    /proc/vmstat       - Virtual memory statistics (context switches, etc.)
    /sys/class/thermal - Temperature sensors
    /sys/devices/system/cpu - CPU frequency and governor settings

USAGE:
    # Collect for 5 minutes, label as "idle"
    python3 host/collect_metrics.py --duration 300 --label idle

    # Collect for 10 minutes, label as "compilation"
    python3 host/collect_metrics.py --duration 600 --label compilation

    # Collect with custom interval (every 2 seconds instead of default 1)
    python3 host/collect_metrics.py --duration 120 --interval 2 --label web_browsing

LABELS:
    idle           - System sitting idle (baseline)
    web_browsing   - Active web browsing (Firefox/Chrome)
    compilation    - Compiling code (make, gcc, cargo, etc.)
    io_heavy       - Heavy disk I/O (copying files, database queries)
    memory_heavy   - Memory-intensive work (large datasets, VMs)
    mixed          - General mixed usage
=============================================================================
"""

import argparse
import csv
import glob
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


# ---------------------------------------------------------------------------
# Metric field names - these become CSV column headers
# ---------------------------------------------------------------------------
METRIC_FIELDS = [
    "timestamp",
    "label",
    # CPU
    "cpu_temp",
    "cpu_usage_0", "cpu_usage_1", "cpu_usage_2", "cpu_usage_3",
    # Load
    "load_1m", "load_5m", "load_15m",
    # Memory
    "mem_used_pct", "mem_available_mb", "swap_used_pct", "page_cache_mb",
    # I/O
    "disk_read_kbps", "disk_write_kbps", "dirty_pages_kb", "ctx_switches_ps",
    # Current config
    "cur_swappiness", "cur_cache_pressure", "cur_governor", "process_count",
    # Target optimal config (filled during labeling/training, empty during collection)
    "opt_swappiness", "opt_cache_pressure", "opt_governor",
]

# Governor name -> integer encoding for the ML model
# The model works with numbers, not strings, so we encode governor names.
GOVERNOR_ENCODING = {
    "performance": 0,
    "schedutil": 1,
    "ondemand": 2,
    "powersave": 3,
    "conservative": 4,
}


class MetricsCollector:
    """
    Collects system performance metrics from Linux virtual filesystems.
    
    DESIGN CHOICE - Reading /proc directly vs using psutil:
        We read /proc files directly for educational value - you see exactly
        which kernel interfaces provide each metric. In production, you'd use
        the psutil library which wraps these same files with a nicer API.
        
        For temperature, we DO fall back to psutil when /sys/class/thermal
        doesn't provide what we need, since thermal sensor paths vary widely.
    """
    
    def __init__(self):
        # Previous CPU times - needed to calculate per-core usage percentages
        # CPU usage = (busy_time_delta / total_time_delta) * 100
        # We need two readings to compute the delta.
        self._prev_cpu_times = None
        
        # Previous disk stats - needed to calculate read/write speeds
        self._prev_disk_stats = None
        self._prev_disk_time = None
        
        # Previous context switch count
        self._prev_ctx_switches = None
        self._prev_ctx_time = None
        
        # Detect thermal zone path
        self._thermal_path = self._find_thermal_zone()
        
        # Detect the main block device for I/O monitoring
        self._disk_device = self._find_main_disk()
        
        # Number of CPU cores
        self._num_cores = os.cpu_count() or 4
    
    def _find_thermal_zone(self) -> str | None:
        """
        Find the best thermal sensor for CPU temperature.
        
        Linux thermal zones are in /sys/class/thermal/thermal_zone*/
        Each has a 'type' file describing what it measures.
        We prefer 'x86_pkg_temp' (Intel package temp) or 'cpu-thermal' (ARM/RPi).
        """
        preferred_types = ["x86_pkg_temp", "cpu-thermal", "soc-thermal", "acpitz"]
        
        zones = sorted(glob.glob("/sys/class/thermal/thermal_zone*"))
        for pref in preferred_types:
            for zone in zones:
                try:
                    with open(os.path.join(zone, "type")) as f:
                        if f.read().strip() == pref:
                            return os.path.join(zone, "temp")
                except (IOError, OSError):
                    continue
        
        # Fall back to first available zone
        if zones:
            return os.path.join(zones[0], "temp")
        return None
    
    def _find_main_disk(self) -> str | None:
        """
        Find the main block device name for I/O monitoring.
        We look for the root filesystem's underlying device.
        """
        try:
            with open("/proc/diskstats") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 14:
                        device = parts[2]
                        # Prefer sda, nvme0n1 (whole disks, not partitions)
                        if device in ("sda", "nvme0n1", "vda", "mmcblk0"):
                            return device
            # If no preferred device found, use first sd* or nvme* device
            with open("/proc/diskstats") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 14:
                        device = parts[2]
                        if device.startswith("sd") and not device[-1].isdigit():
                            return device
                        if device.startswith("nvme") and "p" not in device:
                            return device
        except (IOError, OSError):
            pass
        return None
    
    def read_cpu_temp(self) -> float:
        """
        Read CPU temperature in degrees Celsius.
        
        The thermal zone file contains temperature in millidegrees Celsius.
        Example: 62000 means 62.0°C
        
        WHY TEMPERATURE MATTERS FOR OPTIMIZATION:
            If the CPU is hot (>80°C), we should recommend 'schedutil' or
            'powersave' governor to reduce heat. If it's cool (<50°C), there's
            headroom to use 'performance' governor for maximum speed.
        """
        if self._thermal_path:
            try:
                with open(self._thermal_path) as f:
                    return int(f.read().strip()) / 1000.0
            except (IOError, ValueError):
                pass
        return 0.0
    
    def read_cpu_usage(self) -> list[float]:
        """
        Read per-core CPU usage percentages.
        
        HOW CPU USAGE IS CALCULATED:
            /proc/stat contains cumulative CPU time counters for each core:
            cpu0 <user> <nice> <system> <idle> <iowait> <irq> <softirq> <steal>
            
            Each value is in "jiffies" (kernel time units, typically 10ms each).
            To get percentage, we need TWO readings:
            
            usage% = (busy_delta / total_delta) * 100
            where:
              busy_delta = (user + system + nice + irq + softirq + steal) change
              total_delta = busy_delta + idle_delta + iowait_delta
            
            This is exactly how tools like 'top' and 'htop' calculate CPU%.
        """
        try:
            with open("/proc/stat") as f:
                lines = f.readlines()
        except (IOError, OSError):
            return [0.0] * self._num_cores
        
        current_times = {}
        for line in lines:
            # Lines like: cpu0 12345 678 910 111213 ...
            if line.startswith("cpu") and line[3] != " ":
                parts = line.split()
                core_name = parts[0]  # "cpu0", "cpu1", etc.
                times = [int(x) for x in parts[1:8]]  # 7 time values
                current_times[core_name] = times
        
        if self._prev_cpu_times is None:
            # First reading - can't calculate delta yet
            self._prev_cpu_times = current_times
            return [0.0] * self._num_cores
        
        usages = []
        for i in range(self._num_cores):
            core = f"cpu{i}"
            if core in current_times and core in self._prev_cpu_times:
                prev = self._prev_cpu_times[core]
                curr = current_times[core]
                
                # Calculate deltas
                # Index: 0=user 1=nice 2=system 3=idle 4=iowait 5=irq 6=softirq
                busy_delta = sum(curr[j] - prev[j] for j in [0, 1, 2, 5, 6])
                idle_delta = (curr[3] - prev[3]) + (curr[4] - prev[4])
                total_delta = busy_delta + idle_delta
                
                if total_delta > 0:
                    usages.append(round(busy_delta / total_delta * 100, 1))
                else:
                    usages.append(0.0)
            else:
                usages.append(0.0)
        
        self._prev_cpu_times = current_times
        return usages
    
    def read_load_average(self) -> tuple[float, float, float]:
        """
        Read system load averages (1-minute, 5-minute, 15-minute).
        
        WHAT LOAD AVERAGE MEANS:
            It's the average number of processes waiting to run.
            On a 4-core system:
            - load < 4.0: cores have idle time (system isn't saturated)
            - load = 4.0: all cores are busy (optimal utilization)
            - load > 4.0: processes are queuing up (system is overloaded)
            
            The 1m/5m/15m values show the trend:
            - 1m >> 15m: load is increasing (problem developing)
            - 1m << 15m: load is decreasing (recovering)
        """
        try:
            with open("/proc/loadavg") as f:
                parts = f.read().split()
                return float(parts[0]), float(parts[1]), float(parts[2])
        except (IOError, ValueError):
            return 0.0, 0.0, 0.0
    
    def read_memory(self) -> dict[str, float]:
        """
        Read memory statistics from /proc/meminfo.
        
        KEY MEMORY CONCEPTS:
            MemTotal:     Total physical RAM
            MemAvailable: RAM available for new applications (includes reclaimable cache)
            Cached:       Page cache - files read from disk kept in RAM for speed
            Buffers:      Metadata cache for filesystem structures
            SwapTotal:    Total swap space (disk used as overflow RAM)
            SwapFree:     Unused swap space
            Dirty:        Pages modified in cache but not yet written to disk
            
        WHY PAGE CACHE MATTERS:
            When you read a file, Linux keeps it in RAM (page cache). Next time
            you need it, it's already in memory - no slow disk read needed.
            vfs_cache_pressure controls how aggressively this cache is reclaimed.
        """
        meminfo = {}
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    parts = line.split(":")
                    if len(parts) == 2:
                        key = parts[0].strip()
                        val_parts = parts[1].strip().split()
                        meminfo[key] = int(val_parts[0])  # Value in kB
        except (IOError, OSError):
            pass
        
        total = meminfo.get("MemTotal", 1)  # Avoid division by zero
        available = meminfo.get("MemAvailable", 0)
        cached = meminfo.get("Cached", 0) + meminfo.get("Buffers", 0)
        swap_total = meminfo.get("SwapTotal", 1)
        swap_free = meminfo.get("SwapFree", 0)
        dirty = meminfo.get("Dirty", 0)
        
        used_pct = round((1 - available / total) * 100, 1)
        swap_used_pct = round((1 - swap_free / max(swap_total, 1)) * 100, 1)
        
        return {
            "mem_used_pct": used_pct,
            "mem_available_mb": round(available / 1024, 1),
            "swap_used_pct": swap_used_pct,
            "page_cache_mb": round(cached / 1024, 1),
            "dirty_pages_kb": dirty,
        }
    
    def read_disk_io(self) -> dict[str, float]:
        """
        Read disk I/O rates from /proc/diskstats.
        
        HOW DISK I/O IS MEASURED:
            /proc/diskstats has cumulative counters for each disk:
            - Field 6: sectors read (each sector = 512 bytes)
            - Field 10: sectors written
            
            Like CPU usage, we need two readings to calculate the rate:
            rate_kbps = (sectors_delta * 512 / 1024) / time_delta
        """
        if not self._disk_device:
            return {"disk_read_kbps": 0.0, "disk_write_kbps": 0.0}
        
        try:
            with open("/proc/diskstats") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 14 and parts[2] == self._disk_device:
                        sectors_read = int(parts[5])
                        sectors_written = int(parts[9])
                        now = time.time()
                        
                        if self._prev_disk_stats is None:
                            self._prev_disk_stats = (sectors_read, sectors_written)
                            self._prev_disk_time = now
                            return {"disk_read_kbps": 0.0, "disk_write_kbps": 0.0}
                        
                        dt = now - self._prev_disk_time
                        if dt <= 0:
                            dt = 1.0
                        
                        # Sectors are 512 bytes each, convert to KB/s
                        read_kbps = (sectors_read - self._prev_disk_stats[0]) * 512 / 1024 / dt
                        write_kbps = (sectors_written - self._prev_disk_stats[1]) * 512 / 1024 / dt
                        
                        self._prev_disk_stats = (sectors_read, sectors_written)
                        self._prev_disk_time = now
                        
                        return {
                            "disk_read_kbps": round(max(0, read_kbps), 1),
                            "disk_write_kbps": round(max(0, write_kbps), 1),
                        }
        except (IOError, OSError):
            pass
        
        return {"disk_read_kbps": 0.0, "disk_write_kbps": 0.0}
    
    def read_context_switches(self) -> float:
        """
        Read context switches per second from /proc/vmstat.
        
        WHAT ARE CONTEXT SWITCHES:
            When the kernel switches the CPU from running one process to another,
            that's a context switch. It involves saving/restoring registers, cache
            state, memory mappings, etc.
            
            High context switches indicate:
            - Many competing processes (high contention)
            - Lots of I/O waits (processes sleeping and waking)
            - Potential benefit from CPU affinity tuning
            
            Typical values: 1,000-50,000/sec depending on workload.
        """
        try:
            with open("/proc/vmstat") as f:
                for line in f:
                    if line.startswith("ctxt "):
                        count = int(line.split()[1])
                        now = time.time()
                        
                        if self._prev_ctx_switches is None:
                            self._prev_ctx_switches = count
                            self._prev_ctx_time = now
                            return 0.0
                        
                        dt = now - self._prev_ctx_time
                        if dt <= 0:
                            dt = 1.0
                        
                        rate = (count - self._prev_ctx_switches) / dt
                        self._prev_ctx_switches = count
                        self._prev_ctx_time = now
                        
                        return round(max(0, rate), 0)
        except (IOError, OSError):
            pass
        return 0.0
    
    def read_current_config(self) -> dict[str, float]:
        """
        Read the current kernel tuning parameters.
        
        These are both inputs to the model (what's currently set) and
        the targets we're trying to optimize. The model learns:
        "Given THIS system state, THESE parameters work best."
        """
        result = {
            "cur_swappiness": 60,       # Default
            "cur_cache_pressure": 100,  # Default
            "cur_governor": 1,          # schedutil
        }
        
        # Read vm.swappiness
        try:
            out = subprocess.run(
                ["sysctl", "-n", "vm.swappiness"],
                capture_output=True, text=True, timeout=2
            )
            result["cur_swappiness"] = int(out.stdout.strip())
        except (subprocess.TimeoutExpired, ValueError, OSError):
            pass
        
        # Read vm.vfs_cache_pressure
        try:
            out = subprocess.run(
                ["sysctl", "-n", "vm.vfs_cache_pressure"],
                capture_output=True, text=True, timeout=2
            )
            result["cur_cache_pressure"] = int(out.stdout.strip())
        except (subprocess.TimeoutExpired, ValueError, OSError):
            pass
        
        # Read current governor
        try:
            with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") as f:
                gov = f.read().strip()
                result["cur_governor"] = GOVERNOR_ENCODING.get(gov, 1)
        except (IOError, OSError):
            pass
        
        return result
    
    def read_process_count(self) -> int:
        """
        Read the number of running/runnable processes from /proc/loadavg.
        
        The 4th field of /proc/loadavg is "running/total" processes.
        Example: "2/345" means 2 running out of 345 total.
        """
        try:
            with open("/proc/loadavg") as f:
                parts = f.read().split()
                # Field 4 is "running/total"
                return int(parts[3].split("/")[1])
        except (IOError, ValueError, IndexError):
            return 0
    
    def collect_snapshot(self, label: str) -> dict:
        """
        Collect a single snapshot of all 20 metrics.
        
        Returns a dictionary with all metric fields filled in.
        This is the main function called every collection interval.
        """
        # Read all metrics
        cpu_temp = self.read_cpu_temp()
        cpu_usage = self.read_cpu_usage()
        load_1m, load_5m, load_15m = self.read_load_average()
        mem = self.read_memory()
        io = self.read_disk_io()
        ctx = self.read_context_switches()
        config = self.read_current_config()
        proc_count = self.read_process_count()
        
        # Pad or truncate CPU usage to exactly 4 cores
        while len(cpu_usage) < 4:
            cpu_usage.append(0.0)
        cpu_usage = cpu_usage[:4]
        
        return {
            "timestamp": datetime.now().isoformat(),
            "label": label,
            "cpu_temp": cpu_temp,
            "cpu_usage_0": cpu_usage[0],
            "cpu_usage_1": cpu_usage[1],
            "cpu_usage_2": cpu_usage[2],
            "cpu_usage_3": cpu_usage[3],
            "load_1m": load_1m,
            "load_5m": load_5m,
            "load_15m": load_15m,
            "mem_used_pct": mem["mem_used_pct"],
            "mem_available_mb": mem["mem_available_mb"],
            "swap_used_pct": mem["swap_used_pct"],
            "page_cache_mb": mem["page_cache_mb"],
            "disk_read_kbps": io["disk_read_kbps"],
            "disk_write_kbps": io["disk_write_kbps"],
            "dirty_pages_kb": mem["dirty_pages_kb"],
            "ctx_switches_ps": ctx,
            "cur_swappiness": config["cur_swappiness"],
            "cur_cache_pressure": config["cur_cache_pressure"],
            "cur_governor": config["cur_governor"],
            "process_count": proc_count,
            # Optimal values filled later during labeling/training
            "opt_swappiness": "",
            "opt_cache_pressure": "",
            "opt_governor": "",
        }


def main():
    parser = argparse.ArgumentParser(
        description="CacheOptimate - Collect system metrics for TinyML training"
    )
    parser.add_argument(
        "--duration", type=int, default=60,
        help="Collection duration in seconds (default: 60)"
    )
    parser.add_argument(
        "--interval", type=float, default=1.0,
        help="Seconds between samples (default: 1.0)"
    )
    parser.add_argument(
        "--label", type=str, default="unlabeled",
        choices=["idle", "web_browsing", "compilation", "io_heavy",
                 "memory_heavy", "mixed", "gaming", "unlabeled"],
        help="Workload label for this collection session"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output CSV path (default: data/<label>_<timestamp>.csv)"
    )
    args = parser.parse_args()
    
    # Determine output path
    if args.output:
        output_path = args.output
    else:
        data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
        os.makedirs(data_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(data_dir, f"{args.label}_{timestamp}.csv")
    
    print("=" * 55)
    print("  CacheOptimate - System Metrics Collector")
    print("=" * 55)
    print(f"  Label:      {args.label}")
    print(f"  Duration:   {args.duration}s")
    print(f"  Interval:   {args.interval}s")
    print(f"  Samples:    ~{int(args.duration / args.interval)}")
    print(f"  Output:     {output_path}")
    print("=" * 55)
    print()
    print("Collecting... (Ctrl+C to stop early)")
    print()
    
    collector = MetricsCollector()
    
    # Take an initial reading to establish baselines for delta calculations
    collector.collect_snapshot(args.label)
    time.sleep(args.interval)
    
    # Open CSV file and write header
    with open(output_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        
        samples = 0
        start_time = time.time()
        
        try:
            while time.time() - start_time < args.duration:
                snapshot = collector.collect_snapshot(args.label)
                writer.writerow(snapshot)
                csvfile.flush()  # Write immediately (don't buffer)
                samples += 1
                
                # Print progress every 10 samples
                if samples % 10 == 0:
                    elapsed = time.time() - start_time
                    remaining = args.duration - elapsed
                    print(
                        f"  [{samples:4d} samples] "
                        f"CPU: {snapshot['cpu_temp']:.0f}°C "
                        f"({snapshot['cpu_usage_0']:.0f}%/{snapshot['cpu_usage_1']:.0f}%/"
                        f"{snapshot['cpu_usage_2']:.0f}%/{snapshot['cpu_usage_3']:.0f}%) "
                        f"MEM: {snapshot['mem_used_pct']:.0f}% "
                        f"IO: R={snapshot['disk_read_kbps']:.0f} W={snapshot['disk_write_kbps']:.0f} KB/s "
                        f"[{remaining:.0f}s left]"
                    )
                
                time.sleep(args.interval)
        
        except KeyboardInterrupt:
            print("\n  Collection stopped by user.")
    
    elapsed = time.time() - start_time
    print(f"\n  Done! Collected {samples} samples in {elapsed:.1f}s")
    print(f"  Saved to: {output_path}")
    print(f"  File size: {os.path.getsize(output_path) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
