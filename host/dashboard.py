#!/usr/bin/env python3
"""
=============================================================================
CacheOptimate - Live System Metrics Dashboard
=============================================================================

WHAT THIS DOES:
    Displays a live, auto-refreshing terminal dashboard showing all 20 system
    metrics in real-time. Uses curses (terminal graphics) to create a clean,
    organized display without scrolling.

WHY A DASHBOARD:
    When collecting training data, you want to SEE what's happening:
    - Verify metrics are being collected correctly
    - Observe how metrics change under different workloads
    - Spot anomalies (stuck sensors, impossible values)
    - Make the project visually engaging (educational value)

USAGE:
    python3 host/dashboard.py                     # Monitor only
    python3 host/dashboard.py --port /dev/ttyUSB0  # Also show ESP32 status

KEYBOARD SHORTCUTS:
    q       - Quit
    r       - Reset statistics
    space   - Pause/resume updates

HOW CURSES WORKS (EDUCATIONAL NOTE):
    'curses' is a library for creating text-based user interfaces in terminals.
    Instead of printing lines that scroll, you position text at exact
    coordinates (row, column). The terminal is treated as a 2D grid of
    characters. This is how htop, vim, and other TUI applications work.
=============================================================================
"""

import argparse
import curses
import os
import sys
import time

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))
from collect_metrics import MetricsCollector


def draw_bar(window, y: int, x: int, width: int, percentage: float,
             label: str = "") -> None:
    """
    Draw a horizontal progress bar using Unicode block characters.
    
    Example output: [████████░░░░░░░░] 52.3%
    
    This is a common pattern in terminal dashboards. The filled portion
    represents the percentage value, making it easy to scan visually.
    """
    bar_width = width - 8  # Leave room for percentage text
    filled = int(bar_width * min(100, max(0, percentage)) / 100)
    empty = bar_width - filled
    
    # Choose color based on severity
    if percentage > 90:
        color = curses.color_pair(1)  # Red - danger
    elif percentage > 70:
        color = curses.color_pair(3)  # Yellow - warning
    else:
        color = curses.color_pair(2)  # Green - good
    
    try:
        window.addstr(y, x, "[")
        window.addstr(y, x + 1, "█" * filled, color)
        window.addstr(y, x + 1 + filled, "░" * empty)
        window.addstr(y, x + 1 + bar_width, f"] {percentage:5.1f}%")
    except curses.error:
        pass  # Terminal too small - silently skip


def draw_dashboard(stdscr, port: str | None = None):
    """
    Main dashboard drawing loop.
    
    ARCHITECTURE:
        1. Initialize curses (colors, settings)
        2. Create metrics collector
        3. Loop forever:
           a. Collect metrics snapshot
           b. Clear screen
           c. Draw each section (CPU, Memory, I/O, Config)
           d. Refresh display
           e. Wait 1 second
    """
    # --- Initialize curses ---
    curses.curs_set(0)          # Hide cursor
    stdscr.nodelay(True)        # Non-blocking keyboard input
    stdscr.timeout(1000)        # Refresh every 1000ms
    
    # Set up colors (if terminal supports them)
    if curses.has_colors():
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_RED, -1)      # Danger
        curses.init_pair(2, curses.COLOR_GREEN, -1)     # Good
        curses.init_pair(3, curses.COLOR_YELLOW, -1)    # Warning
        curses.init_pair(4, curses.COLOR_CYAN, -1)      # Info
        curses.init_pair(5, curses.COLOR_MAGENTA, -1)   # Accent
    
    collector = MetricsCollector()
    paused = False
    cycle = 0
    
    # ESP32 serial (optional)
    ser = None
    if port:
        try:
            import serial
            ser = serial.Serial(port, 115200, timeout=0.5)
            time.sleep(2)
            ser.reset_input_buffer()
        except Exception as e:
            ser = None
    
    # Initial baseline reading
    collector.collect_snapshot("dashboard")
    time.sleep(1)
    
    while True:
        # --- Handle keyboard input ---
        try:
            key = stdscr.getch()
            if key == ord("q") or key == ord("Q"):
                break
            elif key == ord("r") or key == ord("R"):
                cycle = 0
            elif key == ord(" "):
                paused = not paused
        except curses.error:
            pass
        
        if paused:
            try:
                stdscr.addstr(0, 0, " PAUSED - press SPACE to resume ",
                              curses.A_REVERSE)
            except curses.error:
                pass
            stdscr.refresh()
            continue
        
        # --- Collect metrics ---
        cycle += 1
        snapshot = collector.collect_snapshot("dashboard")
        
        # --- Get terminal size ---
        max_y, max_x = stdscr.getmaxyx()
        
        if max_y < 20 or max_x < 60:
            stdscr.clear()
            try:
                stdscr.addstr(0, 0, "Terminal too small! Need at least 60x20.")
            except curses.error:
                pass
            stdscr.refresh()
            continue
        
        stdscr.clear()
        
        # --- Header ---
        row = 0
        title = " CacheOptimate - Live System Monitor "
        try:
            stdscr.addstr(row, (max_x - len(title)) // 2, title,
                          curses.A_BOLD | curses.A_REVERSE)
        except curses.error:
            pass
        
        row += 1
        timestamp = snapshot["timestamp"][:19]  # Trim microseconds
        try:
            stdscr.addstr(row, 2, f"Cycle: {cycle}  |  {timestamp}  |  "
                          f"q=quit  r=reset  space=pause",
                          curses.color_pair(4))
        except curses.error:
            pass
        
        # --- CPU Section ---
        row += 2
        try:
            stdscr.addstr(row, 2, "CPU", curses.A_BOLD | curses.color_pair(5))
            stdscr.addstr(row, 6, f"  Temperature: {snapshot['cpu_temp']:.1f}°C",
                          curses.color_pair(1 if snapshot['cpu_temp'] > 80 else 2))
        except curses.error:
            pass
        
        row += 1
        bar_width = min(40, max_x - 20)
        for i in range(4):
            try:
                label = f"  Core {i}: "
                stdscr.addstr(row, 2, label)
                draw_bar(stdscr, row, 2 + len(label), bar_width,
                         snapshot[f"cpu_usage_{i}"])
            except curses.error:
                pass
            row += 1
        
        # --- Load Average ---
        row += 1
        try:
            cores = os.cpu_count() or 4
            load_str = (f"Load Average:  1m={snapshot['load_1m']:.2f}  "
                        f"5m={snapshot['load_5m']:.2f}  "
                        f"15m={snapshot['load_15m']:.2f}  "
                        f"(saturated at {cores}.0)")
            color = curses.color_pair(1 if snapshot['load_1m'] > cores else 2)
            stdscr.addstr(row, 2, load_str, color)
        except curses.error:
            pass
        
        # --- Memory Section ---
        row += 2
        try:
            stdscr.addstr(row, 2, "MEMORY", curses.A_BOLD | curses.color_pair(5))
        except curses.error:
            pass
        
        row += 1
        try:
            stdscr.addstr(row, 2, "  RAM:  ")
            draw_bar(stdscr, row, 10, bar_width, snapshot["mem_used_pct"])
        except curses.error:
            pass
        
        row += 1
        try:
            stdscr.addstr(row, 2, "  Swap: ")
            draw_bar(stdscr, row, 10, bar_width, snapshot["swap_used_pct"])
        except curses.error:
            pass
        
        row += 1
        try:
            stdscr.addstr(row, 2,
                          f"  Available: {snapshot['mem_available_mb']:.0f} MB  |  "
                          f"Page Cache: {snapshot['page_cache_mb']:.0f} MB  |  "
                          f"Dirty: {snapshot['dirty_pages_kb']} KB")
        except curses.error:
            pass
        
        # --- I/O Section ---
        row += 2
        try:
            stdscr.addstr(row, 2, "DISK I/O",
                          curses.A_BOLD | curses.color_pair(5))
        except curses.error:
            pass
        
        row += 1
        try:
            stdscr.addstr(row, 2,
                          f"  Read:  {snapshot['disk_read_kbps']:8.1f} KB/s  |  "
                          f"Write: {snapshot['disk_write_kbps']:8.1f} KB/s  |  "
                          f"Ctx Switches: {snapshot['ctx_switches_ps']:.0f}/s")
        except curses.error:
            pass
        
        # --- Current Configuration ---
        row += 2
        try:
            stdscr.addstr(row, 2, "KERNEL CONFIG",
                          curses.A_BOLD | curses.color_pair(5))
        except curses.error:
            pass
        
        row += 1
        gov_names = {0: "performance", 1: "schedutil", 2: "ondemand",
                     3: "powersave", 4: "conservative"}
        gov_name = gov_names.get(snapshot["cur_governor"], "unknown")
        try:
            stdscr.addstr(row, 2,
                          f"  vm.swappiness={snapshot['cur_swappiness']}  |  "
                          f"vm.vfs_cache_pressure={snapshot['cur_cache_pressure']}  |  "
                          f"Governor={gov_name}")
        except curses.error:
            pass
        
        row += 1
        try:
            stdscr.addstr(row, 2,
                          f"  Processes: {snapshot['process_count']}",
                          curses.color_pair(4))
        except curses.error:
            pass
        
        # --- ESP32 Status (if connected) ---
        if ser:
            row += 2
            try:
                stdscr.addstr(row, 2, "ESP32",
                              curses.A_BOLD | curses.color_pair(5))
                if ser.in_waiting > 0:
                    line = ser.readline().decode("utf-8", errors="replace").strip()
                    stdscr.addstr(row, 8, f"  {line}", curses.color_pair(2))
                else:
                    stdscr.addstr(row, 8, "  (connected, waiting)",
                                  curses.color_pair(4))
            except curses.error:
                pass
        
        stdscr.refresh()


def main():
    parser = argparse.ArgumentParser(
        description="CacheOptimate - Live System Metrics Dashboard"
    )
    parser.add_argument(
        "--port", type=str, default=None,
        help="ESP32 serial port (optional, for showing ESP32 status)"
    )
    args = parser.parse_args()
    
    print("Starting dashboard... (press 'q' to quit)")
    time.sleep(0.5)
    
    try:
        curses.wrapper(draw_dashboard, args.port)
    except KeyboardInterrupt:
        pass
    
    print("Dashboard closed.")


if __name__ == "__main__":
    main()
