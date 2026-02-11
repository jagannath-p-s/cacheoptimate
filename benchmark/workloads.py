#!/usr/bin/env python3
"""
=============================================================================
CacheOptimate - Synthetic Workload Generators
=============================================================================

WHAT THIS DOES:
    Generates controlled, repeatable workloads to benchmark system performance.
    Each workload stresses a different system component (CPU, memory, disk I/O)
    so we can measure how kernel parameter tuning affects each scenario.

WHY SYNTHETIC WORKLOADS:
    Real workloads (compiling, browsing, gaming) are hard to reproduce exactly.
    Synthetic workloads are:
    1. Repeatable - same workload every time for fair comparison
    2. Controllable - we can dial up/down the intensity
    3. Targeted - stress specific subsystems in isolation
    4. Measurable - clear start/end with quantifiable output

THE WORKLOADS:
    1. CPU Intensive:    Matrix multiplication (pure compute, tests governor)
    2. Memory Intensive: Large array random access (tests page cache, swappiness)
    3. I/O Intensive:    File read/write cycles (tests vfs_cache_pressure)
    4. Mixed:            Combination simulating real-world usage
    5. Context Switch:   Many threads doing small work (tests scheduler)

USAGE:
    # Run a specific workload
    python3 benchmark/workloads.py cpu --duration 10
    python3 benchmark/workloads.py memory --duration 10
    python3 benchmark/workloads.py io --duration 10
    
    # Usually called by run_benchmarks.py, not directly
=============================================================================
"""

import argparse
import math
import os
import random
import sys
import tempfile
import threading
import time


class WorkloadResult:
    """Result from a workload run, with timing and throughput metrics."""
    
    def __init__(self, name: str, duration: float, operations: int,
                 throughput: float, unit: str):
        self.name = name
        self.duration = duration          # Actual wall-clock time (seconds)
        self.operations = operations      # Total operations completed
        self.throughput = throughput       # Operations per second
        self.unit = unit                  # Unit of measurement
    
    def __repr__(self):
        return (f"WorkloadResult(name={self.name}, duration={self.duration:.2f}s, "
                f"ops={self.operations}, throughput={self.throughput:.1f} {self.unit})")


def workload_cpu(duration: float = 10.0) -> WorkloadResult:
    """
    CPU-intensive workload: matrix multiplication.
    
    WHY MATRIX MULTIPLICATION:
        It's pure arithmetic with predictable memory access patterns.
        Performance scales linearly with CPU frequency, making it a good
        test for governor settings. The CPU stays at 100% utilization,
        so 'performance' governor should give the best results here.
    
    WHAT WE MEASURE:
        MFLOPS (Mega Floating-point Operations Per Second)
        Higher = better CPU performance.
    """
    print(f"  Running CPU workload for {duration}s...")
    
    # Size chosen to fit in L2 cache (~256KB for most CPUs)
    # This ensures we're measuring CPU speed, not memory bandwidth
    size = 64
    total_flops = 0
    iterations = 0
    
    # Pre-allocate matrices as flat lists (avoid numpy dependency in benchmark)
    a = [random.random() for _ in range(size * size)]
    b = [random.random() for _ in range(size * size)]
    c = [0.0] * (size * size)
    
    start = time.time()
    while time.time() - start < duration:
        # Simple matrix multiply: C = A * B
        for i in range(size):
            for j in range(size):
                total = 0.0
                for k in range(size):
                    total += a[i * size + k] * b[k * size + j]
                c[i * size + j] = total
        
        # Each matrix multiply does size^3 multiply-add operations = 2*size^3 FLOPs
        total_flops += 2 * size * size * size
        iterations += 1
    
    elapsed = time.time() - start
    mflops = total_flops / elapsed / 1e6
    
    return WorkloadResult("cpu", elapsed, iterations, mflops, "MFLOPS")


def workload_memory(duration: float = 10.0) -> WorkloadResult:
    """
    Memory-intensive workload: random access across a large array.
    
    WHY RANDOM ACCESS:
        Sequential memory access is fast because CPUs prefetch data.
        Random access defeats prefetching and stresses the memory subsystem.
        This tests whether having more free RAM (lower swappiness) helps,
        and whether page cache settings affect memory-bound workloads.
    
    WHAT WE MEASURE:
        Million random accesses per second (M acc/s)
        Higher = better memory subsystem performance.
    """
    print(f"  Running memory workload for {duration}s...")
    
    # Allocate a large array (larger than L3 cache, ~6-8 MB)
    # This forces actual RAM access, not cached access
    array_size = 4 * 1024 * 1024  # 4M entries * 8 bytes = 32 MB
    data = bytearray(array_size)
    
    # Fill with random data
    for i in range(0, array_size, 4096):
        data[i] = random.randint(0, 255)
    
    total_accesses = 0
    start = time.time()
    
    # Pre-generate random indices for speed
    batch_size = 10000
    
    while time.time() - start < duration:
        # Generate random indices
        indices = [random.randint(0, array_size - 1) for _ in range(batch_size)]
        
        # Random read/write pattern
        checksum = 0
        for idx in indices:
            checksum ^= data[idx]
            data[idx] = checksum & 0xFF
        
        total_accesses += batch_size
    
    elapsed = time.time() - start
    m_accesses = total_accesses / elapsed / 1e6
    
    return WorkloadResult("memory", elapsed, total_accesses, m_accesses, "M acc/s")


def workload_io(duration: float = 10.0) -> WorkloadResult:
    """
    I/O-intensive workload: file read/write cycles.
    
    WHY FILE I/O:
        This is where vfs_cache_pressure matters most. The kernel caches
        file metadata (inodes, directory entries) and file data (page cache).
        
        With low cache_pressure: metadata stays cached, repeated file access
        is fast. Good for workloads with many small files (compilation).
        
        With high cache_pressure: metadata is reclaimed quickly, freeing
        RAM. Good for workloads with large sequential reads.
    
    WHAT WE MEASURE:
        MB/s of file I/O throughput.
        Higher = better I/O performance with current cache settings.
    """
    print(f"  Running I/O workload for {duration}s...")
    
    # Create a temp directory for our test files
    tmpdir = tempfile.mkdtemp(prefix="cacheoptimate_bench_")
    
    # Test with multiple small files (stresses metadata caching)
    block_size = 4096         # 4 KB blocks (typical filesystem block size)
    file_size = 64 * 1024     # 64 KB per file
    blocks_per_file = file_size // block_size
    data_block = os.urandom(block_size)  # Random data to prevent compression
    
    total_bytes = 0
    file_count = 0
    start = time.time()
    
    try:
        while time.time() - start < duration:
            # Write a file
            filepath = os.path.join(tmpdir, f"bench_{file_count}.dat")
            with open(filepath, "wb") as f:
                for _ in range(blocks_per_file):
                    f.write(data_block)
            total_bytes += file_size
            
            # Read it back
            with open(filepath, "rb") as f:
                while f.read(block_size):
                    pass
            total_bytes += file_size
            
            # Delete it (stresses metadata operations)
            os.unlink(filepath)
            file_count += 1
    finally:
        # Clean up temp directory
        try:
            for f in os.listdir(tmpdir):
                os.unlink(os.path.join(tmpdir, f))
            os.rmdir(tmpdir)
        except OSError:
            pass
    
    elapsed = time.time() - start
    mb_per_sec = total_bytes / elapsed / (1024 * 1024)
    
    return WorkloadResult("io", elapsed, file_count, mb_per_sec, "MB/s")


def workload_mixed(duration: float = 10.0) -> WorkloadResult:
    """
    Mixed workload: simulates realistic system usage with concurrent 
    CPU, memory, and I/O operations.
    
    This is the most realistic test because real workloads aren't purely
    one thing. A compilation, for example, involves:
    - CPU: parsing, optimization, code generation
    - I/O: reading source files, writing object files
    - Memory: symbol tables, AST nodes, caches
    
    The optimizer should find a balance that helps all three.
    """
    print(f"  Running mixed workload for {duration}s...")
    
    total_operations = 0
    results_lock = threading.Lock()
    
    def cpu_worker():
        nonlocal total_operations
        size = 32
        a = [random.random() for _ in range(size * size)]
        b = [random.random() for _ in range(size * size)]
        c = [0.0] * (size * size)
        
        while time.time() < deadline:
            for i in range(size):
                for j in range(size):
                    total = 0.0
                    for k in range(size):
                        total += a[i * size + k] * b[k * size + j]
                    c[i * size + j] = total
            with results_lock:
                total_operations += 1
    
    def io_worker():
        nonlocal total_operations
        tmpdir = tempfile.mkdtemp(prefix="cacheoptimate_mixed_")
        block = os.urandom(4096)
        try:
            count = 0
            while time.time() < deadline:
                fp = os.path.join(tmpdir, f"m_{count}.dat")
                with open(fp, "wb") as f:
                    for _ in range(16):
                        f.write(block)
                with open(fp, "rb") as f:
                    f.read()
                os.unlink(fp)
                count += 1
                with results_lock:
                    total_operations += 1
        finally:
            try:
                for f in os.listdir(tmpdir):
                    os.unlink(os.path.join(tmpdir, f))
                os.rmdir(tmpdir)
            except OSError:
                pass
    
    def memory_worker():
        nonlocal total_operations
        data = bytearray(1024 * 1024)
        while time.time() < deadline:
            for _ in range(1000):
                idx = random.randint(0, len(data) - 1)
                data[idx] = (data[idx] + 1) & 0xFF
            with results_lock:
                total_operations += 1
    
    start = time.time()
    deadline = start + duration
    
    # Run workers concurrently
    threads = [
        threading.Thread(target=cpu_worker),
        threading.Thread(target=io_worker),
        threading.Thread(target=memory_worker),
    ]
    
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    
    elapsed = time.time() - start
    ops_per_sec = total_operations / elapsed
    
    return WorkloadResult("mixed", elapsed, total_operations, ops_per_sec, "ops/s")


def workload_context_switch(duration: float = 10.0) -> WorkloadResult:
    """
    Context switch workload: many threads doing tiny amounts of work.
    
    Forces the kernel scheduler to rapidly switch between threads,
    testing how CPU governor and scheduler interact. High context
    switches can indicate the system needs 'performance' governor
    to minimize the switching overhead.
    """
    print(f"  Running context switch workload for {duration}s...")
    
    total_switches = 0
    lock = threading.Lock()
    barrier = threading.Barrier(8)  # 8 threads syncing = lots of switching
    
    def switch_worker():
        nonlocal total_switches
        count = 0
        while time.time() < deadline:
            try:
                barrier.wait(timeout=0.1)
                count += 1
            except threading.BrokenBarrierError:
                barrier.reset()
        with lock:
            total_switches += count
    
    start = time.time()
    deadline = start + duration
    
    threads = [threading.Thread(target=switch_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    
    elapsed = time.time() - start
    switches_per_sec = total_switches / elapsed
    
    return WorkloadResult("context_switch", elapsed, total_switches,
                          switches_per_sec, "switches/s")


# Map of workload names to functions
WORKLOADS = {
    "cpu": workload_cpu,
    "memory": workload_memory,
    "io": workload_io,
    "mixed": workload_mixed,
    "context_switch": workload_context_switch,
}


def run_workload(name: str, duration: float = 10.0) -> WorkloadResult:
    """Run a named workload and return the result."""
    if name not in WORKLOADS:
        raise ValueError(f"Unknown workload: {name}. Available: {list(WORKLOADS.keys())}")
    return WORKLOADS[name](duration)


def main():
    parser = argparse.ArgumentParser(
        description="CacheOptimate - Run synthetic workloads"
    )
    parser.add_argument(
        "workload", type=str, nargs="?", default="all",
        choices=list(WORKLOADS.keys()) + ["all"],
        help="Workload to run (default: all)"
    )
    parser.add_argument(
        "--duration", type=float, default=10.0,
        help="Duration per workload in seconds (default: 10)"
    )
    args = parser.parse_args()
    
    print("=" * 55)
    print("  CacheOptimate - Workload Runner")
    print("=" * 55)
    
    if args.workload == "all":
        names = list(WORKLOADS.keys())
    else:
        names = [args.workload]
    
    results = []
    for name in names:
        print(f"\n--- {name.upper()} ---")
        result = run_workload(name, args.duration)
        results.append(result)
        print(f"  Result: {result.throughput:.1f} {result.unit} "
              f"({result.operations} ops in {result.duration:.2f}s)")
    
    print(f"\n{'=' * 55}")
    print(f"  Summary")
    print(f"{'=' * 55}")
    for r in results:
        print(f"  {r.name:<16} {r.throughput:>10.1f} {r.unit}")
    print()


if __name__ == "__main__":
    main()
