#!/usr/bin/env python3
"""
=============================================================================
CacheOptimate - Dataset Preparation Pipeline
=============================================================================

WHAT THIS DOES:
    Takes the raw CSV files from data collection (host/collect_metrics.py)
    and prepares them for neural network training:
    
    1. LOAD:      Read all CSV files from data/ directory
    2. CLEAN:     Remove invalid rows, handle missing values
    3. LABEL:     Generate optimal configuration targets for training
    4. NORMALIZE: Scale all features to [0, 1] range
    5. SPLIT:     Create train/validation/test sets (70/15/15)
    6. SAVE:      Export processed data as numpy arrays

WHY EACH STEP IS NEEDED:

    CLEANING:
        Real data always has problems - sensors that return 0, timestamps
        where collection was interrupted, etc. Neural networks perform poorly
        on dirty data, so we clean it first.
    
    NORMALIZATION:
        Neural networks work best when all inputs are in similar ranges.
        CPU temperature (30-100°C) and context switches (0-100,000/s) are
        very different scales. If we fed them raw, the model would mostly
        ignore the small-valued features. Normalizing to [0,1] gives every
        feature equal importance initially - the model then learns which
        features actually matter.
        
        Formula: normalized = (value - min) / (max - min)
        
        We save the min/max values so we can:
        - Apply the same normalization to new data during inference
        - Convert model outputs back to real values
    
    TRAIN/VAL/TEST SPLIT:
        - Training set (70%): Model learns from this data
        - Validation set (15%): Used during training to detect overfitting
        - Test set (15%): Final evaluation only - never seen during training
        
        If training accuracy is high but test accuracy is low, the model
        has "memorized" the training data instead of learning patterns.
        This is called overfitting and is the most common ML failure mode.

LABELING STRATEGY:
    Since we collect metrics under different workloads, we need target values
    (what the model should predict). Two approaches:
    
    1. RULE-BASED (used here): Expert rules map workload patterns to optimal
       configurations. Simple, transparent, and sufficient for our small model.
       
       Example rules:
       - High CPU temp + high usage -> schedutil governor, swappiness=30
       - Low CPU usage + high I/O -> performance governor, high cache_pressure
       - High memory pressure -> low swappiness (keep things in RAM)
    
    2. SEARCH-BASED (optional advanced): Try multiple configurations per
       workload state and measure actual performance. Use the best one as
       the target. More accurate but requires hours of data collection.

USAGE:
    python3 training/prepare_dataset.py
    python3 training/prepare_dataset.py --data-dir data/ --output-dir training/processed/

OUTPUT:
    training/processed/
    ├── X_train.npy      - Training features (N, 20)
    ├── y_train.npy      - Training targets (N, 3)
    ├── X_val.npy        - Validation features
    ├── y_val.npy        - Validation targets
    ├── X_test.npy       - Test features
    ├── y_test.npy       - Test targets
    ├── normalization.json - Min/max values for each feature
    └── dataset_info.json  - Dataset statistics and metadata
=============================================================================
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

# Feature columns we use as model inputs (the 20 metrics)
FEATURE_COLUMNS = [
    "cpu_temp",
    "cpu_usage_0", "cpu_usage_1", "cpu_usage_2", "cpu_usage_3",
    "load_1m", "load_5m", "load_15m",
    "mem_used_pct", "mem_available_mb", "swap_used_pct", "page_cache_mb",
    "disk_read_kbps", "disk_write_kbps", "dirty_pages_kb", "ctx_switches_ps",
    "cur_swappiness", "cur_cache_pressure", "cur_governor", "process_count",
]

# Target columns the model will predict
TARGET_COLUMNS = [
    "opt_swappiness",       # Optimal vm.swappiness (0-100)
    "opt_cache_pressure",   # Optimal vm.vfs_cache_pressure (10-500)
    "opt_governor",         # Optimal governor index (0-4)
]

# Normalization ranges for targets (used to scale outputs to [0,1])
TARGET_RANGES = {
    "opt_swappiness": (0, 100),
    "opt_cache_pressure": (10, 500),
    "opt_governor": (0, 4),
}


def load_csv_files(data_dir: str) -> list[dict]:
    """
    Load all CSV files from the data directory.
    
    Each CSV file is from one collection session (e.g., idle_20240101_120000.csv).
    We combine them all into a single dataset.
    """
    all_rows = []
    csv_files = sorted(Path(data_dir).glob("*.csv"))
    
    if not csv_files:
        print(f"  WARNING: No CSV files found in {data_dir}")
        print(f"  Run collect_metrics.py first to generate training data.")
        return all_rows
    
    for csv_path in csv_files:
        print(f"  Loading: {csv_path.name}")
        try:
            with open(csv_path, "r") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                all_rows.extend(rows)
                print(f"    -> {len(rows)} rows, label='{rows[0].get('label', 'unknown')}'")
        except Exception as e:
            print(f"    -> ERROR: {e}")
    
    return all_rows


def generate_optimal_targets(row: dict) -> dict:
    """
    Generate optimal configuration targets using expert rules.
    
    THIS IS THE "BRAIN" OF THE LABELING:
        We look at the current system state and determine what the optimal
        kernel parameters should be. The ML model learns to replicate these
        rules from data, which means it can generalize to states we haven't
        explicitly coded rules for.
    
    WHY RULES-BASED:
        For a small educational model, rules work well because:
        1. They're transparent - you can read and understand the logic
        2. They're fast to compute - no expensive search needed
        3. They capture real system administration knowledge
        4. The model can learn smooth interpolations between rule boundaries
    
    RULES:
        The rules consider three main signals:
        1. CPU load (is the system compute-bound?)
        2. Memory pressure (is the system memory-bound?)
        3. I/O activity (is the system I/O-bound?)
        
        Each signal combination maps to a different optimal configuration.
    """
    try:
        # Parse numeric values
        cpu_avg = np.mean([
            float(row.get("cpu_usage_0", 0)),
            float(row.get("cpu_usage_1", 0)),
            float(row.get("cpu_usage_2", 0)),
            float(row.get("cpu_usage_3", 0)),
        ])
        cpu_temp = float(row.get("cpu_temp", 50))
        mem_used = float(row.get("mem_used_pct", 50))
        swap_used = float(row.get("swap_used_pct", 0))
        io_read = float(row.get("disk_read_kbps", 0))
        io_write = float(row.get("disk_write_kbps", 0))
        io_total = io_read + io_write
        load_1m = float(row.get("load_1m", 0))
        cache_mb = float(row.get("page_cache_mb", 0))
        dirty_kb = float(row.get("dirty_pages_kb", 0))
    except (ValueError, TypeError):
        # Default safe values if parsing fails
        return {"opt_swappiness": 60, "opt_cache_pressure": 100, "opt_governor": 1}
    
    # --- Determine optimal swappiness ---
    # High memory usage -> low swappiness (keep things in RAM)
    # Low memory usage + high I/O -> moderate swappiness (free RAM for cache)
    if mem_used > 80 or swap_used > 20:
        opt_swappiness = 10  # Memory pressure: minimize swapping
    elif mem_used > 60:
        opt_swappiness = 30  # Moderate usage: slight preference for RAM
    elif io_total > 5000:  # High I/O
        opt_swappiness = 70  # Free RAM for page cache
    else:
        opt_swappiness = 60  # Default - balanced
    
    # --- Determine optimal vfs_cache_pressure ---
    # High I/O with many file operations -> low pressure (keep metadata cached)
    # High memory pressure -> high pressure (reclaim cache for applications)
    if mem_used > 85:
        opt_cache_pressure = 200  # Aggressively reclaim for application memory
    elif io_total > 10000 and dirty_kb > 1000:
        opt_cache_pressure = 60   # Heavy I/O: keep metadata cached
    elif io_total > 5000:
        opt_cache_pressure = 80   # Moderate I/O: slightly favor cache
    elif cache_mb > 2000 and mem_used > 70:
        opt_cache_pressure = 150  # Large cache eating needed RAM
    else:
        opt_cache_pressure = 100  # Default - balanced
    
    # --- Determine optimal governor ---
    # 0=performance, 1=schedutil, 2=ondemand, 3=powersave
    if cpu_temp > 85:
        opt_governor = 1  # Hot: use schedutil to avoid overheating
    elif cpu_avg > 70 and cpu_temp < 75:
        opt_governor = 0  # High CPU demand, cool enough: performance
    elif cpu_avg < 10 and io_total < 100:
        opt_governor = 3  # Idle: save power (powersave if available, else schedutil)
    elif load_1m > os.cpu_count():
        opt_governor = 0  # Overloaded: need max speed
    else:
        opt_governor = 1  # Default: schedutil (balanced, modern)
    
    return {
        "opt_swappiness": opt_swappiness,
        "opt_cache_pressure": opt_cache_pressure,
        "opt_governor": opt_governor,
    }


def clean_and_label(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """
    Clean raw data and generate labels.
    
    Returns:
        features: numpy array of shape (N, 20)
        targets: numpy array of shape (N, 3)
    """
    features_list = []
    targets_list = []
    skipped = 0
    
    for row in rows:
        try:
            # Extract features
            feature_values = []
            valid = True
            for col in FEATURE_COLUMNS:
                val = float(row.get(col, 0))
                if np.isnan(val) or np.isinf(val):
                    valid = False
                    break
                feature_values.append(val)
            
            if not valid:
                skipped += 1
                continue
            
            # Generate optimal targets if not already labeled
            if row.get("opt_swappiness", "") == "" or row.get("opt_swappiness") is None:
                targets = generate_optimal_targets(row)
            else:
                targets = {
                    "opt_swappiness": float(row["opt_swappiness"]),
                    "opt_cache_pressure": float(row["opt_cache_pressure"]),
                    "opt_governor": float(row["opt_governor"]),
                }
            
            target_values = [
                targets["opt_swappiness"],
                targets["opt_cache_pressure"],
                targets["opt_governor"],
            ]
            
            features_list.append(feature_values)
            targets_list.append(target_values)
        
        except (ValueError, TypeError, KeyError) as e:
            skipped += 1
            continue
    
    print(f"  Processed: {len(features_list)} valid rows, {skipped} skipped")
    
    return np.array(features_list, dtype=np.float32), np.array(targets_list, dtype=np.float32)


def normalize_features(features: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    Normalize features to [0, 1] range using min-max scaling.
    
    WHY MIN-MAX INSTEAD OF Z-SCORE:
        Min-max scaling maps to a bounded [0,1] range, which:
        1. Works better with TFLite quantization (int8 maps cleanly to [0,1])
        2. Is simpler to implement on ESP32 (no mean/std needed)
        3. Makes the model inputs interpretable (0 = minimum, 1 = maximum)
        
        Z-score (mean/std) is better when you have outliers, but our metrics
        have natural bounds (CPU% is 0-100, temperature is 20-110, etc.).
    
    Returns:
        normalized: array of same shape, values in [0, 1]
        normalization: dict mapping column name to {min, max}
    """
    normalization = {}
    normalized = np.copy(features)
    
    for i, col in enumerate(FEATURE_COLUMNS):
        col_min = float(np.min(features[:, i]))
        col_max = float(np.max(features[:, i]))
        
        # Avoid division by zero for constant columns
        if col_max - col_min < 1e-6:
            col_max = col_min + 1.0
        
        normalized[:, i] = (features[:, i] - col_min) / (col_max - col_min)
        normalization[col] = {"min": col_min, "max": col_max}
    
    return normalized, normalization


def normalize_targets(targets: np.ndarray) -> np.ndarray:
    """
    Normalize targets to [0, 1] using known ranges.
    
    Unlike features (where we learn min/max from data), targets have
    known valid ranges. This makes the ESP32 inference simpler - it
    just multiplies output by the range to get real values.
    """
    normalized = np.copy(targets)
    
    for i, col in enumerate(TARGET_COLUMNS):
        t_min, t_max = TARGET_RANGES[col]
        normalized[:, i] = (targets[:, i] - t_min) / (t_max - t_min)
        # Clip to [0, 1] in case of out-of-range values
        normalized[:, i] = np.clip(normalized[:, i], 0, 1)
    
    return normalized


def generate_synthetic_data(num_samples: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic training data when real data isn't available yet.
    
    WHY SYNTHETIC DATA:
        Collecting real data requires running workloads for hours. For initial
        model development and testing, synthetic data lets us:
        1. Verify the training pipeline works end-to-end
        2. Test the model architecture before committing to data collection
        3. Provide a starting point model for Step 3 firmware testing
        
        The synthetic data simulates realistic system states by modeling
        correlations between metrics (e.g., high CPU usage correlates with
        high temperature, high I/O correlates with high dirty pages, etc.)
    
    WHEN TO REPLACE WITH REAL DATA:
        Once you've collected real data using collect_metrics.py, retrain
        with that data for much better accuracy on your specific system.
    """
    print(f"  Generating {num_samples} synthetic training samples...")
    np.random.seed(42)  # Reproducible results
    
    features_list = []
    targets_list = []
    
    # Define workload archetypes
    workloads = {
        "idle": {"cpu_range": (0, 10), "mem_range": (30, 50), "io_range": (0, 100)},
        "web": {"cpu_range": (10, 40), "mem_range": (40, 70), "io_range": (50, 500)},
        "compile": {"cpu_range": (60, 100), "mem_range": (50, 80), "io_range": (500, 20000)},
        "io_heavy": {"cpu_range": (10, 40), "mem_range": (40, 60), "io_range": (5000, 50000)},
        "mem_heavy": {"cpu_range": (30, 70), "mem_range": (70, 95), "io_range": (100, 5000)},
    }
    
    num_cores = 4
    
    for _ in range(num_samples):
        # Pick a random workload type
        workload = np.random.choice(list(workloads.keys()))
        w = workloads[workload]
        
        # Generate correlated metrics
        cpu_base = np.random.uniform(*w["cpu_range"])
        mem_base = np.random.uniform(*w["mem_range"])
        io_base = np.random.uniform(*w["io_range"])
        
        # CPU temperature correlates with CPU usage
        cpu_temp = 35 + cpu_base * 0.5 + np.random.normal(0, 3)
        cpu_temp = np.clip(cpu_temp, 30, 100)
        
        # Per-core usage with some variation
        cpu_cores = [
            np.clip(cpu_base + np.random.normal(0, 10), 0, 100)
            for _ in range(num_cores)
        ]
        
        # Load average correlates with CPU usage
        load_1m = cpu_base / 100 * num_cores + np.random.normal(0, 0.3)
        load_5m = load_1m * 0.8 + np.random.normal(0, 0.2)
        load_15m = load_1m * 0.6 + np.random.normal(0, 0.1)
        
        # Memory metrics
        mem_avail = (100 - mem_base) / 100 * 8000  # Assuming ~8GB total
        swap_used = max(0, (mem_base - 70) * 2 + np.random.normal(0, 2))
        page_cache = np.random.uniform(200, 3000)
        
        # I/O metrics
        io_read = io_base * np.random.uniform(0.3, 0.7)
        io_write = io_base - io_read
        dirty_kb = io_write * np.random.uniform(0.01, 0.1)
        ctx_switches = 1000 + cpu_base * 50 + io_base * 0.5 + np.random.normal(0, 500)
        
        # Current config (randomized to show model different starting points)
        cur_swappiness = np.random.choice([10, 30, 60, 80, 100])
        cur_cache_pressure = np.random.choice([50, 80, 100, 150, 200])
        cur_governor = np.random.choice([0, 1, 2, 3])
        process_count = np.random.randint(150, 500)
        
        features = [
            cpu_temp,
            *cpu_cores,
            max(0, load_1m), max(0, load_5m), max(0, load_15m),
            mem_base, mem_avail, swap_used, page_cache,
            max(0, io_read), max(0, io_write), max(0, dirty_kb), max(0, ctx_switches),
            cur_swappiness, cur_cache_pressure, cur_governor, process_count,
        ]
        
        # Generate optimal targets using the same rules as for real data
        row = dict(zip(FEATURE_COLUMNS, features))
        targets = generate_optimal_targets(row)
        
        features_list.append(features)
        targets_list.append([
            targets["opt_swappiness"],
            targets["opt_cache_pressure"],
            targets["opt_governor"],
        ])
    
    return np.array(features_list, dtype=np.float32), np.array(targets_list, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(
        description="CacheOptimate - Prepare training dataset"
    )
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Directory containing CSV files (default: data/)"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory for processed data (default: training/processed/)"
    )
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Generate synthetic data (for pipeline testing before real collection)"
    )
    parser.add_argument(
        "--synthetic-samples", type=int, default=2000,
        help="Number of synthetic samples to generate (default: 2000)"
    )
    args = parser.parse_args()
    
    # Determine directories
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = args.data_dir or os.path.join(project_root, "data")
    output_dir = args.output_dir or os.path.join(project_root, "training", "processed")
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 55)
    print("  CacheOptimate - Dataset Preparation")
    print("=" * 55)
    
    # --- Step 1: Load or generate data ---
    if args.synthetic:
        features, targets = generate_synthetic_data(args.synthetic_samples)
    else:
        print(f"\n[1/5] Loading CSV files from {data_dir}")
        rows = load_csv_files(data_dir)
        
        if not rows:
            print("\n  No real data found. Using synthetic data for pipeline testing.")
            print("  (Collect real data with: python3 host/collect_metrics.py)")
            features, targets = generate_synthetic_data()
        else:
            print(f"\n[2/5] Cleaning and labeling data...")
            features, targets = clean_and_label(rows)
    
    if len(features) == 0:
        print("ERROR: No valid data points. Cannot create dataset.")
        sys.exit(1)
    
    print(f"\n  Dataset size: {len(features)} samples")
    print(f"  Features shape: {features.shape}")
    print(f"  Targets shape: {targets.shape}")
    
    # --- Step 2: Normalize ---
    print(f"\n[3/5] Normalizing features to [0, 1] range...")
    features_norm, normalization = normalize_features(features)
    targets_norm = normalize_targets(targets)
    
    print(f"  Feature ranges after normalization: [{features_norm.min():.3f}, {features_norm.max():.3f}]")
    print(f"  Target ranges after normalization: [{targets_norm.min():.3f}, {targets_norm.max():.3f}]")
    
    # --- Step 3: Split ---
    print(f"\n[4/5] Splitting into train/validation/test sets...")
    
    # Shuffle indices
    indices = np.random.RandomState(42).permutation(len(features_norm))
    
    n_train = int(len(indices) * 0.70)
    n_val = int(len(indices) * 0.15)
    
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]
    
    X_train, y_train = features_norm[train_idx], targets_norm[train_idx]
    X_val, y_val = features_norm[val_idx], targets_norm[val_idx]
    X_test, y_test = features_norm[test_idx], targets_norm[test_idx]
    
    print(f"  Training:   {len(X_train)} samples ({len(X_train)/len(features)*100:.0f}%)")
    print(f"  Validation: {len(X_val)} samples ({len(X_val)/len(features)*100:.0f}%)")
    print(f"  Test:       {len(X_test)} samples ({len(X_test)/len(features)*100:.0f}%)")
    
    # --- Step 4: Save ---
    print(f"\n[5/5] Saving to {output_dir}/")
    
    np.save(os.path.join(output_dir, "X_train.npy"), X_train)
    np.save(os.path.join(output_dir, "y_train.npy"), y_train)
    np.save(os.path.join(output_dir, "X_val.npy"), X_val)
    np.save(os.path.join(output_dir, "y_val.npy"), y_val)
    np.save(os.path.join(output_dir, "X_test.npy"), X_test)
    np.save(os.path.join(output_dir, "y_test.npy"), y_test)
    
    # Save normalization parameters
    norm_info = {
        "features": normalization,
        "targets": {col: {"min": r[0], "max": r[1]} for col, r in TARGET_RANGES.items()},
        "feature_columns": FEATURE_COLUMNS,
        "target_columns": TARGET_COLUMNS,
    }
    with open(os.path.join(output_dir, "normalization.json"), "w") as f:
        json.dump(norm_info, f, indent=2)
    
    # Save dataset info
    dataset_info = {
        "total_samples": len(features),
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
        "num_features": features.shape[1],
        "num_targets": targets.shape[1],
        "synthetic": args.synthetic or not rows if not args.synthetic else args.synthetic,
        "feature_columns": FEATURE_COLUMNS,
        "target_columns": TARGET_COLUMNS,
    }
    with open(os.path.join(output_dir, "dataset_info.json"), "w") as f:
        json.dump(dataset_info, f, indent=2)
    
    print(f"  Saved: X_train.npy, y_train.npy, X_val.npy, y_val.npy, X_test.npy, y_test.npy")
    print(f"  Saved: normalization.json, dataset_info.json")
    
    print(f"\n{'=' * 55}")
    print(f"  Dataset preparation complete!")
    print(f"  Next step: python3 training/train_model.py")
    print(f"{'=' * 55}\n")


if __name__ == "__main__":
    main()
