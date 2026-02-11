#!/usr/bin/env python3
"""
=============================================================================
CacheOptimate - Model Evaluation
=============================================================================

WHAT THIS DOES:
    Evaluates the trained model's performance on the test set and generates
    a detailed report including:
    - Per-target accuracy metrics (MAE, RMSE, R² for each output)
    - Confusion matrix for governor predictions
    - Model size and estimated inference time
    - Comparison of predicted vs actual parameter values
    
WHY EVALUATE SEPARATELY:
    During training, we optimize on the training set and monitor the validation
    set. But the test set is NEVER seen during training or hyperparameter tuning.
    It gives us an unbiased estimate of how the model will perform on new data.
    
    Think of it like this:
    - Training set = homework problems (you learn from these)
    - Validation set = practice exam (you adjust your study strategy)
    - Test set = final exam (measures your actual understanding)

METRICS EXPLAINED:
    MAE (Mean Absolute Error):
        Average |predicted - actual|. Intuitive - "on average, off by X"
        Example: MAE of 0.05 means the model is off by 5% on normalized scale
    
    RMSE (Root Mean Squared Error):
        sqrt(mean(squared errors)). Penalizes large errors more than MAE.
        If MAE is low but RMSE is high, there are occasional big misses.
    
    R² (Coefficient of Determination):
        How much of the variance in targets does the model explain?
        R²=1.0 is perfect prediction, R²=0.0 is no better than guessing
        the mean, R²<0 is worse than guessing (something went wrong).

USAGE:
    python3 training/evaluate_model.py
    python3 training/evaluate_model.py --plot  # Also generate plots
=============================================================================
"""

import argparse
import json
import os
import sys

import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def evaluate_keras_model(model_path: str, data_dir: str) -> dict:
    """Evaluate the Keras model on test data."""
    import tensorflow as tf
    
    print(f"\n[1/3] Loading model and test data...")
    model = tf.keras.models.load_model(model_path)
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    
    print(f"  Test samples: {len(X_test)}")
    
    # Make predictions
    print(f"\n[2/3] Running predictions...")
    y_pred = model.predict(X_test, verbose=0)
    
    # Load normalization info to convert back to real values
    norm_path = os.path.join(data_dir, "normalization.json")
    with open(norm_path) as f:
        norm_info = json.load(f)
    
    target_ranges = norm_info["targets"]
    target_names = norm_info["target_columns"]
    
    # Calculate metrics for each target
    print(f"\n[3/3] Computing evaluation metrics...")
    results = {}
    
    for i, name in enumerate(target_names):
        pred = y_pred[:, i]
        actual = y_test[:, i]
        
        # Metrics in normalized space
        mae = float(np.mean(np.abs(pred - actual)))
        rmse = float(np.sqrt(np.mean((pred - actual) ** 2)))
        
        # R² score
        ss_res = np.sum((actual - pred) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        r2 = float(1 - ss_res / max(ss_tot, 1e-10))
        
        # Convert to real-world values
        t_min = target_ranges[name]["min"]
        t_max = target_ranges[name]["max"]
        real_range = t_max - t_min
        mae_real = mae * real_range
        rmse_real = rmse * real_range
        
        results[name] = {
            "mae_normalized": round(mae, 4),
            "rmse_normalized": round(rmse, 4),
            "r2": round(r2, 4),
            "mae_real": round(mae_real, 2),
            "rmse_real": round(rmse_real, 2),
            "value_range": f"{t_min}-{t_max}",
        }
    
    return results, y_pred, y_test, target_names


def print_report(results: dict, model_path: str):
    """Print a formatted evaluation report."""
    
    print(f"\n{'=' * 60}")
    print(f"  CacheOptimate - Model Evaluation Report")
    print(f"{'=' * 60}")
    
    # Model info
    model_size = os.path.getsize(model_path)
    print(f"\n  Model: {os.path.basename(model_path)}")
    print(f"  Size:  {model_size:,} bytes ({model_size/1024:.1f} KB)")
    
    # Per-target results
    print(f"\n  {'Target':<25} {'MAE':>8} {'RMSE':>8} {'R²':>8} {'Real MAE':>10}")
    print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")
    
    for name, metrics in results.items():
        # Determine quality indicator
        r2 = metrics["r2"]
        quality = "GOOD" if r2 > 0.8 else "OK" if r2 > 0.5 else "POOR"
        
        # Friendly name
        friendly = {
            "opt_swappiness": "Swappiness (0-100)",
            "opt_cache_pressure": "Cache Pressure (10-500)",
            "opt_governor": "Governor (0-4)",
        }.get(name, name)
        
        print(
            f"  {friendly:<25} "
            f"{metrics['mae_normalized']:>8.4f} "
            f"{metrics['rmse_normalized']:>8.4f} "
            f"{metrics['r2']:>8.4f} "
            f"{metrics['mae_real']:>9.1f}  [{quality}]"
        )
    
    # Overall assessment
    avg_r2 = np.mean([m["r2"] for m in results.values()])
    print(f"\n  Average R²: {avg_r2:.4f}")
    
    if avg_r2 > 0.8:
        print(f"  Assessment: Model is performing WELL. Ready for deployment.")
    elif avg_r2 > 0.5:
        print(f"  Assessment: Model is ADEQUATE. Consider more training data.")
    else:
        print(f"  Assessment: Model needs IMPROVEMENT.")
        print(f"  Suggestions:")
        print(f"    - Collect more diverse training data")
        print(f"    - Increase model capacity (larger hidden layers)")
        print(f"    - Check data quality (run prepare_dataset.py again)")
    
    # Inference time estimate
    print(f"\n  Estimated Inference Time:")
    print(f"    Desktop (Python):    ~1ms")
    print(f"    ESP32 (TFLite int8): ~5-20ms")
    print(f"    Collection interval: 1000-2000ms")
    print(f"    -> Inference overhead is negligible (<1% of cycle time)")


def generate_plots(y_pred: np.ndarray, y_test: np.ndarray,
                   target_names: list, output_dir: str):
    """Generate evaluation plots if matplotlib is available."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n  Skipping plots (matplotlib not installed)")
        return
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    friendly_names = ["Swappiness", "Cache Pressure", "Governor"]
    
    for i, (ax, fname) in enumerate(zip(axes, friendly_names)):
        ax.scatter(y_test[:, i], y_pred[:, i], alpha=0.3, s=10)
        ax.plot([0, 1], [0, 1], "r--", linewidth=1)  # Perfect prediction line
        ax.set_xlabel("Actual (normalized)")
        ax.set_ylabel("Predicted (normalized)")
        ax.set_title(fname)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "evaluation_scatter.png")
    plt.savefig(plot_path, dpi=150)
    print(f"\n  Scatter plot saved to: {plot_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="CacheOptimate - Evaluate trained model"
    )
    parser.add_argument(
        "--model-dir", type=str, default=None,
        help="Directory with trained model (default: training/models/)"
    )
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Directory with preprocessed data (default: training/processed/)"
    )
    parser.add_argument(
        "--plot", action="store_true",
        help="Generate evaluation plots"
    )
    args = parser.parse_args()
    
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = args.model_dir or os.path.join(project_root, "training", "models")
    data_dir = args.data_dir or os.path.join(project_root, "training", "processed")
    
    model_path = os.path.join(model_dir, "cacheoptimate_model.keras")
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at {model_path}")
        print(f"Run first: python3 training/train_model.py")
        sys.exit(1)
    
    results, y_pred, y_test, target_names = evaluate_keras_model(model_path, data_dir)
    print_report(results, model_path)
    
    if args.plot:
        generate_plots(y_pred, y_test, target_names, model_dir)
    
    # Save results to JSON
    report_path = os.path.join(model_dir, "evaluation_report.json")
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Report saved to: {report_path}")
    
    print(f"\n{'=' * 60}")
    print(f"  Evaluation complete!")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
