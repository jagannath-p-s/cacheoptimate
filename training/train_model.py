#!/usr/bin/env python3
"""
=============================================================================
CacheOptimate - TinyML Model Training
=============================================================================

WHAT THIS DOES:
    Trains a small neural network to predict optimal kernel parameters from
    system metrics. The model is intentionally tiny (~2-4KB when quantized)
    so it can run on the ESP32's limited hardware.

MODEL ARCHITECTURE:
    Input (20 features) -> Dense(32, ReLU) -> Dense(16, ReLU) -> Output (3 values)
    
    Total parameters: ~700 (20*32 + 32 + 32*16 + 16 + 16*3 + 3 = 1219)
    
    WHY SO SMALL:
        The ESP32 (classic, WROOM-32) has:
        - 520 KB SRAM (shared between stack, heap, and model)
        - 4 MB flash (stores the program and model)
        - 240 MHz dual-core processor (no floating point unit for doubles)
        
        Our model must fit in ~50-100 KB of SRAM. With int8 quantization,
        1219 parameters = ~1.2 KB. Add the TFLite runtime overhead (~30 KB),
        and we're well within budget.
    
    WHY ReLU ACTIVATION:
        ReLU (Rectified Linear Unit): output = max(0, input)
        
        It's the most common activation function because:
        1. Computationally cheap (just a comparison, no exp/log)
        2. No vanishing gradient problem (important for training)
        3. Creates sparse activations (some neurons "off" = efficient)
        4. Maps perfectly to integer arithmetic (great for quantization)
    
    WHY LINEAR OUTPUT (no activation on last layer):
        Our targets are continuous values (swappiness 0-1, cache_pressure 0-1,
        governor 0-1 after normalization). Linear output lets the model
        predict any value in the output range.

TRAINING:
    Loss: Mean Squared Error (MSE) - standard for regression problems
    Optimizer: Adam - adaptive learning rate, works well out of the box
    Epochs: 100 with early stopping - trains until validation loss stops improving
    Batch size: 32 - standard for small datasets

USAGE:
    python3 training/train_model.py
    python3 training/train_model.py --epochs 200 --learning-rate 0.0005
=============================================================================
"""

import argparse
import json
import os
import sys

import numpy as np

# Suppress TensorFlow warnings for cleaner output
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def build_model(input_size: int = 20, output_size: int = 3):
    """
    Build the TinyML model architecture.
    
    LAYER BY LAYER EXPLANATION:
    
    Layer 1: Dense(32, activation='relu')
        - 32 neurons, each connected to all 20 inputs
        - Parameters: 20 * 32 weights + 32 biases = 672
        - ReLU activation: each neuron outputs max(0, weighted_sum)
        - This layer learns "feature detectors" - combinations of inputs
          that indicate specific system states (e.g., "high CPU + high temp"
          might strongly activate one neuron)
    
    Layer 2: Dense(16, activation='relu')
        - 16 neurons, connected to all 32 outputs from layer 1
        - Parameters: 32 * 16 + 16 = 528
        - This layer combines the feature detectors to recognize higher-level
          patterns (e.g., "CPU-bound workload that's overheating")
    
    Layer 3: Dense(3, activation='linear')
        - 3 output neurons (swappiness, cache_pressure, governor)
        - Parameters: 16 * 3 + 3 = 51
        - Linear activation: outputs raw values (mapped to [0,1] range)
    
    Total: 1,251 parameters
    """
    import tensorflow as tf
    
    model = tf.keras.Sequential([
        # Input layer is implicit in Keras - just specify input_shape on first layer
        tf.keras.layers.Dense(
            32, activation="relu", input_shape=(input_size,),
            name="hidden_1"
        ),
        tf.keras.layers.Dense(
            16, activation="relu",
            name="hidden_2"
        ),
        tf.keras.layers.Dense(
            output_size, activation="linear",
            name="output"
        ),
    ], name="cacheoptimate_model")
    
    return model


def train(data_dir: str, output_dir: str, epochs: int = 100,
          learning_rate: float = 0.001, batch_size: int = 32):
    """
    Train the model on prepared data.
    
    TRAINING PROCESS:
        1. Load preprocessed data (from prepare_dataset.py)
        2. Build model architecture
        3. Compile with optimizer and loss function
        4. Train with early stopping (prevent overfitting)
        5. Save the trained Keras model
    
    EARLY STOPPING:
        We monitor validation loss during training. If it stops improving
        for 10 epochs, we stop early and restore the best weights.
        
        Without early stopping, the model would eventually "memorize" the
        training data (overfitting) and perform poorly on new data.
        
        Think of it like studying for an exam:
        - Training loss going down = you're learning the material
        - Validation loss going up = you're memorizing specific questions
          instead of understanding concepts
    """
    import tensorflow as tf
    
    print(f"\n[1/4] Loading preprocessed data from {data_dir}/")
    
    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    X_val = np.load(os.path.join(data_dir, "X_val.npy"))
    y_val = np.load(os.path.join(data_dir, "y_val.npy"))
    
    print(f"  Training samples:   {X_train.shape[0]}")
    print(f"  Validation samples: {X_val.shape[0]}")
    print(f"  Input features:     {X_train.shape[1]}")
    print(f"  Output targets:     {y_train.shape[1]}")
    
    # --- Build model ---
    print(f"\n[2/4] Building model architecture...")
    model = build_model(input_size=X_train.shape[1], output_size=y_train.shape[1])
    
    model.summary()
    
    total_params = model.count_params()
    print(f"\n  Total parameters: {total_params:,}")
    print(f"  Estimated model size (float32): {total_params * 4 / 1024:.1f} KB")
    print(f"  Estimated model size (int8 quantized): {total_params * 1 / 1024:.1f} KB")
    
    # --- Compile ---
    print(f"\n[3/4] Compiling model...")
    print(f"  Optimizer: Adam (lr={learning_rate})")
    print(f"  Loss: Mean Squared Error (MSE)")
    print(f"  Metrics: Mean Absolute Error (MAE)")
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    
    # --- Train ---
    print(f"\n[4/4] Training for up to {epochs} epochs (early stopping enabled)...")
    print(f"  Batch size: {batch_size}")
    print()
    
    # Callbacks
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True,
        verbose=1,
    )
    
    # Reduce learning rate when training plateaus
    lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,       # Halve the learning rate
        patience=7,
        min_lr=1e-6,
        verbose=1,
    )
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop, lr_scheduler],
        verbose=1,
    )
    
    # --- Save ---
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "cacheoptimate_model.keras")
    model.save(model_path)
    print(f"\n  Model saved to: {model_path}")
    
    # Save training history
    history_data = {
        k: [float(v) for v in vals]
        for k, vals in history.history.items()
    }
    history_path = os.path.join(output_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history_data, f, indent=2)
    print(f"  Training history saved to: {history_path}")
    
    # --- Summary ---
    best_epoch = np.argmin(history.history["val_loss"]) + 1
    best_val_loss = min(history.history["val_loss"])
    best_val_mae = history.history["val_mae"][best_epoch - 1]
    final_train_loss = history.history["loss"][-1]
    
    print(f"\n  Training Summary:")
    print(f"    Epochs trained:      {len(history.history['loss'])}")
    print(f"    Best epoch:          {best_epoch}")
    print(f"    Best val loss (MSE): {best_val_loss:.6f}")
    print(f"    Best val MAE:        {best_val_mae:.6f}")
    print(f"    Final train loss:    {final_train_loss:.6f}")
    
    # Check for overfitting
    if final_train_loss < best_val_loss * 0.5:
        print(f"\n  WARNING: Possible overfitting detected.")
        print(f"    Train loss ({final_train_loss:.6f}) << Val loss ({best_val_loss:.6f})")
        print(f"    Consider: more data, fewer epochs, or regularization.")
    
    return model, history


def main():
    parser = argparse.ArgumentParser(
        description="CacheOptimate - Train TinyML model"
    )
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Directory with preprocessed data (default: training/processed/)"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Directory to save trained model (default: training/models/)"
    )
    parser.add_argument(
        "--epochs", type=int, default=100,
        help="Maximum training epochs (default: 100)"
    )
    parser.add_argument(
        "--learning-rate", type=float, default=0.001,
        help="Initial learning rate (default: 0.001)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Training batch size (default: 32)"
    )
    args = parser.parse_args()
    
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = args.data_dir or os.path.join(project_root, "training", "processed")
    output_dir = args.output_dir or os.path.join(project_root, "training", "models")
    
    print("=" * 55)
    print("  CacheOptimate - TinyML Model Training")
    print("=" * 55)
    
    # Check data exists
    if not os.path.exists(os.path.join(data_dir, "X_train.npy")):
        print(f"\n  ERROR: No preprocessed data found in {data_dir}/")
        print(f"  Run first: python3 training/prepare_dataset.py --synthetic")
        sys.exit(1)
    
    model, history = train(
        data_dir, output_dir,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
    )
    
    print(f"\n{'=' * 55}")
    print(f"  Training complete!")
    print(f"  Next step: python3 training/convert_to_tflite.py")
    print(f"{'=' * 55}\n")


if __name__ == "__main__":
    main()
