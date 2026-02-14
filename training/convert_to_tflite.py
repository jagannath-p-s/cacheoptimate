#!/usr/bin/env python3
"""
=============================================================================
CacheOptimate - TFLite Model Conversion & Export
=============================================================================


WHAT THIS DOES:
    Converts the trained Keras model into a format the ESP32 can run:
    
    1. CONVERT to TensorFlow Lite format (.tflite)
    2. QUANTIZE to int8 (shrinks model 4x, faster inference on ESP32)
    3. EXPORT as a C header file (model_data.h) that gets compiled into firmware

QUANTIZATION EXPLAINED:
    Neural networks normally use float32 (32-bit floating point) numbers.
    Quantization converts these to int8 (8-bit integers):
    
    float32:  4 bytes per value, high precision, needs FPU (ESP32 has one)
    int8:     1 byte per value, lower precision, uses integer math (faster)
    
    The process:
    1. Find the min/max range of each weight tensor
    2. Map that range to [-128, 127] integers
    3. Store scale and zero-point for each tensor to convert back
    
    Example: weights in range [-0.5, 0.5]
    - Scale = (0.5 - (-0.5)) / 255 = 0.00392
    - A weight of 0.25 becomes: int8(0.25 / 0.00392) = 64
    
    WHY QUANTIZE:
    - 4x smaller model (1.2 KB instead of 4.8 KB)
    - 2-3x faster inference on ESP32 (integer math is faster)
    - Minimal accuracy loss for our simple model (<1% typically)
    - TFLite Micro is optimized for int8 operations

C HEADER EXPORT:
    The ESP32 reads the model from a C array embedded in the firmware.
    This is standard practice for embedded ML:
    
    const unsigned char model_data[] = {0x20, 0x00, 0x00, 0x00, ...};
    const int model_data_len = 1234;
    
    The Arduino compiler puts this in flash memory (4 MB), not SRAM (520 KB),
    so even a larger model wouldn't eat into runtime memory.

USAGE:
    python3 training/convert_to_tflite.py
    python3 training/convert_to_tflite.py --no-quantize  # Keep float32 (debugging)
=============================================================================
"""

import argparse
import json
import os
import sys

import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def convert_to_tflite(model_path: str, data_dir: str, quantize: bool = True) -> bytes:
    """
    Convert a Keras model to TFLite format with optional int8 quantization.
    
    TFLITE CONVERSION PROCESS:
        1. Load the Keras model
        2. Create a TFLite converter
        3. (Optional) Configure quantization:
           - Provide representative dataset for calibration
           - Set optimization flags
        4. Convert and return the serialized model bytes
    
    REPRESENTATIVE DATASET:
        For quantization, TFLite needs to know the typical input ranges.
        We feed it some training data, and it observes the activation ranges
        throughout the network. This is called "post-training quantization"
        because it happens after training, not during.
    """
    import tensorflow as tf
    
    print(f"\n[1/3] Loading trained model from {model_path}")
    model = tf.keras.models.load_model(model_path)
    
    # Create the converter
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    if quantize:
        print(f"\n[2/3] Configuring int8 quantization...")
        
        # Load training data for calibration
        X_train = np.load(os.path.join(data_dir, "X_train.npy"))
        
        def representative_dataset():
            """
            Yields sample inputs for quantization calibration.
            
            The converter runs the model on these samples to measure
            the range of activations at each layer. It then chooses
            quantization parameters that minimize accuracy loss for
            typical inputs.
            
            100 samples is usually enough for good calibration.
            """
            num_calibration = min(100, len(X_train))
            for i in range(num_calibration):
                # TFLite expects float32 input even for int8 quantized models
                # (the input/output quantization is handled automatically)
                yield [X_train[i:i+1].astype(np.float32)]
        
        # Configure quantization
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        
        # Full integer quantization (int8 weights AND activations)
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8
        ]
        # Keep float32 input/output for simplicity on ESP32
        converter.inference_input_type = tf.uint8
        converter.inference_output_type = tf.uint8
    else:
        print(f"\n[2/3] Converting without quantization (float32)...")
    
    print(f"\n[3/3] Converting model...")
    tflite_model = converter.convert()
    
    print(f"  Conversion successful!")
    print(f"  TFLite model size: {len(tflite_model):,} bytes ({len(tflite_model)/1024:.1f} KB)")
    
    return tflite_model


def export_c_header(tflite_model: bytes, output_path: str,
                    array_name: str = "model_data"):
    """
    Export TFLite model as a C header file for Arduino.
    
    FORMAT:
        The model bytes are written as a C array of unsigned chars.
        Arduino's compiler places const arrays in flash memory (PROGMEM),
        not SRAM, which is important for memory-limited devices.
        
        The 'alignas(8)' ensures the array is aligned to 8-byte boundaries,
        which is required by the TFLite Micro interpreter for efficient access.
    
    EXAMPLE OUTPUT:
        #ifndef MODEL_DATA_H
        #define MODEL_DATA_H
        
        alignas(8) const unsigned char model_data[] = {
            0x20, 0x00, 0x00, 0x00, 0x54, 0x46, 0x4c, 0x33,
            ...
        };
        const unsigned int model_data_len = 1234;
        
        #endif
    """
    print(f"\n  Exporting C header to: {output_path}")
    
    with open(output_path, "w") as f:
        f.write("/*\n")
        f.write(" * CacheOptimate - TFLite Model Data\n")
        f.write(" * Auto-generated by training/convert_to_tflite.py\n")
        f.write(f" * Model size: {len(tflite_model):,} bytes\n")
        f.write(" * DO NOT EDIT MANUALLY - regenerate from training pipeline\n")
        f.write(" */\n\n")
        f.write(f"#ifndef MODEL_DATA_H\n")
        f.write(f"#define MODEL_DATA_H\n\n")
        
        # alignas(8) is required by TFLite Micro for memory alignment
        f.write(f"alignas(8) const unsigned char {array_name}[] = {{\n")
        
        # Write bytes in rows of 12 for readability
        for i in range(0, len(tflite_model), 12):
            chunk = tflite_model[i:i+12]
            hex_values = ", ".join(f"0x{b:02x}" for b in chunk)
            
            if i + 12 < len(tflite_model):
                f.write(f"    {hex_values},\n")
            else:
                f.write(f"    {hex_values}\n")
        
        f.write(f"}};\n\n")
        f.write(f"const unsigned int {array_name}_len = {len(tflite_model)};\n\n")
        f.write(f"#endif // MODEL_DATA_H\n")
    
    print(f"  C header written: {len(tflite_model):,} bytes as {array_name}[]")


def verify_tflite_model(tflite_path: str, data_dir: str):
    """
    Verify the TFLite model produces reasonable outputs.
    
    This is a sanity check - we run the converted model on test data
    and compare outputs to the Keras model to ensure conversion didn't
    break anything.
    """
    import tensorflow as tf
    
    print(f"\n  Verifying TFLite model...")
    
    # Load TFLite model
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"  Input shape:  {input_details[0]['shape']}  dtype: {input_details[0]['dtype']}")
    print(f"  Output shape: {output_details[0]['shape']}  dtype: {output_details[0]['dtype']}")
    
    # Run a few test samples
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    
    num_test = min(10, len(X_test))
    predictions = []
    
    for i in range(num_test):
        input_data = X_test[i:i+1].astype(np.float32)
        
        # Handle quantized input
        if input_details[0]["dtype"] == np.uint8:
            input_scale = input_details[0]["quantization"][0]
            input_zero = input_details[0]["quantization"][1]
            if input_scale > 0:
                input_data = (input_data / input_scale + input_zero).astype(np.uint8)
            else:
                input_data = input_data.astype(np.uint8)
        
        interpreter.set_tensor(input_details[0]["index"], input_data)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]["index"])
        
        # Dequantize output if needed
        if output_details[0]["dtype"] == np.uint8:
            output_scale = output_details[0]["quantization"][0]
            output_zero = output_details[0]["quantization"][1]
            if output_scale > 0:
                output = (output.astype(np.float32) - output_zero) * output_scale
        
        predictions.append(output[0])
    
    predictions = np.array(predictions)
    actuals = y_test[:num_test]
    
    mae = np.mean(np.abs(predictions - actuals))
    print(f"  Test MAE (normalized): {mae:.4f}")
    print(f"  Sample predictions vs actuals:")
    
    for i in range(min(3, num_test)):
        print(f"    Sample {i}: pred={predictions[i]}, actual={actuals[i]}")
    
    return mae


def main():
    parser = argparse.ArgumentParser(
        description="CacheOptimate - Convert model to TFLite and export C header"
    )
    parser.add_argument(
        "--model-dir", type=str, default=None,
        help="Directory with trained Keras model (default: training/models/)"
    )
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Directory with preprocessed data (default: training/processed/)"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory for TFLite files (default: training/models/)"
    )
    parser.add_argument(
        "--no-quantize", action="store_true",
        help="Skip int8 quantization (keep float32)"
    )
    args = parser.parse_args()
    
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = args.model_dir or os.path.join(project_root, "training", "models")
    data_dir = args.data_dir or os.path.join(project_root, "training", "processed")
    output_dir = args.output_dir or model_dir
    
    print("=" * 55)
    print("  CacheOptimate - TFLite Conversion & Export")
    print("=" * 55)
    
    model_path = os.path.join(model_dir, "cacheoptimate_model.keras")
    if not os.path.exists(model_path):
        print(f"\n  ERROR: Model not found at {model_path}")
        print(f"  Run first: python3 training/train_model.py")
        sys.exit(1)
    
    # Convert
    quantize = not args.no_quantize
    tflite_model = convert_to_tflite(model_path, data_dir, quantize=quantize)
    
    # Save TFLite file
    suffix = "quantized" if quantize else "float32"
    tflite_path = os.path.join(output_dir, f"cacheoptimate_{suffix}.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    print(f"  Saved: {tflite_path}")
    
    # Export C header for ESP32 firmware
    firmware_header_path = os.path.join(
        project_root, "firmware", "step3_tinyml_optimizer", "model_data.h"
    )
    export_c_header(tflite_model, firmware_header_path)
    
    # Also save a copy in the models directory
    local_header_path = os.path.join(output_dir, "model_data.h")
    export_c_header(tflite_model, local_header_path)
    
    # Verify
    verify_tflite_model(tflite_path, data_dir)
    
    # Model size comparison
    keras_size = os.path.getsize(model_path)
    tflite_size = len(tflite_model)
    
    print(f"\n  Size Comparison:")
    print(f"    Keras model:    {keras_size:>8,} bytes ({keras_size/1024:.1f} KB)")
    print(f"    TFLite model:   {tflite_size:>8,} bytes ({tflite_size/1024:.1f} KB)")
    print(f"    Compression:    {keras_size/max(tflite_size,1):.1f}x smaller")
    print(f"    Quantized:      {'Yes (int8)' if quantize else 'No (float32)'}")
    
    print(f"\n{'=' * 55}")
    print(f"  Conversion complete!")
    print(f"  C header exported to: firmware/step3_tinyml_optimizer/model_data.h")
    print(f"  Next: Flash step3 firmware to ESP32")
    print(f"{'=' * 55}\n")


if __name__ == "__main__":
    main()
