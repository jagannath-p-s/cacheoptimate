/*
 * =============================================================================
 * CacheOptimate - TFLite Micro Inference Engine
 * =============================================================================
 *
 * WHAT THIS DOES:
 *   Wraps the TensorFlow Lite for Microcontrollers (TFLite Micro) API into a
 *   simple, reusable interface for running neural network inference on ESP32.
 *
 * HOW TFLITE MICRO WORKS:
 *   TFLite Micro is a stripped-down version of TensorFlow Lite designed for
 *   microcontrollers. Unlike desktop TFLite, it:
 *   
 *   - Uses NO dynamic memory allocation (all memory is pre-allocated in a
 *     fixed "arena" buffer that we provide)
 *   - Has NO filesystem access (model is compiled into the firmware)
 *   - Supports only a subset of TF operations (but includes everything we need)
 *   - Is designed for devices with as little as 16 KB of RAM
 *
 * MEMORY MODEL:
 *   TFLite Micro needs a "tensor arena" - a block of memory where it stores:
 *   - Input/output tensors
 *   - Intermediate computation results
 *   - Scratch buffers for operations
 *   
 *   We allocate this arena statically (on the stack or as a global).
 *   The arena size must be large enough for the model; too small = crash,
 *   too large = wastes limited SRAM. We start with 8 KB and adjust.
 *
 * USAGE IN ARDUINO:
 *   #include "inference_engine.h"
 *   #include "model_data.h"
 *   
 *   InferenceEngine engine;
 *   engine.begin(model_data, model_data_len);
 *   
 *   float input[20] = {0.5, 0.3, ...};  // Normalized metrics
 *   float output[3];
 *   engine.predict(input, 20, output, 3);
 *   // output = [swappiness_norm, cache_pressure_norm, governor_norm]
 * =============================================================================
 */

#ifndef INFERENCE_ENGINE_H
#define INFERENCE_ENGINE_H

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Tensor arena size in bytes.
// This is the working memory TFLite Micro uses for inference.
// Our model is tiny (~1-4 KB), but TFLite needs overhead for:
//   - Tensor metadata
//   - Quantization lookup tables
//   - Intermediate buffers
// 8 KB is a safe starting point. If you get "arena too small" errors,
// increase this. If you need more free heap, try decreasing it.
#define TENSOR_ARENA_SIZE 8192

class InferenceEngine {
public:
    InferenceEngine() 
        : model_(nullptr)
        , interpreter_(nullptr)
        , input_tensor_(nullptr)
        , output_tensor_(nullptr)
        , initialized_(false)
        , last_inference_us_(0) {}
    
    /**
     * Initialize the inference engine with a TFLite model.
     * 
     * @param model_data  Pointer to the model byte array (from model_data.h)
     * @param model_len   Length of the model data
     * @return true if initialization succeeded
     * 
     * WHAT HAPPENS DURING INITIALIZATION:
     *   1. Parse the model flatbuffer (verify it's a valid TFLite model)
     *   2. Create an "ops resolver" that maps operation names to implementations
     *   3. Create the interpreter with the model and tensor arena
     *   4. Allocate tensors (carve up the arena for each tensor)
     *   5. Get pointers to input/output tensors for fast access during inference
     */
    bool begin(const unsigned char* model_data, unsigned int model_len) {
        // Step 1: Load the model
        // GetModel() parses the flatbuffer but doesn't copy the data -
        // it just creates a view into the model_data array.
        model_ = tflite::GetModel(model_data);
        
        if (model_->version() != TFLITE_SCHEMA_VERSION) {
            Serial.print("ERROR: Model schema version mismatch. Expected ");
            Serial.print(TFLITE_SCHEMA_VERSION);
            Serial.print(", got ");
            Serial.println(model_->version());
            return false;
        }
        
        // Step 2: Create the ops resolver
        // AllOpsResolver includes every supported operation (uses more flash
        // memory but is simpler). For production, you'd use MicroMutableOpResolver
        // and register only the ops your model uses (Dense, ReLU = FullyConnected).
        static tflite::AllOpsResolver resolver;
        
        // Step 3: Create the interpreter
        // The interpreter manages the tensor arena and executes the model.
        static tflite::MicroInterpreter static_interpreter(
            model_, resolver, tensor_arena_, TENSOR_ARENA_SIZE);
        interpreter_ = &static_interpreter;
        
        // Step 4: Allocate tensors
        // This carves up the tensor arena into regions for each tensor.
        // If the arena is too small, this will fail.
        TfLiteStatus allocate_status = interpreter_->AllocateTensors();
        if (allocate_status != kTfLiteOk) {
            Serial.println("ERROR: AllocateTensors() failed. Arena too small?");
            Serial.print("  Arena size: ");
            Serial.print(TENSOR_ARENA_SIZE);
            Serial.println(" bytes");
            return false;
        }
        
        // Step 5: Get tensor pointers
        input_tensor_ = interpreter_->input(0);
        output_tensor_ = interpreter_->output(0);
        
        // Report model info
        Serial.println("TFLite model loaded successfully:");
        Serial.print("  Input:  [");
        for (int i = 0; i < input_tensor_->dims->size; i++) {
            if (i > 0) Serial.print(", ");
            Serial.print(input_tensor_->dims->data[i]);
        }
        Serial.print("] type=");
        Serial.println(input_tensor_->type == kTfLiteFloat32 ? "float32" : 
                       input_tensor_->type == kTfLiteUInt8 ? "uint8" : "other");
        
        Serial.print("  Output: [");
        for (int i = 0; i < output_tensor_->dims->size; i++) {
            if (i > 0) Serial.print(", ");
            Serial.print(output_tensor_->dims->data[i]);
        }
        Serial.print("] type=");
        Serial.println(output_tensor_->type == kTfLiteFloat32 ? "float32" :
                       output_tensor_->type == kTfLiteUInt8 ? "uint8" : "other");
        
        Serial.print("  Arena used: ");
        Serial.print(interpreter_->arena_used_bytes());
        Serial.print(" / ");
        Serial.print(TENSOR_ARENA_SIZE);
        Serial.println(" bytes");
        
        initialized_ = true;
        return true;
    }
    
    /**
     * Run inference on input data.
     * 
     * @param input       Array of normalized float values [0, 1]
     * @param input_size  Number of input features (should be 20)
     * @param output      Array to store output predictions [0, 1]
     * @param output_size Number of outputs (should be 3)
     * @return true if inference succeeded
     * 
     * INFERENCE STEPS:
     *   1. Copy input data into the input tensor
     *   2. Handle quantization if needed (float -> uint8)
     *   3. Run the model (Invoke)
     *   4. Read output from the output tensor
     *   5. Handle dequantization if needed (uint8 -> float)
     */
    bool predict(const float* input, int input_size, 
                 float* output, int output_size) {
        if (!initialized_) {
            Serial.println("ERROR: Engine not initialized. Call begin() first.");
            return false;
        }
        
        unsigned long start_us = micros();
        
        // --- Step 1-2: Set input ---
        if (input_tensor_->type == kTfLiteFloat32) {
            // Float32 model - direct copy
            float* input_data = input_tensor_->data.f;
            for (int i = 0; i < input_size; i++) {
                input_data[i] = input[i];
            }
        } else if (input_tensor_->type == kTfLiteUInt8) {
            // Quantized model - convert float to uint8
            float input_scale = input_tensor_->params.scale;
            int input_zero = input_tensor_->params.zero_point;
            uint8_t* input_data = input_tensor_->data.uint8;
            
            for (int i = 0; i < input_size; i++) {
                int quantized = (int)(input[i] / input_scale) + input_zero;
                // Clamp to uint8 range
                input_data[i] = (uint8_t)max(0, min(255, quantized));
            }
        }
        
        // --- Step 3: Run inference ---
        TfLiteStatus invoke_status = interpreter_->Invoke();
        if (invoke_status != kTfLiteOk) {
            Serial.println("ERROR: Invoke() failed");
            return false;
        }
        
        // --- Step 4-5: Read output ---
        if (output_tensor_->type == kTfLiteFloat32) {
            // Float32 model - direct read
            float* output_data = output_tensor_->data.f;
            for (int i = 0; i < output_size; i++) {
                output[i] = output_data[i];
            }
        } else if (output_tensor_->type == kTfLiteUInt8) {
            // Quantized model - convert uint8 back to float
            float output_scale = output_tensor_->params.scale;
            int output_zero = output_tensor_->params.zero_point;
            uint8_t* output_data = output_tensor_->data.uint8;
            
            for (int i = 0; i < output_size; i++) {
                output[i] = ((float)output_data[i] - output_zero) * output_scale;
            }
        }
        
        // Clamp outputs to [0, 1] range
        for (int i = 0; i < output_size; i++) {
            output[i] = max(0.0f, min(1.0f, output[i]));
        }
        
        last_inference_us_ = micros() - start_us;
        return true;
    }
    
    /** Get the time of the last inference in microseconds. */
    unsigned long getLastInferenceTime() const {
        return last_inference_us_;
    }
    
    /** Check if the engine is initialized and ready for inference. */
    bool isReady() const {
        return initialized_;
    }
    
    /** Get the arena bytes actually used by the model. */
    size_t getArenaUsed() const {
        return initialized_ ? interpreter_->arena_used_bytes() : 0;
    }

private:
    const tflite::Model* model_;
    tflite::MicroInterpreter* interpreter_;
    TfLiteTensor* input_tensor_;
    TfLiteTensor* output_tensor_;
    bool initialized_;
    unsigned long last_inference_us_;
    
    // The tensor arena - allocated statically to avoid heap fragmentation.
    // alignas(16) ensures proper alignment for SIMD operations.
    alignas(16) uint8_t tensor_arena_[TENSOR_ARENA_SIZE];
};

#endif // INFERENCE_ENGINE_H
