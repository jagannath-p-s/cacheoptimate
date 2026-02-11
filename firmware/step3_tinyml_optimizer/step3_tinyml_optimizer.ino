/*
 * =============================================================================
 * CacheOptimate - Step 3: TinyML Optimizer (Full Inference Firmware)
 * =============================================================================
 *
 * WHAT THIS DOES:
 *   This is the final firmware that combines everything:
 *   1. Receives system metrics from the host over USB serial (JSON)
 *   2. Normalizes the metrics to [0, 1] range
 *   3. Runs TFLite Micro inference to predict optimal parameters
 *   4. Denormalizes the outputs to real parameter values
 *   5. Sends recommendations back to the host (JSON)
 *
 * DATA FLOW:
 *   Host sends:  {"cpu_temp":62.5, "cpu":[45,30,80,22], ...}
 *                              │
 *                              ▼
 *                    ┌─────────────────┐
 *                    │  Parse JSON     │
 *                    │  Normalize to   │
 *                    │  [0,1] range    │
 *                    └────────┬────────┘
 *                              │
 *                              ▼
 *                    ┌─────────────────┐
 *                    │  TFLite Micro   │
 *                    │  Neural Network │
 *                    │  (~5-20ms)      │
 *                    └────────┬────────┘
 *                              │
 *                              ▼
 *                    ┌─────────────────┐
 *                    │  Denormalize    │
 *                    │  to real values │
 *                    └────────┬────────┘
 *                              │
 *                              ▼
 *   ESP32 sends: {"rec_swappiness":30, "rec_cache_pressure":150, "rec_governor":1}
 *
 * NORMALIZATION ON ESP32:
 *   The model was trained on normalized [0,1] data. We must apply the SAME
 *   normalization on ESP32 before inference. The min/max values come from
 *   training/processed/normalization.json and are hardcoded here.
 *   
 *   If you retrain the model with different data, you MUST update these values!
 *
 * UPLOAD:
 *   arduino-cli compile --fqbn esp32:esp32:esp32 firmware/step3_tinyml_optimizer/
 *   arduino-cli upload --fqbn esp32:esp32:esp32 --port /dev/ttyUSB0 firmware/step3_tinyml_optimizer/
 * =============================================================================
 */

#include <ArduinoJson.h>
#include "model_data.h"
#include "inference_engine.h"

#define SERIAL_BAUD 115200
#define LED_PIN 2
#define MAX_MESSAGE_SIZE 512
#define NUM_FEATURES 20
#define NUM_OUTPUTS 3

// --- Normalization parameters ---
// These MUST match the values in training/processed/normalization.json
// They define the min/max range for each feature so we can map to [0,1].
// 
// UPDATE THESE after retraining with real data!
// The default values below are for the synthetic training data.
// 
// Feature order (must match training pipeline):
//   0: cpu_temp
//   1-4: cpu_usage_0..3
//   5-7: load_1m, load_5m, load_15m
//   8: mem_used_pct
//   9: mem_available_mb
//   10: swap_used_pct
//   11: page_cache_mb
//   12: disk_read_kbps
//   13: disk_write_kbps
//   14: dirty_pages_kb
//   15: ctx_switches_ps
//   16: cur_swappiness
//   17: cur_cache_pressure
//   18: cur_governor
//   19: process_count

const float feature_min[NUM_FEATURES] = {
    30.0,    // cpu_temp (°C)
    0.0,     // cpu_usage_0 (%)
    0.0,     // cpu_usage_1
    0.0,     // cpu_usage_2
    0.0,     // cpu_usage_3
    0.0,     // load_1m
    0.0,     // load_5m
    0.0,     // load_15m
    30.0,    // mem_used_pct (%)
    0.0,     // mem_available_mb
    0.0,     // swap_used_pct (%)
    200.0,   // page_cache_mb
    0.0,     // disk_read_kbps
    0.0,     // disk_write_kbps
    0.0,     // dirty_pages_kb
    500.0,   // ctx_switches_ps
    0.0,     // cur_swappiness
    10.0,    // cur_cache_pressure
    0.0,     // cur_governor
    150.0,   // process_count
};

const float feature_max[NUM_FEATURES] = {
    100.0,    // cpu_temp
    100.0,    // cpu_usage_0
    100.0,    // cpu_usage_1
    100.0,    // cpu_usage_2
    100.0,    // cpu_usage_3
    8.0,      // load_1m (4 cores * 2)
    8.0,      // load_5m
    8.0,      // load_15m
    100.0,    // mem_used_pct
    8000.0,   // mem_available_mb
    100.0,    // swap_used_pct
    4000.0,   // page_cache_mb
    50000.0,  // disk_read_kbps
    50000.0,  // disk_write_kbps
    5000.0,   // dirty_pages_kb
    100000.0, // ctx_switches_ps
    100.0,    // cur_swappiness
    500.0,    // cur_cache_pressure
    4.0,      // cur_governor
    500.0,    // process_count
};

// Output denormalization ranges
// Model outputs [0,1] -> multiply by range to get real values
const float target_min[NUM_OUTPUTS] = {0.0,  10.0, 0.0};  // swappiness, cache_pressure, governor
const float target_max[NUM_OUTPUTS] = {100.0, 500.0, 4.0};

// --- Global objects ---
InferenceEngine engine;
char rxBuffer[MAX_MESSAGE_SIZE];
int rxIndex = 0;
StaticJsonDocument<1024> inputDoc;
StaticJsonDocument<256> outputDoc;

// Statistics
unsigned long messagesProcessed = 0;
unsigned long inferenceErrors = 0;

void setup() {
    Serial.begin(SERIAL_BAUD);
    delay(100);
    
    pinMode(LED_PIN, OUTPUT);
    
    // Initialize the TFLite inference engine
    Serial.println("{\"status\":\"boot\",\"firmware\":\"step3_tinyml_optimizer\"}");
    
    Serial.print("{\"status\":\"loading_model\",\"model_bytes\":");
    Serial.print(model_data_len);
    Serial.println("}");
    
    if (engine.begin(model_data, model_data_len)) {
        Serial.print("{\"status\":\"model_ready\",\"arena_used\":");
        Serial.print(engine.getArenaUsed());
        Serial.print(",\"heap_free\":");
        Serial.print(ESP.getFreeHeap());
        Serial.println("}");
    } else {
        Serial.println("{\"status\":\"model_error\",\"error\":\"Failed to load TFLite model\"}");
        // Blink LED rapidly to indicate error
        while (true) {
            digitalWrite(LED_PIN, HIGH); delay(100);
            digitalWrite(LED_PIN, LOW); delay(100);
        }
    }
}

void loop() {
    // Read serial data
    while (Serial.available() > 0) {
        char c = Serial.read();
        
        if (c == '\n' || c == '\r') {
            if (rxIndex > 0) {
                rxBuffer[rxIndex] = '\0';
                processMessage(rxBuffer);
                rxIndex = 0;
            }
        } else if (rxIndex < MAX_MESSAGE_SIZE - 1) {
            rxBuffer[rxIndex++] = c;
        } else {
            rxIndex = 0;
        }
    }
    
    // Idle heartbeat (slow blink when waiting for data)
    static unsigned long lastBlink = 0;
    if (millis() - lastBlink > 2000) {
        lastBlink = millis();
        digitalWrite(LED_PIN, !digitalRead(LED_PIN));
    }
}

/**
 * Process an incoming message: parse JSON, run inference, send response.
 * 
 * This is the core function that ties everything together:
 *   Raw JSON -> Parse -> Normalize -> Inference -> Denormalize -> Response JSON
 */
void processMessage(const char* msg) {
    unsigned long totalStart = micros();
    
    // Handle simple commands
    if (strcmp(msg, "PING") == 0) {
        Serial.print("CACHEOPTIMATE:PONG:");
        Serial.println(millis());
        return;
    }
    if (strcmp(msg, "IDENTIFY") == 0) {
        Serial.println("CACHEOPTIMATE:IDENTIFY:step3_tinyml_optimizer:v1.0");
        return;
    }
    if (strcmp(msg, "STATUS") == 0) {
        outputDoc.clear();
        outputDoc["status"] = "info";
        outputDoc["firmware"] = "step3_tinyml_optimizer";
        outputDoc["model_ready"] = engine.isReady();
        outputDoc["messages"] = messagesProcessed;
        outputDoc["errors"] = inferenceErrors;
        outputDoc["heap_free"] = ESP.getFreeHeap();
        outputDoc["uptime_ms"] = millis();
        serializeJson(outputDoc, Serial);
        Serial.println();
        return;
    }
    
    // --- Parse JSON metrics ---
    DeserializationError error = deserializeJson(inputDoc, msg);
    if (error) {
        outputDoc.clear();
        outputDoc["status"] = "parse_error";
        outputDoc["error"] = error.c_str();
        serializeJson(outputDoc, Serial);
        Serial.println();
        return;
    }
    
    // --- Extract and normalize features ---
    float features[NUM_FEATURES];
    
    // Feature 0: CPU temperature
    features[0] = inputDoc["cpu_temp"] | 50.0f;
    
    // Features 1-4: Per-core CPU usage
    JsonArray cpuArray = inputDoc["cpu"];
    for (int i = 0; i < 4; i++) {
        features[1 + i] = (i < (int)cpuArray.size()) ? (cpuArray[i] | 0.0f) : 0.0f;
    }
    
    // Features 5-7: Load averages
    JsonArray loadArray = inputDoc["load"];
    for (int i = 0; i < 3; i++) {
        features[5 + i] = (i < (int)loadArray.size()) ? (loadArray[i] | 0.0f) : 0.0f;
    }
    
    // Features 8-11: Memory metrics
    features[8]  = inputDoc["mem_pct"]    | 50.0f;
    features[9]  = inputDoc["mem_avail"]  | 4000.0f;
    features[10] = inputDoc["swap_pct"]   | 0.0f;
    features[11] = inputDoc["cache_mb"]   | 1000.0f;
    
    // Features 12-15: I/O metrics
    features[12] = inputDoc["io_r"]       | 0.0f;
    features[13] = inputDoc["io_w"]       | 0.0f;
    features[14] = inputDoc["dirty_kb"]   | 0.0f;
    features[15] = inputDoc["ctx_sw"]     | 5000.0f;
    
    // Features 16-19: Current config
    features[16] = inputDoc["swappiness"]   | 60.0f;
    features[17] = inputDoc["cache_press"]  | 100.0f;
    features[18] = inputDoc["governor"]     | 1.0f;
    features[19] = inputDoc["procs"]        | 300.0f;
    
    // Apply min-max normalization: normalized = (value - min) / (max - min)
    float normalized[NUM_FEATURES];
    for (int i = 0; i < NUM_FEATURES; i++) {
        float range = feature_max[i] - feature_min[i];
        if (range < 0.001f) range = 1.0f;  // Avoid division by zero
        normalized[i] = (features[i] - feature_min[i]) / range;
        // Clamp to [0, 1]
        normalized[i] = max(0.0f, min(1.0f, normalized[i]));
    }
    
    // --- Run inference ---
    float output[NUM_OUTPUTS];
    
    // LED ON during inference (visual indicator)
    digitalWrite(LED_PIN, HIGH);
    
    bool success = engine.predict(normalized, NUM_FEATURES, output, NUM_OUTPUTS);
    
    digitalWrite(LED_PIN, LOW);
    
    if (!success) {
        inferenceErrors++;
        outputDoc.clear();
        outputDoc["status"] = "inference_error";
        serializeJson(outputDoc, Serial);
        Serial.println();
        return;
    }
    
    messagesProcessed++;
    
    // --- Denormalize outputs to real parameter values ---
    // output[0] = swappiness (0-1) -> (0-100)
    // output[1] = cache_pressure (0-1) -> (10-500)
    // output[2] = governor (0-1) -> (0-4), round to nearest integer
    
    float rec_swappiness = output[0] * (target_max[0] - target_min[0]) + target_min[0];
    float rec_cache_pressure = output[1] * (target_max[1] - target_min[1]) + target_min[1];
    int rec_governor = (int)round(output[2] * (target_max[2] - target_min[2]) + target_min[2]);
    
    // Clamp to valid ranges
    rec_swappiness = max(0.0f, min(100.0f, rec_swappiness));
    rec_cache_pressure = max(10.0f, min(500.0f, rec_cache_pressure));
    rec_governor = max(0, min(4, rec_governor));
    
    unsigned long totalTime = micros() - totalStart;
    
    // --- Send response ---
    outputDoc.clear();
    outputDoc["status"] = "ok";
    outputDoc["rec_swappiness"] = (int)round(rec_swappiness);
    outputDoc["rec_cache_pressure"] = (int)round(rec_cache_pressure);
    outputDoc["rec_governor"] = rec_governor;
    
    // Include confidence metric (raw output variance - lower = more confident)
    // This is a simple heuristic: if all outputs are near 0 or 1, the model
    // is "sure". If they're near 0.5, it's uncertain.
    float confidence = 0;
    for (int i = 0; i < NUM_OUTPUTS; i++) {
        float dist_from_center = abs(output[i] - 0.5f) * 2.0f;
        confidence += dist_from_center;
    }
    confidence /= NUM_OUTPUTS;
    outputDoc["confidence"] = round(confidence * 100) / 100.0;
    
    // Timing info
    outputDoc["inference_us"] = engine.getLastInferenceTime();
    outputDoc["total_us"] = totalTime;
    outputDoc["msg_num"] = messagesProcessed;
    outputDoc["heap_free"] = ESP.getFreeHeap();
    
    serializeJson(outputDoc, Serial);
    Serial.println();
}
