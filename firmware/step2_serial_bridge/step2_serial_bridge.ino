/*
 * =============================================================================
 * CacheOptimate - Step 2: Serial Bridge (JSON Metrics Receiver)
 * =============================================================================
 *
 * WHAT THIS DOES:
 *   Receives JSON-formatted system metrics from the Linux host over USB serial,
 *   parses them, and echoes back a confirmation with summary statistics.
 *   
 *   This is the "bridge" step - it proves we can send structured data to the
 *   ESP32 and get structured responses back. In Step 3, we'll replace the
 *   echo logic with actual TFLite inference.
 *
 * WHY JSON:
 *   We use JSON because:
 *   1. Human-readable - you can read the serial monitor and understand the data
 *   2. Self-describing - field names are included, no need to remember byte offsets
 *   3. Standard - Python's json module and ArduinoJson both support it natively
 *   4. Debuggable - copy/paste messages to test parsers independently
 *   
 *   The tradeoff: JSON is ~5x larger than binary protocols. For our use case
 *   (~200 bytes per message at 115200 baud), this adds only ~17ms of
 *   transmission time - negligible for system tuning that happens every 1-5s.
 *
 * MESSAGE FORMAT (Host -> ESP32):
 *   {
 *     "cpu_temp": 62.5,
 *     "cpu": [45.2, 30.1, 80.5, 22.0],
 *     "load": [1.2, 0.8, 0.5],
 *     "mem_pct": 67.3,
 *     "mem_avail": 2500.0,
 *     "swap_pct": 5.2,
 *     "cache_mb": 1200.0,
 *     "io_r": 150.0,
 *     "io_w": 80.0,
 *     "dirty_kb": 256,
 *     "ctx_sw": 5000.0,
 *     "swappiness": 60,
 *     "cache_press": 100,
 *     "governor": 1,
 *     "procs": 345
 *   }
 *
 * MESSAGE FORMAT (ESP32 -> Host):
 *   {
 *     "status": "ok",
 *     "cpu_avg": 44.5,
 *     "mem_pct": 67.3,
 *     "heap_free": 250000,
 *     "parse_us": 1200,
 *     "uptime_ms": 15000
 *   }
 *
 * UPLOAD:
 *   arduino-cli compile --fqbn esp32:esp32:esp32 firmware/step2_serial_bridge/
 *   arduino-cli upload --fqbn esp32:esp32:esp32 --port /dev/ttyUSB0 firmware/step2_serial_bridge/
 * =============================================================================
 */

#include <ArduinoJson.h>

#define SERIAL_BAUD 115200
#define LED_PIN 2

// Maximum size of an incoming JSON message in bytes.
// Our metrics JSON is ~300 bytes, so 512 gives comfortable headroom.
// WHY NOT BIGGER: ESP32 has 520KB SRAM total, but the ArduinoJson document
// also needs memory for the parsed DOM tree. Keep messages reasonable.
#define MAX_MESSAGE_SIZE 512

// ArduinoJson requires a "document" to parse JSON into.
// StaticJsonDocument allocates on the stack (fast, no fragmentation).
// The template parameter is the memory pool size in bytes.
// Rule of thumb: 2x the JSON string size for the DOM tree.
StaticJsonDocument<1024> inputDoc;
StaticJsonDocument<256> outputDoc;

// Serial receive buffer
char rxBuffer[MAX_MESSAGE_SIZE];
int rxIndex = 0;

// Statistics
unsigned long messagesReceived = 0;
unsigned long parseErrors = 0;
unsigned long lastActivityTime = 0;

void setup() {
    Serial.begin(SERIAL_BAUD);
    delay(100);
    
    pinMode(LED_PIN, OUTPUT);
    
    // Boot announcement
    Serial.println("{\"status\":\"boot\",\"firmware\":\"step2_serial_bridge\",\"version\":\"1.0\"}");
    
    lastActivityTime = millis();
}

void loop() {
    // --- Read serial data character by character ---
    // We accumulate characters until we see a newline, which marks
    // the end of a JSON message. This is called "line-delimited JSON"
    // and is a common protocol for serial communication.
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
            // Buffer overflow - discard and reset
            rxIndex = 0;
            parseErrors++;
        }
    }
    
    // --- Idle heartbeat ---
    // If no messages received for 5 seconds, blink LED slowly
    // to show the ESP32 is alive and waiting for data.
    if (millis() - lastActivityTime > 5000) {
        static unsigned long lastBlink = 0;
        if (millis() - lastBlink > 1000) {
            lastBlink = millis();
            digitalWrite(LED_PIN, !digitalRead(LED_PIN));
        }
    }
}

/**
 * Parse an incoming JSON message and send a response.
 *
 * PARSING WITH ARDUINOJSON:
 *   ArduinoJson is the de-facto JSON library for Arduino/ESP32.
 *   It's designed for memory-constrained environments:
 *   - No dynamic memory allocation (uses fixed buffer)
 *   - No exceptions (returns error codes)
 *   - Handles malformed input gracefully (no crashes)
 */
void processMessage(const char* msg) {
    unsigned long parseStart = micros();  // Time the parse for profiling
    
    // --- Handle simple text commands (backward compatibility with Step 1) ---
    if (strcmp(msg, "PING") == 0) {
        Serial.print("CACHEOPTIMATE:PONG:");
        Serial.println(millis());
        return;
    }
    if (strcmp(msg, "IDENTIFY") == 0) {
        Serial.println("CACHEOPTIMATE:IDENTIFY:step2_serial_bridge:v1.0");
        return;
    }
    
    // --- Parse JSON metrics ---
    // deserializeJson() parses the JSON string into the document.
    // It returns an error code, NOT an exception (safe for embedded use).
    DeserializationError error = deserializeJson(inputDoc, msg);
    
    if (error) {
        // Parse failed - send error response
        outputDoc.clear();
        outputDoc["status"] = "error";
        outputDoc["error"] = error.c_str();
        outputDoc["raw_length"] = strlen(msg);
        serializeJson(outputDoc, Serial);
        Serial.println();
        parseErrors++;
        return;
    }
    
    // --- Extract metrics from parsed JSON ---
    // Using the | operator for default values: if a field is missing,
    // use the default instead of crashing. Defensive programming.
    float cpuTemp = inputDoc["cpu_temp"] | 0.0f;
    
    // Per-core CPU usage array
    float cpuUsage[4] = {0};
    JsonArray cpuArray = inputDoc["cpu"];
    for (int i = 0; i < 4 && i < (int)cpuArray.size(); i++) {
        cpuUsage[i] = cpuArray[i] | 0.0f;
    }
    
    // Calculate average CPU usage
    float cpuAvg = 0;
    for (int i = 0; i < 4; i++) cpuAvg += cpuUsage[i];
    cpuAvg /= 4.0;
    
    float memPct = inputDoc["mem_pct"] | 0.0f;
    float swapPct = inputDoc["swap_pct"] | 0.0f;
    int swappiness = inputDoc["swappiness"] | 60;
    int cachePressure = inputDoc["cache_press"] | 100;
    int governor = inputDoc["governor"] | 1;
    
    unsigned long parseTime = micros() - parseStart;
    
    // --- Flash LED to indicate data received ---
    digitalWrite(LED_PIN, HIGH);
    
    messagesReceived++;
    lastActivityTime = millis();
    
    // --- Send response ---
    // In Step 2, we just echo back a summary to confirm parsing worked.
    // In Step 3, this will be replaced with TFLite inference results.
    outputDoc.clear();
    outputDoc["status"] = "ok";
    outputDoc["msg_num"] = messagesReceived;
    outputDoc["cpu_avg"] = round(cpuAvg * 10) / 10.0;  // 1 decimal place
    outputDoc["cpu_temp"] = round(cpuTemp * 10) / 10.0;
    outputDoc["mem_pct"] = round(memPct * 10) / 10.0;
    outputDoc["swap_pct"] = round(swapPct * 10) / 10.0;
    outputDoc["cur_config"]["sw"] = swappiness;
    outputDoc["cur_config"]["cp"] = cachePressure;
    outputDoc["cur_config"]["gov"] = governor;
    outputDoc["heap_free"] = ESP.getFreeHeap();
    outputDoc["parse_us"] = parseTime;  // Microseconds to parse JSON
    outputDoc["uptime_ms"] = millis();
    
    // Serialize and send
    serializeJson(outputDoc, Serial);
    Serial.println();  // Newline delimiter
    
    // LED off after response sent
    digitalWrite(LED_PIN, LOW);
}
