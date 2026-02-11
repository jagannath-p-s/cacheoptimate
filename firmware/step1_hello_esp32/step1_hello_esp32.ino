/*
 * =============================================================================
 * CacheOptimate - Step 1: Hello ESP32
 * =============================================================================
 *
 * WHAT THIS DOES:
 *   The simplest possible firmware to verify your ESP32 is connected and
 *   communicating over USB serial. It does two things:
 *   1. Blinks the onboard LED (visual proof the ESP32 is running)
 *   2. Sends "HELLO" messages over serial (proof of USB communication)
 *
 * WHY START HERE:
 *   Before building anything complex, you must verify the basics work:
 *   - Can you compile and upload code to the ESP32?
 *   - Does USB serial communication work?
 *   - Can you send AND receive data?
 *
 *   If this step fails, nothing else will work. Debug this first.
 *
 * HARDWARE:
 *   ESP32 DevKit with CP2102 (Silicon Labs) USB-UART bridge
 *   Connected via USB to your Linux machine
 *
 * UPLOAD:
 *   arduino-cli compile --fqbn esp32:esp32:esp32 firmware/step1_hello_esp32/
 *   arduino-cli upload --fqbn esp32:esp32:esp32 --port /dev/ttyUSB0 firmware/step1_hello_esp32/
 *
 * SERIAL MONITOR:
 *   arduino-cli monitor --port /dev/ttyUSB0 --config baudrate=115200
 *   (or use: python3 host/verify_esp32.py)
 *
 * PROTOCOL:
 *   - ESP32 sends: "CACHEOPTIMATE:HELLO:<uptime_ms>\n" every second
 *   - ESP32 listens for: "PING\n"
 *   - ESP32 responds with: "CACHEOPTIMATE:PONG:<uptime_ms>\n"
 *   This simple protocol lets the host script verify two-way communication.
 * =============================================================================
 */

// The built-in LED pin varies by ESP32 board. Most DevKit boards use GPIO 2.
// If your LED doesn't blink, try changing this to 4, 5, or check your board docs.
#define LED_PIN 2

// Serial communication speed in bits per second (baud).
// 115200 is the standard "fast" speed that all serial tools support.
// We DON'T use faster speeds (921600) because:
//   1. 115200 is fast enough for JSON messages (we send ~200 bytes every second)
//   2. Higher speeds can cause data corruption on some USB-serial adapters
//   3. Debugging is easier at standard speeds
#define SERIAL_BAUD 115200

// How often to send a HELLO message (milliseconds)
#define HELLO_INTERVAL_MS 1000

// Buffer for receiving serial commands
#define RX_BUFFER_SIZE 64
char rxBuffer[RX_BUFFER_SIZE];
int rxIndex = 0;

// Timing without delay() - using millis() instead.
// WHY: delay() blocks the CPU, preventing it from doing anything else.
// millis() lets us check "has enough time passed?" without blocking,
// so we can simultaneously listen for incoming serial data.
unsigned long lastHelloTime = 0;
bool ledState = false;

void setup() {
    // Initialize serial communication
    // This opens the USB-serial connection at 115200 baud.
    // On ESP32, Serial uses the USB-UART bridge (CP2102) by default.
    Serial.begin(SERIAL_BAUD);
    
    // Wait a moment for serial to initialize
    // Some ESP32 boards need a brief delay after Serial.begin()
    delay(100);
    
    // Configure the LED pin as an output
    pinMode(LED_PIN, OUTPUT);
    
    // Send a startup message so the host knows we just booted
    Serial.println("CACHEOPTIMATE:BOOT:step1_hello_esp32");
    Serial.print("CACHEOPTIMATE:INFO:Free heap bytes=");
    Serial.println(ESP.getFreeHeap());
}

void loop() {
    // --- Task 1: Send periodic HELLO messages ---
    // millis() returns milliseconds since the ESP32 booted.
    // We compare against our last send time to create a non-blocking timer.
    unsigned long now = millis();
    
    if (now - lastHelloTime >= HELLO_INTERVAL_MS) {
        lastHelloTime = now;
        
        // Toggle LED state (blink)
        ledState = !ledState;
        digitalWrite(LED_PIN, ledState ? HIGH : LOW);
        
        // Send HELLO with uptime so the host can verify messages are fresh
        Serial.print("CACHEOPTIMATE:HELLO:");
        Serial.println(now);
    }
    
    // --- Task 2: Listen for incoming commands ---
    // Serial.available() returns how many bytes are waiting to be read.
    // We read them one at a time into our buffer until we get a newline ('\n'),
    // which signals the end of a command.
    while (Serial.available() > 0) {
        char c = Serial.read();
        
        if (c == '\n' || c == '\r') {
            // End of command - process it
            if (rxIndex > 0) {
                rxBuffer[rxIndex] = '\0';  // Null-terminate the string
                processCommand(rxBuffer);
                rxIndex = 0;  // Reset buffer for next command
            }
        } else if (rxIndex < RX_BUFFER_SIZE - 1) {
            // Add character to buffer (with overflow protection)
            rxBuffer[rxIndex++] = c;
        } else {
            // Buffer overflow - reset (malformed input protection)
            rxIndex = 0;
        }
    }
}

/**
 * Process a received serial command.
 * 
 * Currently supports:
 *   PING        -> responds with PONG (connection test)
 *   STATUS      -> responds with system info (memory, uptime)
 *   IDENTIFY    -> responds with firmware version info
 */
void processCommand(const char* cmd) {
    if (strcmp(cmd, "PING") == 0) {
        // Simple echo-back test - proves bidirectional communication works
        Serial.print("CACHEOPTIMATE:PONG:");
        Serial.println(millis());
    }
    else if (strcmp(cmd, "STATUS") == 0) {
        // Report ESP32 system status
        Serial.print("CACHEOPTIMATE:STATUS:heap=");
        Serial.print(ESP.getFreeHeap());
        Serial.print(",uptime=");
        Serial.print(millis());
        Serial.print(",cpu_freq=");
        Serial.print(ESP.getCpuFreqMHz());
        Serial.println("MHz");
    }
    else if (strcmp(cmd, "IDENTIFY") == 0) {
        // Report firmware identity - useful when multiple sketches exist
        Serial.println("CACHEOPTIMATE:IDENTIFY:step1_hello_esp32:v1.0");
    }
    else {
        // Unknown command - echo it back with error prefix
        Serial.print("CACHEOPTIMATE:ERROR:unknown_command=");
        Serial.println(cmd);
    }
}
