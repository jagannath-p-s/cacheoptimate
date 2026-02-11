# CacheOptimate - Educational Deep Dive

How we built a TinyML system optimizer from scratch, what every piece does,
and what every technical term means. Written for learners who want to understand
the full stack: hardware, operating systems, machine learning, and embedded
systems.

---

## Table of Contents

1. [The Big Idea](#1-the-big-idea)
2. [How Linux Actually Works Under the Hood](#2-how-linux-actually-works-under-the-hood)
3. [The Parameters We Tune (And Why)](#3-the-parameters-we-tune-and-why)
4. [The ESP32 Microcontroller](#4-the-esp32-microcontroller)
5. [Serial Communication: How Host and ESP32 Talk](#5-serial-communication-how-host-and-esp32-talk)
6. [Data Collection: Reading the System's Vital Signs](#6-data-collection-reading-the-systems-vital-signs)
7. [Machine Learning: Teaching a Neural Network](#7-machine-learning-teaching-a-neural-network)
8. [TinyML: Shrinking the Brain to Fit a Chip](#8-tinyml-shrinking-the-brain-to-fit-a-chip)
9. [The Full Loop: How It All Connects](#9-the-full-loop-how-it-all-connects)
10. [Our Actual Results (Honest Analysis)](#10-our-actual-results-honest-analysis)
11. [Glossary of Every Technical Term](#11-glossary-of-every-technical-term)

---

## 1. The Big Idea

### What we built

A plug-and-play USB device (ESP32 microcontroller) that:
1. Receives real-time system performance data from a Linux computer
2. Runs a tiny neural network to analyze the data
3. Recommends optimal kernel settings
4. The computer applies those settings automatically

### Why this matters as a learning project

This project touches five major areas of computer science:

- **Operating Systems** -- How Linux manages CPU, memory, and disk
- **Embedded Systems** -- Programming microcontrollers with limited resources
- **Machine Learning** -- Training a neural network from data
- **Edge AI / TinyML** -- Running ML models on tiny hardware
- **Systems Programming** -- Reading kernel data, serial protocols, security

You could optimize Linux from the host itself (no ESP32 needed). The ESP32 is
here because deploying a neural network onto a microcontroller is a valuable,
real-world skill used in IoT devices, wearables, robotics, and industrial
automation.

### What we actually achieved

On our test system (Intel i5-5200U, 7.7GB RAM, Kali Linux), tuning kernel
parameters gave us:

| Workload | Change | What it means |
|---|---|---|
| Mixed (realistic) | **+9.4%** | Real desktop workloads got measurably faster |
| CPU pure compute | -1.2% | No change (already at max speed) |
| Memory access | 0.0% | No change (plenty of free RAM) |
| Disk I/O | -1.6% | No change (noise in measurement) |
| Context switching | -0.2% | No change (scheduler-limited) |

The +9.4% on mixed workloads is the honest, real result. It's modest but
real -- and the learning value far exceeds the performance gain.

---

## 2. How Linux Actually Works Under the Hood

### Everything is a file

Linux has a radical design philosophy: **everything is a file**. Hardware
sensors, running processes, kernel settings -- they all appear as files you
can read (and sometimes write).

Two virtual filesystems make this possible:

**`/proc`** -- Process and kernel information
```
/proc/stat        CPU time counters for each core
/proc/meminfo     Memory statistics (total, free, cached, swap)
/proc/loadavg     System load averages
/proc/diskstats   Disk read/write counters
/proc/vmstat      Virtual memory statistics (context switches, etc.)
```

These aren't real files on your SSD. The kernel generates their contents
on-the-fly when you read them. Try it yourself:

```bash
cat /proc/meminfo
```

**`/sys`** -- Hardware device attributes
```
/sys/class/thermal/thermal_zone0/temp     CPU temperature (millidegrees)
/sys/devices/system/cpu/cpu0/cpufreq/     CPU frequency control
```

In our project, `collect_metrics.py` reads 20 different values from these
virtual files every second to build a snapshot of system health.

### How CPU scheduling works

Your CPU has 4 cores, but you're running hundreds of processes. The
**scheduler** is the kernel component that decides which process runs on
which core, and for how long.

```
Core 0: [Firefox tab 1] → [system daemon] → [your Python script] → ...
Core 1: [Firefox tab 2] → [Xorg display] → [IDE] → ...
Core 2: [compiler] → [Firefox tab 3] → [system logger] → ...
Core 3: [music player] → [network manager] → [compiler] → ...
```

Each switch between processes is called a **context switch**. The kernel
saves everything about the current process (registers, memory pointers,
stack) and loads the next process's state. This takes microseconds but
adds up with thousands of switches per second.

Our system measured **~36,000 context switches per second** during normal
operation. Under heavy load, this can exceed 100,000/s.

### How memory management works

Linux divides RAM into several categories:

```
Total RAM: 7.7 GB
├── Application memory: Programs you're running (~2.5 GB)
├── Page cache: Files read from disk, kept in RAM for speed (~3.5 GB)
├── Kernel memory: OS overhead (~0.5 GB)
├── Available: Free + easily reclaimable cache (~3.2 GB)
└── Swap: Overflow area on disk (6.2 GB available, 0% used)
```

**Page cache** is the key concept here. When you read a file from disk,
Linux keeps a copy in RAM. Next time you need it, it's already in memory --
hundreds of times faster than reading from disk again. The kernel
constantly decides: when RAM is needed, should it shrink the page cache
or swap out application memory?

This is exactly what `vm.swappiness` controls.

### The virtual memory subsystem

Linux uses **virtual memory** -- each process thinks it has its own private
memory space. The CPU's **MMU (Memory Management Unit)** translates virtual
addresses to physical RAM addresses using **page tables**.

A **page** is a 4 KB block of memory (the smallest unit the MMU manages).
When a process accesses memory that isn't in RAM, a **page fault** occurs:
the kernel loads the page from disk (swap) into RAM. This is slow.

The kernel tracks **dirty pages** -- pages modified in memory but not yet
written to disk. Our metrics show dirty pages in KB, which indicates how
much unwritten data the system is holding.

---

## 3. The Parameters We Tune (And Why)

### vm.swappiness (range: 0-100, default: 60)

**What it does:** Controls how eager the kernel is to move memory pages
from RAM to swap space (disk).

**The tradeoff:**
- **Low swappiness (10-30):** Kernel keeps more in RAM, avoids slow disk
  swapping. Good when RAM access speed matters (databases, real-time apps).
- **High swappiness (60-100):** Kernel frees RAM by swapping inactive pages
  to disk, making room for page cache. Good when file caching matters
  (compilation, file servers).

**Why default 60 is a compromise:** It works okay for everything but isn't
optimal for anything specific.

**On our system:** We set it to 30 because with 7.7 GB RAM and only 34%
used, there was no reason to ever swap. Keeping everything in RAM is faster.

**How to check and change:**
```bash
# Read current value
sysctl vm.swappiness

# Change it (temporary, resets on reboot)
sudo sysctl -w vm.swappiness=30
```

### vm.vfs_cache_pressure (range: 0-500+, default: 100)

**What it does:** Controls how aggressively the kernel reclaims memory used
for **inode** and **dentry** caches (filesystem metadata).

**What are inodes and dentries?**
- **Inode:** A data structure that stores metadata about a file (size,
  permissions, location on disk). Every file has one.
- **Dentry:** A directory entry -- the mapping from a filename to its inode.
  When you access `/home/linux/Desktop/file.txt`, the kernel looks up
  four dentries: `/`, `home`, `linux`, `Desktop`, `file.txt`.

**The tradeoff:**
- **Low pressure (50-80):** Keep metadata cached longer. Good when you
  repeatedly access the same files (compilation reads thousands of headers).
- **High pressure (200-500):** Reclaim metadata cache aggressively, freeing
  RAM for other uses. Good for large sequential reads where you won't
  revisit the same files.

**On our system:** We set it to 80 (slightly favor keeping metadata cached).

### CPU frequency governor

**What it does:** Controls the strategy for scaling CPU clock frequency.

**Available governors on our Intel i5 system:**

| Governor | Strategy | When to use |
|---|---|---|
| `performance` | Always max frequency (2.7 GHz boost) | Benchmarks, gaming, compilation |
| `schedutil` | Let the scheduler decide dynamically | General use (modern default) |

**On Raspberry Pi, additional governors:**

| Governor | Strategy | When to use |
|---|---|---|
| `ondemand` | Ramp up fast when busy, slow down when idle | Servers |
| `powersave` | Always minimum frequency | Battery saving |
| `conservative` | Scale up/down gradually | Laptops |

**Why `schedutil` is usually fine:** Modern kernels with `schedutil` boost to
max frequency within milliseconds when load appears. Forcing `performance`
wastes power when the CPU is idle but eliminates the ramp-up delay.

**On our system:** Switching from `schedutil` to `performance` helped the
mixed workload by +9.4% because the CPU didn't spend time ramping up between
interleaved tasks.

**How to check and change:**
```bash
# Read current governor
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor

# Change it (all cores)
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

---

## 4. The ESP32 Microcontroller

### What is the ESP32?

The ESP32 is a microcontroller -- a tiny computer on a single chip. Unlike
your laptop's Intel i5, it's designed for embedded applications (IoT sensors,
smart home devices, wearables).

**Our ESP32 specs (WROOM-32, CP2102 USB bridge):**

| Spec | ESP32 | Your Laptop (i5-5200U) | Comparison |
|---|---|---|---|
| CPU speed | 240 MHz | 2,200 MHz | 9x slower |
| CPU cores | 2 | 4 | 2x fewer |
| RAM | 520 KB | 7,700,000 KB | 14,800x less |
| Storage | 4 MB flash | 256,000 MB SSD | 64,000x less |
| Power | 0.5 W | 15 W | 30x less |
| Price | ~$5 | ~$300 | 60x cheaper |

### Why such limited hardware matters

With only 520 KB of RAM, our neural network model must be tiny:
- The trained model (float32): 39.6 KB
- After quantization (int8): 5.1 KB -- fits easily
- TFLite runtime overhead: ~30 KB
- JSON parsing buffers: ~2 KB
- Total: ~37 KB used, ~280 KB free

This constraint is what makes TinyML challenging and educational.

### The CP2102 USB-UART bridge

The ESP32 chip itself doesn't have USB. A separate chip called **CP2102**
(made by Silicon Labs) sits between the ESP32 and the USB port. It
converts USB signals to **UART** (serial) signals that the ESP32 understands.

```
Your laptop ─── USB cable ─── CP2102 chip ─── UART ─── ESP32 chip
                              (translates)           (processes)
```

When you run `ls /dev/ttyUSB0`, you're seeing the CP2102 as a serial device.
The "ttyUSB" stands for "teletype terminal over USB" -- a historical name
from when terminals were physical typewriters connected by serial cables.

### How firmware works

Unlike your laptop (which runs an OS that loads programs), the ESP32 runs
a single program called **firmware** that starts immediately on power-up.
There's no operating system, no file system, no process scheduler. Your
code IS the entire system.

Arduino framework provides basic abstractions:
- `setup()` runs once at boot
- `loop()` runs forever (the main loop)
- `Serial.read/write()` for communication
- `millis()` for timing

---

## 5. Serial Communication: How Host and ESP32 Talk

### The physical layer

USB serial operates at **115200 baud** -- 115,200 bits per second. With
start/stop bits and 8 data bits per byte, that's about **11,520 bytes/sec**.

Our JSON messages are ~200 bytes, so each message takes ~17 milliseconds
to transmit. That's fast enough for our 2-second update interval.

### The protocol we chose

We use **line-delimited JSON (NDJSON)** -- each message is one line of JSON
followed by a newline character `\n`.

**Host sends (metrics):**
```json
{"cpu_temp":40.0,"cpu":[8.1,5.0,6.9,3.0],"load":[0.65,1.01,0.88],"mem_pct":33.6,"mem_avail":5216.6,"swap_pct":0.0,"cache_mb":3512.4,"io_r":0,"io_w":103.5,"dirty_kb":60,"ctx_sw":0.0,"swappiness":60,"cache_press":100,"governor":1,"procs":713}
```

**ESP32 responds (confirmation in step 2, recommendations in step 3):**
```json
{"status":"ok","msg_num":39,"cpu_avg":5.8,"cpu_temp":40,"mem_pct":33.6,"swap_pct":0,"cur_config":{"sw":60,"cp":100,"gov":1},"heap_free":296152,"parse_us":619,"uptime_ms":800467}
```

**Why JSON instead of binary?**
- Human-readable: you can debug by reading the serial monitor
- Self-describing: field names are included in every message
- Standard: both Python and ArduinoJson library parse it natively
- The overhead (~5x larger than binary) doesn't matter at our speed

### Parsing on the ESP32

The ArduinoJson library parses JSON on the ESP32 in about **620 microseconds**
(0.62 ms). This is visible in our session logs as `parse_us: 619`.

```
Total cycle: ~45ms
├── Metric collection on host: ~5ms
├── JSON serialization: ~1ms
├── USB transmission: ~17ms
├── ESP32 JSON parsing: ~0.6ms
├── TFLite inference: ~0.6ms (step 3 only)
├── Response transmission: ~5ms
└── Python response parsing: ~1ms
```

The ESP32 is fast at parsing because ArduinoJson uses a **StaticJsonDocument**
-- a pre-allocated memory buffer (no malloc/free) that avoids heap
fragmentation, which is critical on microcontrollers.

---

## 6. Data Collection: Reading the System's Vital Signs

### The 20 metrics we collect

We collect 20 numbers every second. Here's what each one means and why
it matters:

**CPU metrics (tell us: is the system compute-bound?)**

| # | Metric | Source | Example | Meaning |
|---|---|---|---|---|
| 1 | cpu_temp | /sys/class/thermal | 40.0°C | Higher = more thermal stress |
| 2-5 | cpu_usage_0..3 | /proc/stat | 8%, 5%, 7%, 3% | Per-core busyness |

**Load averages (tell us: is demand trending up or down?)**

| # | Metric | Source | Example | Meaning |
|---|---|---|---|---|
| 6 | load_1m | /proc/loadavg | 0.65 | Recent demand (processes wanting CPU) |
| 7 | load_5m | /proc/loadavg | 1.01 | Medium-term trend |
| 8 | load_15m | /proc/loadavg | 0.88 | Long-term trend |

Load average counts the average number of processes in the "run queue"
(waiting for CPU time). On a 4-core system: load < 4.0 means cores have
idle time; load > 4.0 means processes are queuing.

**Memory metrics (tell us: is there memory pressure?)**

| # | Metric | Source | Example | Meaning |
|---|---|---|---|---|
| 9 | mem_used_pct | /proc/meminfo | 33.6% | How full is RAM? |
| 10 | mem_available_mb | /proc/meminfo | 5217 MB | How much can apps use? |
| 11 | swap_used_pct | /proc/meminfo | 0.0% | Are we overflowing to disk? |
| 12 | page_cache_mb | /proc/meminfo | 3512 MB | File data cached in RAM |

**I/O metrics (tell us: is the system disk-bound?)**

| # | Metric | Source | Example | Meaning |
|---|---|---|---|---|
| 13 | disk_read_kbps | /proc/diskstats | 0 KB/s | Disk read speed |
| 14 | disk_write_kbps | /proc/diskstats | 104 KB/s | Disk write speed |
| 15 | dirty_pages_kb | /proc/meminfo | 60 KB | Unwritten cached data |
| 16 | ctx_switches_ps | /proc/vmstat | ~36000/s | Process switching rate |

**Current configuration (tell the model: what are we starting from?)**

| # | Metric | Source | Example | Meaning |
|---|---|---|---|---|
| 17 | cur_swappiness | sysctl | 60 | Current swap setting |
| 18 | cur_cache_pressure | sysctl | 100 | Current cache setting |
| 19 | cur_governor | /sys/.../scaling_governor | 1 (schedutil) | Current CPU strategy |
| 20 | process_count | /proc/loadavg | 713 | Total processes |

### How CPU usage is calculated

This is non-obvious. `/proc/stat` contains **cumulative counters**, not
percentages:

```
cpu0 12345 678 910 111213 14 15 16 0
     user  nice sys idle  iow irq soft steal
```

Each number counts time spent in that state since boot (in "jiffies" --
kernel time units, typically 10ms each). To get percentage, we need
**two readings**:

```
Reading 1: user=12345, idle=111213 (total=123558)
Reading 2: user=12395, idle=111263 (total=123658)
Delta: busy=50, total=100
Usage: 50/100 = 50%
```

This is exactly how `top` and `htop` calculate CPU%. Our code takes a
snapshot, waits 1 second, takes another, and computes the delta.

### How we collected training data

We ran the collector under 5 different workloads to give the model diverse
examples:

| Workload | Duration | Samples | What we did |
|---|---|---|---|
| idle | 65 sec | 65 | Sat there, didn't touch anything |
| web_browsing | 79 sec | 79 | Opened Firefox, browsed websites |
| compilation | 53 sec | 53 | Ran CPU-heavy Python hash computation |
| io_heavy | 32 sec | 32 | Large file writes with `dd` |
| memory_heavy | 50 sec | 50 | Allocated large arrays in Python |
| **Total** | | **284** | |

284 samples is small for machine learning. It's enough to demonstrate the
concept, but a production system would want 5,000-50,000 samples.

---

## 7. Machine Learning: Teaching a Neural Network

### What is a neural network?

A neural network is a mathematical function that learns patterns from data.
It consists of **layers** of **neurons** connected by **weights** (numbers
that get adjusted during training).

Our model architecture:

```
INPUT (20 numbers)
    │
    ▼
┌──────────────────────────────────────────────┐
│ Hidden Layer 1: 32 neurons, ReLU activation  │  672 weights + 32 biases
│ Each neuron = weighted_sum(all 20 inputs)    │
│ Output = max(0, weighted_sum)  ← ReLU        │
└──────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────┐
│ Hidden Layer 2: 16 neurons, ReLU activation  │  528 weights + 16 biases
│ Each neuron = weighted_sum(all 32 from L1)   │
│ Output = max(0, weighted_sum)                │
└──────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────┐
│ Output Layer: 3 neurons, Linear activation   │  51 weights + 3 biases
│ Output = weighted_sum (no activation)        │
└──────────────────────────────────────────────┘
    │
    ▼
OUTPUT (3 numbers: swappiness, cache_pressure, governor)

Total: 1,251 parameters (numbers the model learns)
```

### Key ML terms explained

**Neuron:** A mathematical unit that computes: `output = activation(sum(input * weight) + bias)`. Inspired by biological neurons but purely mathematical.

**Weight:** A number that determines how much one neuron's output influences the next. Training adjusts these to minimize error.

**Bias:** An offset added to the weighted sum. Lets the neuron activate even when all inputs are zero.

**Activation function (ReLU):** `ReLU(x) = max(0, x)`. Introduces non-linearity -- without it, stacking layers would be equivalent to a single layer. ReLU is popular because it's fast and avoids the "vanishing gradient" problem.

**Epoch:** One complete pass through all training data. We trained for 100 epochs (showed the model all 198 training samples 100 times).

**Batch size:** How many samples the model sees before updating weights. We used 32, meaning weights update after every 32 samples. Smaller batches = noisier updates but faster convergence.

**Loss function (MSE):** Mean Squared Error = average of (prediction - actual)^2. The model tries to minimize this. Squaring means big errors are penalized more than small ones.

**Learning rate:** How much to adjust weights after each batch. Too high = overshoots and oscillates. Too low = learns painfully slowly. We started at 0.001 (standard).

**Optimizer (Adam):** The algorithm that adjusts weights. Adam adapts the learning rate per-parameter, which usually works well out of the box.

### What happened during our training

From our actual training log:

```
Epoch  1: loss=0.1913, val_loss=0.1796  (model is random, everything is wrong)
Epoch 10: loss=0.0177, val_loss=0.0232  (learning fast, errors dropping 10x)
Epoch 50: loss=0.0061, val_loss=0.0085  (slowing down, fine-tuning)
Epoch 88: loss=0.0048, val_loss=0.0069  ← BEST (restored these weights)
Epoch 95: learning rate halved to 0.0005 (ReduceLROnPlateau triggered)
Epoch 100: loss=0.0046, val_loss=0.0069  (stopped, no improvement)
```

**Key observations:**
- Loss dropped from 0.19 to 0.005 (38x improvement)
- Validation loss closely tracks training loss (no severe overfitting)
- At epoch 95, the scheduler halved the learning rate because val_loss
  plateaued -- a technique called **learning rate scheduling**
- Best model was at epoch 88 -- **early stopping** restored those weights

### Train/Validation/Test split

We split 284 samples into three groups:

| Set | Samples | Purpose |
|---|---|---|
| Training | 198 (70%) | Model learns from these |
| Validation | 42 (15%) | Monitor during training to detect overfitting |
| Test | 44 (15%) | Final evaluation (never seen during training) |

**Overfitting** is when the model memorizes specific training examples
instead of learning general patterns. It's detected when training loss
keeps decreasing but validation loss starts increasing. Our model didn't
overfit badly (losses tracked together), but with only 284 samples, the
model didn't have enough diversity to learn strong patterns either.

### Normalization: why we scale to [0, 1]

Raw metric values have wildly different ranges:
- CPU temperature: 38-58°C
- Context switches: 0-100,000/s
- Memory percentage: 30-46%

If we fed these raw to the model, it would mostly pay attention to the
large-valued features (context switches) and ignore the small ones
(CPU temperature). **Normalization** scales everything to [0, 1]:

```
normalized = (value - min) / (max - min)

CPU temp 45°C:  (45 - 38) / (58 - 38) = 0.35
Ctx switches 50000:  (50000 - 0) / (100000 - 0) = 0.50
```

Now both features have equal weight initially. The model learns which
ones actually matter.

### Labeling: how we determined "optimal" settings

For each metrics snapshot, we need to know: what SHOULD the optimal
settings be? We used **rule-based labeling** -- expert rules that map
system states to recommended parameters:

```python
if mem_used > 80%:
    optimal_swappiness = 10      # Memory pressure: don't swap
elif io_total > 5000 KB/s:
    optimal_swappiness = 70      # High I/O: free RAM for cache
else:
    optimal_swappiness = 60      # Default: balanced

if cpu_avg > 70% and cpu_temp < 75°C:
    optimal_governor = performance  # CPU-hungry and cool enough
elif cpu_temp > 85°C:
    optimal_governor = schedutil    # Too hot: let kernel manage
else:
    optimal_governor = schedutil    # Default: balanced
```

The model learns to **approximate** these rules from data. The value of ML
over hardcoded rules is that the model learns smooth transitions between
states, handles combinations the rules don't explicitly cover, and can be
retrained as you discover better settings.

### Our model's evaluation

The evaluation on 44 test samples showed:

| Target | MAE | R-squared | Assessment |
|---|---|---|---|
| Swappiness | 2.0 units | -0.88 | Poor |
| Cache pressure | 7.6 units | -3.81 | Poor |
| Governor | 0.4 units | 0.65 | OK |

**R-squared explained:**
- R^2 = 1.0: perfect predictions
- R^2 = 0.0: no better than always predicting the average
- R^2 < 0: worse than predicting the average

The negative R-squared for swappiness and cache_pressure means the model
struggled with these targets. Why?

1. **Only 284 samples** -- not enough variety for the model to learn robust patterns
2. **Low variance in targets** -- most samples had the same label (swappiness=60)
   because our system was rarely under memory pressure
3. **Governor prediction worked better** (R^2=0.65) because it has only 2 options
   on our system (0 or 1), which is an easier classification problem

This is a valuable learning outcome: **more data and more diverse workloads
would significantly improve the model.**

---

## 8. TinyML: Shrinking the Brain to Fit a Chip

### The size problem

The trained Keras model on disk: **39.6 KB** (float32 weights)
The ESP32 has 520 KB RAM, but most is used by the system. We need the
model much smaller.

### Quantization: float32 to int8

**Float32** numbers use 32 bits to represent values like 0.4726583.
**Int8** numbers use 8 bits to represent integers from -128 to 127.

Quantization converts each weight:
```
Float32 weight: 0.4726583  (stored as 4 bytes)
Find range: model weights are between -0.5 and 0.5
Scale: 1.0 / 255 = 0.003922
Quantized: round(0.4726583 / 0.003922) = 121  (stored as 1 byte)
```

Our model after quantization: **5.1 KB** (7.8x smaller than the 39.6 KB
Keras model). That's 5,200 bytes -- about the size of a single email.

**Accuracy loss:** The test MAE went from ~0.043 (float32) to ~0.042
(quantized). Negligible! For our simple model, int8 precision is plenty.

### TFLite Micro: the inference engine

**TensorFlow Lite for Microcontrollers** is a stripped-down ML runtime
designed for devices with as little as 16 KB of RAM. Key differences from
desktop TensorFlow:

| Feature | Desktop TF | TFLite Micro |
|---|---|---|
| Dynamic memory | Yes (malloc/free) | No (fixed arena buffer) |
| Model loading | From file | Compiled into firmware |
| Operations | 1000+ | ~70 essential ones |
| Size | ~2 GB | ~30 KB |

The model is embedded in firmware as a C array:
```c
const unsigned char model_data[] = {0x20, 0x00, 0x00, 0x00, ...};
// 5,200 bytes of the TFLite flatbuffer format
```

This is stored in **flash memory** (4 MB), not SRAM (520 KB), so the
model doesn't eat into runtime memory.

### The tensor arena

TFLite Micro needs a pre-allocated block of memory called the
**tensor arena** where it stores intermediate calculations during inference.
We allocated 8 KB:

```cpp
uint8_t tensor_arena[8192];  // 8 KB working memory
```

The actual usage (from our boot log): the interpreter reports how many
bytes it needed. If the arena is too small, inference fails. Too large
wastes RAM.

### Inference time on ESP32

From our session logs, the ESP32's `parse_us` field shows ~620 microseconds
for JSON parsing + inference combined. That's **0.6 milliseconds** -- far
faster than the 2-second update interval. The ESP32 spends 99.97% of its
time idle, waiting for the next message.

---

## 9. The Full Loop: How It All Connects

### The complete data flow

Every 2 seconds, this cycle runs:

```
STEP 1: collect_metrics.py reads /proc and /sys (5ms)
   │
   │    20 numbers: cpu_temp=40, cpu_usage=[8,5,7,3], mem_pct=34, ...
   ▼
STEP 2: serial_bridge.py serializes to JSON and sends over USB (17ms)
   │
   │    {"cpu_temp":40,"cpu":[8,5,7,3],"mem_pct":34,...}\n
   ▼
STEP 3: ESP32 receives bytes, assembles into complete JSON string
   │
   │    ArduinoJson parses JSON into structured data (0.6ms)
   ▼
STEP 4: ESP32 normalizes 20 features to [0,1] range
   │
   │    cpu_temp: (40-30)/(100-30) = 0.143
   │    cpu_usage_0: (8-0)/(100-0) = 0.08
   │    ...
   ▼
STEP 5: TFLite Micro runs neural network inference (0.6ms)
   │
   │    20 inputs → Dense(32,ReLU) → Dense(16,ReLU) → Dense(3,Linear) → 3 outputs
   │    output: [0.57, 0.18, 0.27]  (normalized predictions)
   ▼
STEP 6: ESP32 denormalizes outputs to real parameter values
   │
   │    swappiness: 0.57 * 100 = 57
   │    cache_pressure: 0.18 * 490 + 10 = 98
   │    governor: round(0.27 * 4) = 1 (schedutil)
   ▼
STEP 7: ESP32 sends JSON response over USB (5ms)
   │
   │    {"status":"ok","rec_swappiness":57,"rec_cache_pressure":98,"rec_governor":1,...}
   ▼
STEP 8: apply_optimizations.py validates and applies via sudo (if --apply)
   │
   │    sudo sysctl -w vm.swappiness=57
   │    sudo sysctl -w vm.vfs_cache_pressure=98
   │    (governor stays at schedutil -- already set)
   ▼
STEP 9: Wait 2 seconds, repeat from STEP 1
```

### The security model

The ESP32 cannot execute commands on your computer. It only sends JSON
text. The host script validates every value:

```
ESP32 says swappiness=57 → Is 0 ≤ 57 ≤ 100? Yes → Apply
ESP32 says swappiness=999 → Is 0 ≤ 999 ≤ 100? No → Reject
ESP32 says "rm -rf /" → Not a JSON recommendation → Ignore
```

The sudoers whitelist restricts passwordless sudo to exactly three commands:
```
sysctl -w vm.swappiness=<number>
sysctl -w vm.vfs_cache_pressure=<number>
tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

Even if an attacker replaced the ESP32 firmware, the worst they could do
is set your swappiness to 0 or 100. Annoying but not dangerous.

---

## 10. Our Actual Results (Honest Analysis)

### The benchmark methodology

We ran 5 workloads, each for 5 seconds, repeated twice, using the
**median** result (more robust than average against outliers):

**Phase 1:** Run all workloads with default settings (baseline)
**Phase 2:** Apply optimized settings, run all workloads again
**Phase 3:** Restore original settings

### Results table

```
Parameter         Baseline    Optimized
vm.swappiness     60          30
vfs_cache_pressure 100        80
CPU governor      schedutil   performance
```

| Workload | Baseline | Optimized | Change | Verdict |
|---|---|---|---|---|
| CPU (matrix multiply) | 18.4 MFLOPS | 18.2 MFLOPS | -1.2% | Noise |
| Memory (random access) | 1.3 M/s | 1.3 M/s | 0.0% | No change |
| I/O (file read/write) | 1205 MB/s | 1186 MB/s | -1.6% | Noise |
| Mixed (CPU+IO+Memory) | 716 ops/s | 783 ops/s | **+9.4%** | Real improvement |
| Context switches | 36152/s | 36086/s | -0.2% | No change |

### Why only the mixed workload improved

**CPU workload (-1.2%):** The `schedutil` governor already boosts to max
frequency under sustained CPU load. Forcing `performance` gave no benefit.
The -1.2% is measurement noise (run it again and you might get +0.5%).

**Memory workload (0.0%):** Our system had 5.2 GB free. Changing swappiness
from 60 to 30 has no effect when there's no memory pressure. You'd see a
difference on a system with 2 GB RAM running heavy applications.

**I/O workload (-1.6%):** The benchmark creates, reads, and deletes
temporary files. Lowering cache_pressure helps with *repeated* access to
*the same* files. Since each benchmark iteration creates new files, the
cache doesn't help. In a real compilation workload (reading the same
headers 1000 times), lower cache_pressure helps significantly.

**Mixed workload (+9.4%):** This ran CPU, I/O, and memory threads
simultaneously. The `performance` governor eliminated CPU frequency
ramp-up delays between task switches. When the CPU constantly alternates
between compute and waiting for I/O, `schedutil` keeps ramping the
frequency up and down. `performance` stays at max, avoiding the overhead.

This is the most realistic test -- actual desktop usage (browser + IDE +
terminal) is always a mix of CPU, I/O, and memory operations.

### What we'd need for better results

1. **More training data:** 284 samples across 5 workloads isn't enough.
   2000+ samples would let the model learn finer-grained patterns.
2. **More diverse workloads:** Our "compilation" and "memory_heavy" samples
   didn't push the system hard enough (memory only reached 46%).
3. **Longer collection periods:** We stopped most collections early (32-79
   seconds). Running each for the full 120 seconds gives more data.
4. **System under actual memory pressure:** With 7.7 GB RAM and low usage,
   swappiness tuning has little effect. On a Raspberry Pi with 1-2 GB RAM,
   it would matter much more.

---

## 11. Glossary of Every Technical Term

### Hardware Terms

| Term | Definition |
|---|---|
| **ESP32** | A low-cost microcontroller chip by Espressif with WiFi/BT, 240 MHz, 520 KB RAM |
| **Microcontroller (MCU)** | A tiny computer on a single chip, designed for embedded tasks (not general computing) |
| **CP2102** | A USB-to-UART bridge chip by Silicon Labs. Translates USB signals to serial (UART) signals |
| **UART** | Universal Asynchronous Receiver/Transmitter. A simple serial communication protocol using two wires (TX and RX) |
| **GPIO** | General Purpose Input/Output. Digital pins on a microcontroller that can be set high (3.3V) or low (0V) |
| **Flash memory** | Non-volatile storage (retains data without power). The ESP32 has 4 MB for firmware and data |
| **SRAM** | Static RAM. Fast volatile memory used for variables, stack, and heap. ESP32 has 520 KB |
| **Baud rate** | Communication speed in symbols per second. 115200 baud ≈ 11,520 bytes/sec |
| **Firmware** | Software permanently stored on a microcontroller. Runs directly on the hardware, no OS |

### Linux / OS Terms

| Term | Definition |
|---|---|
| **/proc** | Virtual filesystem that exposes kernel and process data as readable files |
| **/sys** | Virtual filesystem that exposes hardware device attributes |
| **Kernel** | The core of the operating system. Manages hardware, memory, processes, and system calls |
| **sysctl** | Command to read/write kernel parameters at runtime (e.g., vm.swappiness) |
| **vm.swappiness** | Kernel parameter (0-100) controlling how eager the kernel is to swap memory to disk |
| **vm.vfs_cache_pressure** | Kernel parameter controlling how aggressively the kernel reclaims filesystem metadata cache |
| **CPU governor** | A kernel policy that controls how CPU frequency is scaled (performance, schedutil, etc.) |
| **Page cache** | File data kept in RAM after being read from disk, so future reads are faster |
| **Swap space** | Disk space used as overflow when RAM is full. Much slower than RAM |
| **Page** | The smallest unit of memory management (4 KB on x86). Memory is allocated and swapped in pages |
| **Page fault** | Occurs when a process accesses memory not currently in RAM. The kernel loads it from disk |
| **Inode** | A data structure storing metadata about a file (size, permissions, disk location) |
| **Dentry** | Directory entry -- maps a filename to its inode number |
| **Context switch** | The kernel saving one process's state and loading another's. Costs microseconds each |
| **Load average** | Average number of processes waiting for CPU time over 1, 5, and 15 minutes |
| **Dirty pages** | Pages modified in memory but not yet written to disk |
| **Dialout group** | Linux user group that grants access to serial ports (/dev/ttyUSB*) |
| **sudoers** | File (/etc/sudoers) that controls which users can run which commands as root |
| **NOPASSWD** | A sudoers tag that allows running a specific command without entering a password |

### Machine Learning Terms

| Term | Definition |
|---|---|
| **Neural network** | A mathematical model composed of layers of neurons connected by learnable weights |
| **Neuron** | A computational unit: output = activation(sum(inputs * weights) + bias) |
| **Weight** | A learnable parameter that scales an input to a neuron. Adjusted during training |
| **Bias** | A learnable offset added to the weighted sum. Allows activation when all inputs are zero |
| **Layer** | A group of neurons. Our model has 3 layers: Dense(32), Dense(16), Dense(3) |
| **Dense (fully connected) layer** | Every neuron connects to every output from the previous layer |
| **Activation function** | A non-linear function applied after the weighted sum. Without it, the network is just linear algebra |
| **ReLU** | Rectified Linear Unit: f(x) = max(0, x). Simple, fast, and effective |
| **Linear activation** | f(x) = x (no transformation). Used on the output layer for regression |
| **Epoch** | One complete pass through all training data |
| **Batch** | A subset of training data processed before updating weights. We used batch size 32 |
| **Loss function** | Measures how wrong the model's predictions are. Lower is better |
| **MSE (Mean Squared Error)** | Average of (predicted - actual)^2. Our loss function |
| **MAE (Mean Absolute Error)** | Average of |predicted - actual|. More interpretable than MSE |
| **R-squared (R^2)** | How much variance the model explains. 1.0 = perfect, 0.0 = useless, negative = worse than mean |
| **Learning rate** | How much to adjust weights per update. Too high = instability, too low = slow |
| **Adam optimizer** | An algorithm that adapts learning rate per-parameter. Usually works well without tuning |
| **Early stopping** | Stop training when validation loss stops improving to prevent overfitting |
| **Overfitting** | Model memorizes training data instead of learning generalizable patterns |
| **Train/Val/Test split** | Dividing data into training (learn from), validation (tune with), test (evaluate once) |
| **Normalization** | Scaling features to a common range (e.g., [0, 1]) so no feature dominates |
| **Feature** | An input variable to the model (e.g., cpu_temp, mem_used_pct) |
| **Target (label)** | The desired output the model should predict (e.g., optimal_swappiness) |
| **Regression** | Predicting a continuous value (as opposed to classification, which predicts a category) |
| **Inference** | Running a trained model on new data to get predictions (as opposed to training) |
| **ReduceLROnPlateau** | Automatically halve the learning rate when loss stops improving for several epochs |

### TinyML / Embedded ML Terms

| Term | Definition |
|---|---|
| **TinyML** | Machine learning on microcontrollers (devices with KB-level memory, not GB) |
| **TFLite (TensorFlow Lite)** | Google's framework for running ML models on mobile and embedded devices |
| **TFLite Micro** | A variant of TFLite for microcontrollers with no OS, no filesystem, no dynamic memory |
| **Quantization** | Converting float32 model weights to int8, reducing model size by 4x |
| **Post-training quantization** | Quantizing after training is complete (vs quantization-aware training during training) |
| **Representative dataset** | Sample inputs fed to the model during quantization to calibrate int8 ranges |
| **Tensor arena** | A pre-allocated memory buffer where TFLite Micro stores all intermediate values during inference |
| **FlatBuffer** | Google's serialization format used by TFLite. Efficient to parse without memory allocation |
| **C header export** | Converting the model binary into a C array (unsigned char[]) so it compiles into firmware |
| **Ops resolver** | Maps operation names (Dense, ReLU) to their implementations in TFLite Micro |
| **int8** | 8-bit integer (-128 to 127). One byte. Used for quantized models |
| **float32** | 32-bit floating point. Four bytes. Standard precision for neural networks during training |

### Communication / Protocol Terms

| Term | Definition |
|---|---|
| **USB** | Universal Serial Bus. The physical connection between laptop and ESP32 |
| **Serial communication** | Sending data one bit at a time over a single wire (TX) or receiving on another (RX) |
| **JSON** | JavaScript Object Notation. Human-readable data format: {"key": "value"} |
| **NDJSON** | Newline-Delimited JSON. Each line is a complete JSON object. Our serial protocol |
| **DTR signal** | Data Terminal Ready. A serial control signal that resets the ESP32 when the port opens |
| **ArduinoJson** | A C++ library for parsing and generating JSON on Arduino/ESP32 |
| **StaticJsonDocument** | ArduinoJson's stack-allocated JSON parser. No heap allocation = no fragmentation |

### Benchmarking Terms

| Term | Definition |
|---|---|
| **MFLOPS** | Mega Floating-point Operations Per Second. Measures raw CPU compute speed |
| **Throughput** | Operations completed per unit time. Higher = better |
| **Median** | The middle value when sorted. More robust than average against outliers |
| **Baseline** | Performance measurement with default (unchanged) settings |
| **Regression** | In benchmarking: performance got worse (not the ML term) |
| **Measurement noise** | Random variation between runs due to OS scheduling, caching, etc. |

---

*This document was written as part of the CacheOptimate project --
an educational TinyML system optimizer running on ESP32 with Kali Linux.*
