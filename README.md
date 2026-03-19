# VoicePalm — Data Collection Firmware

## Overview

This firmware runs on a **SparkFun ESP32-S3 Thing Plus** and collects raw sensor
data from a sign language data-collection glove. It reads five flex sensors (one
per finger) and a 6-axis IMU (accelerometer + gyroscope), cleans and processes
the signals in real time, and writes labelled CSV rows to a microSD card at
**50 frames per second**. The resulting CSV file is the input to the
machine learning pipeline (transformer model).

---

## Hardware

| Component | Part | Connection |
|---|---|---|
| Microcontroller | SparkFun ESP32-S3 Thing Plus | — |
| Flex sensors (×5) | Generic resistive flex sensor | GPIO 14, 15, 16, 17, 18 |
| IMU | SparkFun ICM-20948 9DoF (Qwiic) | SDA=IO8, SCL=IO9 (Qwiic connector) |
| Storage | microSD card | SDIO 4-bit, hardwired on board |
| Power switch | SS12D06 toggle switch | EN pin ↔ GND (hardware power cut) |

The toggle switch is wired directly to the ESP32-S3's **EN (Enable)** pin and
GND. When the switch opens the circuit, EN goes LOW and the chip powers down at
the silicon level — no firmware involvement needed.

---

## What the CSV looks like

Each row written to the SD card has 23 columns:

```
gesture_id, seq, t_ms,
c0, c1, c2, c3, c4,
r0, r1, r2, r3, r4,
ax, ay, az,
gx, gy, gz,
roll, pitch, yaw,
status
```

| Column | Meaning | Units |
|---|---|---|
| `gesture_id` | Increments each time Enter is pressed | integer |
| `seq` | Monotonic frame counter since boot | integer |
| `t_ms` | Timestamp of this frame | milliseconds |
| `c0–c4` | Normalized finger curl, thumb→pinky | 0.0 (open) – 1.0 (fist) |
| `r0–r4` | Curl velocity per finger, deadbanded | curl/sec |
| `ax, ay, az` | Raw accelerometer | g (1g ≈ 9.81 m/s²) |
| `gx, gy, gz` | Raw gyroscope | degrees/second |
| `roll, pitch, yaw` | Fused hand orientation (Madgwick) | radians |
| `status` | Bitmask — see below | uint16 |

**Status bitmask layout:**
```
bits  0–4  : saturation fault per flex sensor (1 = bad hardware read)
bits  5–9  : stasis flag per flex sensor      (1 = no motion for 2s)
bit   10   : IMU data-not-ready this frame    (1 = missed IMU read)
bits 11–15 : reserved
```
Rows with any status bit set should be treated with caution in pre-processing —
they can be down-weighted or dropped before feeding the transformer.

---

## Why the magnetometer is disabled

The ICM-20948 is a 9DoF sensor (accel + gyro + magnetometer). The magnetometer
measures absolute heading relative to magnetic north. For sign language
recognition this is useless — signs are defined relative to the body, not to
north. More importantly, the magnetometer is the most noise-prone axis on the
chip, sensitive to interference from the ESP32's WiFi radio, USB cables, and any
metal in the glove frame. Disabling it gives cleaner data and removes the need
for compass calibration. We run a **6DOF** Madgwick filter (accel + gyro only).

---

## Signal processing pipeline — flex sensors

Raw flex sensor readings are noisy for three reasons: ADC quantization noise,
occasional single-sample spikes, and slow baseline drift. The pipeline applies
three successive filters before a value ever reaches the CSV:

```
Raw ADC read (×12 averaged)
      │
      ▼
Saturation fault check
      │  (if saturated for 25+ frames → freeze at last good EMA)
      ▼
Median-of-3 filter  ← rejects single-sample spikes
      │
      ▼
Exponential Moving Average (α=0.20)  ← smooths frame-to-frame noise
      │
      ▼
Normalize to [0.0, 1.0] using calibration anchors
      │
      ▼
Differentiate → curl velocity → deadband (±0.10 curl/sec)
      │
      ▼
CSV columns c0–c4 and r0–r4
```

### Step 1 — Oversampling (×12)
Each ADC read is actually 12 reads averaged together. The ESP32's 12-bit ADC
has significant quantization noise (each step = 0.8mV on a 3.3V rail). Averaging
12 reads reduces the RMS noise by a factor of √12 ≈ 3.5×, effectively giving us
about 13.7 bits of useful resolution without needing a better ADC.

### Step 2 — Saturation fault detection
A saturated sensor (stuck at 0 or 4095 ADC counts) would corrupt the EMA and
make it look like the finger is at a fixed extreme position. If a sensor stays
saturated for 25 consecutive frames (0.5 seconds), it's declared faulty. On a
fault, the raw value is replaced with the last known good EMA value so the filter
state stays stable. The status bitmask records this so downstream code can
discard affected frames.

### Step 3 — Median-of-3 filter
A ring buffer of the last 3 raw samples is kept per sensor. The median of those
3 values is taken before the EMA sees anything. This completely eliminates
single-frame spikes (e.g. from vibration or electrical interference) without
adding any lag to the signal — the median of 3 values has zero lag for sustained
signals and perfect rejection of isolated outliers.

### Step 4 — Exponential Moving Average (EMA)
`ema = 0.20 × new_sample + 0.80 × previous_ema`

The EMA smooths out residual noise after the median filter. α=0.20 means each
new reading contributes 20% and the history contributes 80%. This gives a time
constant of about 4 frames (80ms at 50Hz) — enough smoothing for slow sensor
noise but fast enough to follow a finger curling in ~200ms.

### Step 5 — Normalization using calibration anchors
Raw ADC values mean nothing in isolation — they depend on the flex sensor's
individual resistance curve, the voltage divider ratio, and how the sensor is
mounted. Calibration captures the sensor's reading for a flat open hand (10th
percentile of 100 frames) and a fully closed fist (90th percentile of 100
frames). We use percentiles instead of min/max because min/max are fragile to a
single outlier frame during calibration. The raw reading is then linearly mapped:
`curl = (raw - open_anchor) / (fist_anchor - open_anchor)`, clamped to [0, 1].

If a sensor reads in reverse (some flex sensors decrease resistance when bent),
the anchors are automatically swapped.

### Step 6 — Velocity (curl rate) + deadband
`rate = (curl_this_frame - curl_last_frame) / dt`

The derivative of curl gives the speed of finger movement. This captures
gesture dynamics that static curl cannot — for example, the difference between
slowly closing your hand (small rate) and flicking it shut (large rate). Without
velocity, static poses and dynamic gestures with the same endpoint would be
indistinguishable.

A deadband of ±0.10 curl/sec zeros out low-level noise in the rate signal.
Any rate whose absolute value is below 0.10 is set to exactly 0.0. This prevents
the transformer from seeing random noise as meaningful motion when the hand is
held still.

---

## Signal processing pipeline — IMU

```
ICM-20948 (accel + gyro, mag disabled)
      │
      ▼
DLPF at 23 Hz bandwidth
      │
      ▼
Madgwick 6DOF filter → quaternion → Euler angles (roll, pitch, yaw)
      │
      ▼
CSV columns ax, ay, az, gx, gy, gz, roll, pitch, yaw
```

### Digital Low-Pass Filter (DLPF) at 23 Hz
The ICM-20948 has a hardware low-pass filter that can be set on the chip itself,
before the data ever reaches the ESP32. We set it to 23 Hz bandwidth. At 50 Hz
sampling (Nyquist = 25 Hz), this removes all signal content above 23 Hz that
would alias back into the data. Hand gestures contain no meaningful signal above
~10 Hz, so this filter only removes noise.

### Madgwick 6DOF orientation filter
A quaternion is a 4-number representation of 3D rotation that avoids
"gimbal lock" (a singularity that occurs with Euler angles when pitch hits ±90°).
The Madgwick algorithm fuses accelerometer and gyroscope data to produce a stable
orientation estimate:

- The **gyroscope** integrates angular velocity into rotation. It's accurate for
  fast motion but drifts over time (gyro bias accumulates into angle error).
- The **accelerometer** measures gravity direction, giving an absolute reference
  for roll and pitch. It's noisy during fast motion but correct on average.
- Madgwick's algorithm uses **gradient descent** to find how much to correct the
  gyro integration toward the accelerometer's gravity reference each frame.
  `BETA = 0.1` controls this — higher values correct faster but are noisier.

The quaternion is renormalized every frame (divided by its magnitude) to prevent
floating-point drift from corrupting the rotation representation.

### Euler angle conversion
After Madgwick, we convert the quaternion to three angles:
- **Roll** — rotation about the arm's long axis (palm rotating face-up/face-down)
- **Pitch** — rotation about the knuckle axis (wrist bending up/down)
- **Yaw** — rotation about the vertical axis (wrist turning left/right)

The `asinf()` call for pitch is clamped to [-1.0, 1.0] before the inverse sine.
Floating-point rounding can push the input slightly outside this range even when
the quaternion is mathematically normalized, and `asinf()` returns NaN (Not a
Number) for inputs outside [-1, 1]. NaN in the CSV would silently corrupt any
downstream computation.

### IMU miss handling
If `imu.dataReady()` returns false on a given frame (the chip hasn't produced a
new sample yet), the last valid sample is reused for Madgwick (so orientation
stays smooth) and bit 10 of the status mask is set. The CSV row holds the last
known accel/gyro values rather than zeros — zeros would be actively misleading
to the transformer, appearing to indicate "perfectly still" when actually it means
"no data". The status bit lets pre-processing detect and handle this case.

---

## Countdown and gesture labelling

Between gestures, a 10-second countdown runs. During the countdown:
- The sensor loop keeps running at full 50 Hz
- Madgwick keeps updating — orientation stays converged and ready
- No rows are written to SD — no transition-state frames contaminate the dataset

When the countdown finishes, recording begins and every frame gets the current
`gesture_id`. Pressing Enter in the Serial monitor:
1. Stops recording the current gesture
2. Flushes the SD buffer immediately (clean boundary in the file)
3. Increments `gesture_id`
4. Starts a new 10-second countdown

Early Enter presses during a countdown are silently ignored — a mis-press cannot
skip the preparation window.

---

## SD card write strategy

Writing to an SD card on every single frame would introduce variable latency
(SD writes take 1–10ms each) that would disrupt the 50 Hz timing. Instead:

1. Each frame's row is formatted into `char row[256]` in RAM
2. It's appended to `sdBuf` (a 5120-byte RAM buffer)
3. Every 20 frames (~0.4 seconds), the whole buffer is written to the SD card in
   one operation and `csvFile.flush()` is called to commit it to the filesystem

`flush()` is also called immediately whenever a gesture boundary occurs (Enter
pressed) so the previous gesture's data is safely on disk before the next one
starts. If power is lost mid-session, at most 0.4 seconds of the current gesture
is lost — everything before the last flush is intact.

Filenames are generated from a persistent boot counter stored in the ESP32's NVS
(Non-Volatile Storage — a small key-value store in flash memory). Each power-on
reads the counter, increments it, saves it, and names the file `/glove_00001.csv`,
`/glove_00002.csv`, etc. This survives resets and rapid restarts without ever
colliding.

---

## Line-by-line explanation

### Includes (lines 1–8)

```cpp
#include <Arduino.h>
```
The Arduino framework header. Provides `setup()`, `loop()`, `Serial`, `delay()`,
`micros()`, `millis()`, `analogRead()`, and all other standard Arduino functions.

```cpp
#include <algorithm>
```
The C++ standard library `<algorithm>` header. Used for `std::sort()` inside the
`percentile()` function during calibration.

```cpp
#include <math.h>
```
The C math library. Provides `sqrtf()`, `fabsf()`, `atan2f()`, `asinf()`,
`cosf()`, `sinf()`, `floorf()`, `ceilf()` — all used in signal processing and
the Madgwick filter.

```cpp
#include <Wire.h>
```
Arduino's I2C library. The IMU communicates over I2C (two wires: SDA for data,
SCL for clock).

```cpp
#include "ICM_20948.h"
```
SparkFun's official driver for the ICM-20948 IMU. Handles all the low-level
register reads and writes over I2C so we don't have to implement them ourselves.
Install via Arduino Library Manager: search "ICM-20948 SparkFun".

```cpp
#include "FS.h"
#include "SD_MMC.h"
```
ESP32 filesystem and SD/MMC libraries. `FS.h` defines the `File` type.
`SD_MMC` uses the ESP32-S3's SDIO hardware interface (faster than SPI).

```cpp
#include <Preferences.h>
```
Arduino ESP32 library for NVS (Non-Volatile Storage). Lets us read and write
small values (like the boot counter) that survive power cycles.

---

### Configuration constants (lines 12–61)

```cpp
static constexpr int N = 5;
```
Number of flex sensors. `constexpr` means the value is resolved at compile time —
the compiler substitutes 5 everywhere `N` appears, generating no runtime cost.
`static` at file scope means the variable is not visible outside this translation
unit (good practice for globals — limits accidental access from other files).

```cpp
static constexpr int flexPins[N] = {14, 15, 16, 17, 18};
```
GPIO pin numbers for each flex sensor, thumb first. These are analog-capable pins
on the SparkFun ESP32-S3 Thing Plus. If you rewire a sensor, change its number
here — nowhere else.

```cpp
static constexpr int I2C_SDA = 8;
static constexpr int I2C_SCL = 9;
```
The Qwiic connector on the SparkFun ESP32-S3 Thing Plus is hardwired to IO8
(SDA) and IO9 (SCL). These constants are documentation as much as configuration
— the values are set by the board's schematic and cannot be changed without
hardware modification.

```cpp
static constexpr int SD_CLK = 38;
static constexpr int SD_CMD = 34;
static constexpr int SD_D0  = 39;
static constexpr int SD_D1  = 40;
static constexpr int SD_D2  = 47;
static constexpr int SD_D3  = 33;
```
SDIO 4-bit interface pins for the onboard microSD slot. Also hardwired by the
board schematic. SDIO 4-bit is significantly faster than SPI (the alternative SD
interface) — the SparkFun board was specifically routed this way for higher
read/write throughput.

```cpp
static constexpr uint32_t PERIOD_US = 20000;
```
One frame period in microseconds. 20,000 µs = 20 ms = 50 Hz. We use microseconds
rather than milliseconds because `micros()` is our timing source — it has 1 µs
resolution versus `millis()`'s 1 ms resolution, which matters when scheduling
precise 50 Hz frames.

```cpp
static constexpr int OVERSAMPLES = 12;
```
How many ADC reads are averaged per sensor per frame. 12 was chosen because it
gives a good noise reduction (√12 ≈ 3.5×) while fitting comfortably within the
20ms frame budget. Reading all 5 sensors × 12 samples = 60 ADC reads per frame.

```cpp
static constexpr int CAL_FRAMES = 100;
```
How many frames to capture during each calibration pose (open hand and fist).
At 50 Hz, 100 frames = 2 seconds. This gives enough samples for robust percentile
calculation.

```cpp
static constexpr int PERCENTILE_BUF_SIZE = CAL_FRAMES;
```
The size of the stack-allocated temporary array inside `percentile()`. Deliberately
separated from `CAL_FRAMES` so if you ever increase calibration duration without
increasing buffer size (or vice versa), the compiler catches the mismatch rather
than silently overflowing the stack.

```cpp
static constexpr float ALPHA = 0.20f;
```
EMA coefficient. Controls the smoothing/responsiveness trade-off. 0.20 means
"weight the new reading 20% and history 80%". Larger values = faster response but
noisier output. Smaller values = smoother but slower to follow real movement.

```cpp
static constexpr float DEAD_EPS_RATE = 0.10f;
```
Velocity deadband threshold in curl/sec. Any rate whose absolute value is below
0.10 is zeroed out. Without this, thermal drift and ADC noise in the flex sensors
produce tiny non-zero rates even when the hand is completely still, which the
transformer would incorrectly interpret as motion.

```cpp
static constexpr int SAT_LOW  = 5;
static constexpr int SAT_HIGH = 4090;
```
ADC saturation thresholds. The ESP32's ADC is 12-bit (range 0–4095). Values at
or below 5 indicate the input voltage has collapsed to near-zero (sensor
disconnected or short circuit). Values at or above 4090 indicate the input is
rail-high (sensor open circuit or voltage too high). Both represent hardware
faults, not valid sensor readings.

```cpp
static constexpr int SAT_LIMIT = 25;
```
How many consecutive saturated frames before a fault is declared. At 50 Hz, 25
frames = 0.5 seconds. A single saturated frame can happen transiently (e.g. a
movement extreme), so we require persistence before flagging it as a real fault.

```cpp
static constexpr float MIN_CAL_SPAN = 100.0f;
```
Minimum ADC range between the open-hand and fist calibration anchors. If a
sensor only moves 100 ADC counts between fully open and fully closed (out of
4095), it doesn't have enough range to produce meaningful normalized values —
curl changes of 0.01 would be at the noise floor. A sensor failing this check
usually means it's mounted wrong or partially damaged.

```cpp
static constexpr int STASIS_LIMIT = 100;
```
Consecutive near-motionless frames before stasis is flagged. At 50 Hz, 100
frames = 2 seconds. Stasis is NOT a hard fault — it's normal when the hand is
held still in a pose. It's a warning flag for a possibly disconnected sensor
(which would also show no motion). The transformer can use this bit to identify
held poses versus transition frames.

```cpp
static constexpr float STASIS_EPS = 1e-3f;
```
Per-frame curl change threshold for stasis detection. If `|curl_now - curl_prev|
< 0.001`, the frame counts as motionless. 0.001 in normalized [0,1] space
corresponds to about 4 ADC counts of movement — well below any intentional finger
motion.

```cpp
static constexpr float DT_MAX_S = 0.10f;
```
Maximum plausible time between frames in seconds. If the measured `dt` exceeds
this (100ms = 5× the expected 20ms), it means either `micros()` wrapped around
(it resets to 0 every ~71 minutes) or there was an unusually long Serial stall.
In either case, using the real dt would produce a nonsense velocity spike for that
frame. We fall back to the nominal 20ms instead.

```cpp
static constexpr float MADGWICK_BETA = 0.1f;
```
The Madgwick filter's gain parameter. Controls how aggressively the accelerometer
measurement corrects the gyroscope's orientation estimate each frame. Higher =
faster correction but more sensitivity to acceleration noise during movement.
Lower = smoother but slower to recover from drift. 0.1 is well-established for
hand-worn IMUs at 50 Hz.

```cpp
static constexpr uint32_t COUNTDOWN_MS = 10000;
```
Duration of the countdown between gestures in milliseconds. 10,000ms = 10
seconds. Change this single constant to adjust all countdown behaviour.

```cpp
static constexpr int ROW_BUF_SIZE = 256;
```
Size in bytes of both the per-frame CSV row buffer (`char row[ROW_BUF_SIZE]`) and
the divisor used for `SD_BUF_SIZE`. Current worst-case row is ~190 bytes (10 +
10 + 10 + 5×7 + 5×8 + 3×8 + 3×7 + 3×8 + 5 bytes for fields + commas + newline).
256 gives 66 bytes of headroom for future columns.

```cpp
static constexpr int SD_FLUSH_FRAMES = 20;
static constexpr int SD_BUF_SIZE     = SD_FLUSH_FRAMES * ROW_BUF_SIZE;
```
We batch 20 frames (0.4 seconds at 50 Hz) before writing to SD. `SD_BUF_SIZE`
(5120 bytes) is the RAM buffer that holds them. The `* ROW_BUF_SIZE` coupling
means if you increase `ROW_BUF_SIZE`, `SD_BUF_SIZE` automatically grows too —
you never accidentally overflow the buffer by adding columns.

```cpp
static constexpr uint16_t STATUS_IMU_MISS = (1u << 10);
```
Bitmask constant for bit 10 of the status field. `1u << 10` = binary
`0000010000000000` = decimal 1024. Using a named constant instead of the magic
number 1024 makes the code self-documenting and prevents errors if the bit
position ever changes.

---

### SD state variables (lines 65–69)

```cpp
static File csvFile;
```
The open file handle on the SD card. `File` is a type from `FS.h`. All writes go
through this handle.

```cpp
static char sdBuf[SD_BUF_SIZE];
static int  sdBufLen = 0;
```
The RAM write buffer and how many bytes are currently in it. Instead of writing
to SD on every frame (which would be slow and jittery), rows accumulate here and
are flushed in batches.

```cpp
static int framesSinceFlushed = 0;
```
Counter that triggers a flush every `SD_FLUSH_FRAMES` frames.

```cpp
static bool sdReady = false;
```
Guard flag. `sdWrite()` checks this before doing anything — if SD initialization
failed, all write calls silently return rather than crashing.

---

### Gesture / countdown state (lines 73–76)

```cpp
static uint32_t gestureId = 0;
```
The current gesture label written into every CSV row. Starts at 0 and increments
each time the user presses Enter. Using an integer lets the ML pipeline do
`df.groupby('gesture_id')` directly in pandas.

```cpp
static bool inCountdown = true;
```
Whether we're currently in the pre-gesture countdown. Starts `true` so the very
first countdown after boot runs automatically before any recording begins.

```cpp
static uint32_t countdownStart = 0;
```
`millis()` timestamp when the current countdown started. We compute elapsed time
each loop as `millis() - countdownStart` rather than decrementing a counter, so
it's immune to any timing jitter in how often `loop()` runs.

```cpp
static int lastSecPrinted = -1;
```
Tracks which second was last printed to Serial so we print exactly once per
second, not once per loop() call (which runs thousands of times per second).
Initialized to -1 so the first second (10) is always printed.

---

### IMU state (lines 80–88)

```cpp
static ICM_20948_I2C imu;
```
The IMU driver object. `_I2C` specifies we're using I2C communication (as opposed
to SPI, which the chip also supports).

```cpp
static float q0 = 1.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
```
The Madgwick filter's current orientation as a quaternion. (q0, q1, q2, q3) is
the (w, x, y, z) representation. Initialized to (1, 0, 0, 0) which represents
zero rotation — the "identity" quaternion, meaning the sensor frame aligns with
the world frame. This is overwritten during setup with a gravity-aligned seed.

```cpp
static float lastAx = 0.0f, lastAy = 0.0f, lastAz = 1.0f;
static float lastGx = 0.0f, lastGy = 0.0f, lastGz = 0.0f;
```
The most recently received valid IMU sample, in physical units (g and rad/s). If
`imu.dataReady()` returns false on a frame, these values are reused instead of
zeroing the IMU columns. `lastAz` is seeded at 1.0g (one gravity unit pointing
down) so that the very first call to `madgwickUpdate()` — which may happen before
the first real IMU read — receives a physically sensible gravity vector rather
than a zero vector (which would produce division-by-zero in the normalisation
step).

---

### Flex sensor state (lines 92–105)

```cpp
static float emaVals[N]  = {0.0f};
```
The EMA filter's current output for each sensor, in raw ADC units. Initialized to
0 but overwritten during the filter seeding step in `setup()`.

```cpp
static float prevCurl[N] = {0.0f};
```
The normalized curl value from the previous frame, used to compute velocity as
`(curl_now - curl_prev) / dt`. Also used by `channelInStasis()`.

```cpp
static float openVals[N] = {0.0f};
static float fistVals[N] = {0.0f};
```
The calibration anchors. `openVals[i]` is the 10th percentile of 100 frames
captured with an open flat hand. `fistVals[i]` is the 90th percentile of 100
frames captured with a closed fist. All normalization is relative to these.

```cpp
static int satCount[N]    = {0};
static int stasisCount[N] = {0};
```
Per-sensor counters for how many consecutive frames each sensor has been
saturated or motionless. When satCount hits `SAT_LIMIT` or stasisCount hits
`STASIS_LIMIT`, the corresponding status bit is set.

```cpp
static float histVals[N][3] = {{0.0f}};
static int   histIdx[N]     = {0};
```
The 3-sample ring buffer for the median filter, and the current write position
in that buffer for each sensor. Each sensor has its own index so the buffers are
completely independent — safe if the sensors are ever read in separate loops.

```cpp
static uint32_t nextTick = 0;
```
The `micros()` timestamp when the next frame should fire. After each frame,
`PERIOD_US` (20,000 µs) is added to schedule the next one. This is the correct
way to maintain a fixed sample rate — adding to the target timestamp rather than
sleeping for a fixed duration avoids accumulating drift.

```cpp
static uint32_t lastTime = 0;
```
The `micros()` timestamp of the previous frame. Used to compute `dt` (the actual
time elapsed between frames), which is used as the Madgwick integration step and
the velocity denominator. We measure the real elapsed time rather than assuming
exactly 20ms in case frames occasionally run slightly late.

```cpp
static uint32_t frameSeq = 0;
```
Monotonically increasing frame counter. Unlike `t_ms`, gaps in `frameSeq` in the
CSV immediately reveal dropped frames during post-processing — if you see seq jump
from 500 to 502, frame 501 was missed. With only timestamps you'd have to
calculate expected deltas, which is more error-prone.

---

### `makeFilename()` (lines 112–122)

```cpp
Preferences prefs;
prefs.begin("glove", false);
```
Opens the "glove" namespace in NVS. `false` means read-write mode. NVS is a
key-value store in ESP32's flash memory that persists across power cycles —
like a tiny permanent dictionary.

```cpp
uint32_t boot = prefs.getUInt("boot_count", 0) + 1;
prefs.putUInt("boot_count", boot);
prefs.end();
```
Reads the stored boot count (defaulting to 0 if never written), increments it,
saves it back, and closes the namespace. The next call will read the incremented
value. This is atomic enough for our purpose — even if power is lost mid-write,
the worst case is the counter doesn't increment and we get a duplicate filename
on the next boot, which is far better than always producing `glove_00000.csv`.

```cpp
snprintf(buf, sizeof(buf), "/glove_%05lu.csv", (unsigned long)boot);
```
Formats the filename with zero-padded 5-digit boot number. `%05lu` means
"unsigned long, minimum 5 digits, zero-padded". The `/` prefix is required by
the SD_MMC filesystem — it's the mount point root.

---

### `initSD()` (lines 124–141)

```cpp
SD_MMC.setPins(SD_CLK, SD_CMD, SD_D0, SD_D1, SD_D2, SD_D3);
```
Tells the SD_MMC library which GPIO pins to use for the SDIO interface. Must be
called before `begin()`.

```cpp
if (!SD_MMC.begin("/sdcard", false, false)) {
```
Mounts the SD card filesystem. First argument is the mount point. Second `false`
means 4-bit SDIO mode (faster than 1-bit). Third `false` means don't format if
mount fails — we want to know if there's a problem rather than silently wiping
the card.

```cpp
csvFile = SD_MMC.open(path.c_str(), FILE_WRITE);
```
Opens (and creates if necessary) the CSV file for writing. `FILE_WRITE` truncates
any existing file with the same name, but since filenames are unique per boot via
NVS, this only happens if NVS itself fails.

---

### `sdWrite()` (lines 147–168)

```cpp
if (!sdReady) return;
```
Guard: if SD initialization failed, all writes are silently discarded rather than
crashing.

```cpp
if (len >= SD_BUF_SIZE) {
```
Defensive guard for pathological case: a string larger than the entire buffer. In
normal operation with ROW_BUF_SIZE=256 and SD_BUF_SIZE=5120, a single row is
always smaller than the buffer. But if ROW_BUF_SIZE is ever raised without
updating SD_FLUSH_FRAMES accordingly, this branch catches the overflow rather
than silently corrupting `sdBuf` with a `memcpy` past its end.

```cpp
if (sdBufLen + len >= SD_BUF_SIZE) {
    csvFile.write(...sdBuf...);
    sdBufLen = 0;
}
memcpy(sdBuf + sdBufLen, str, len);
sdBufLen += len;
```
Normal path: if adding this string would overflow the buffer, flush the buffer
first, then copy the new string in. `memcpy` copies raw bytes — faster than
`strcpy` because it doesn't scan for a null terminator.

---

### `sdFlush()` (lines 170–175)

```cpp
csvFile.write(reinterpret_cast<const uint8_t *>(sdBuf), sdBufLen);
csvFile.flush();
sdBufLen = 0;
```
Writes all buffered bytes to the SD card, then calls `flush()` which commits the
filesystem's internal buffers to the physical card. Without `flush()`, data may
sit in the SD library's own buffers and be lost on power failure. After flushing,
the buffer length is reset to 0.

---

### `initIMU()` (lines 179–208)

```cpp
Wire.begin(I2C_SDA, I2C_SCL);
imu.begin(Wire, 0);
```
Starts the I2C bus on pins 8 and 9, then initializes the IMU at I2C address 0x68
(the `0` argument means AD0 pin is LOW, selecting address 0x68).

```cpp
imu.sleep(true);
imu.i2cMasterPassthrough(false);
imu.i2cMasterEnable(false);
imu.sleep(false);
imu.lowPower(false);
```
Sequence to disable the magnetometer. The ICM-20948 controls its built-in
magnetometer (AK09916) via an internal AUX I2C master. Disabling
`i2cMasterEnable` cuts this bus so the magnetometer is never powered or polled.
The chip must be put to sleep first for the configuration change to take effect,
then woken back up. `lowPower(false)` ensures the accel and gyro run at full
performance mode.

```cpp
fss.a = dA_04G;
fss.g = dG_500DPS;
imu.setFullScale(...);
```
Sets the measurement range. ±4g for the accelerometer covers brisk hand gestures
— a fast hand flick produces about 2–3g. Going to ±8g would waste resolution.
±500 degrees/second for the gyroscope covers fast wrist rotations — a rapid
pronation/supination is about 200–300°/s. Going lower would clip fast gestures.

```cpp
dlp.a = acc_d23bw_n34bw4;
dlp.g = gyr_d23bw9_n35bw9;
imu.setDLPFcfg(...);
imu.enableDLPF(...);
```
Enables the hardware Digital Low-Pass Filter at 23 Hz bandwidth on both axes.
"23bw" means 23 Hz -3dB bandwidth. The notation "n34bw4" means the Nyquist
frequency for this setting is 34.4 Hz. Enabling the DLPF must be done separately
from setting the configuration.

---

### `madgwickUpdate()` (lines 210–253)

```cpp
qDot0 = 0.5f * (-q1*gx - q2*gy - q3*gz);
qDot1 = 0.5f * ( q0*gx + q2*gz - q3*gy);
qDot2 = 0.5f * ( q0*gy - q1*gz + q3*gx);
qDot3 = 0.5f * ( q0*gz + q1*gy - q2*gx);
```
Rate of change of the quaternion purely from the gyroscope. This is the
quaternion kinematics equation: `dq/dt = 0.5 × q ⊗ ω`, where ω is the angular
velocity vector and ⊗ is quaternion multiplication. Without the accelerometer
correction below, integrating this alone would produce perfectly smooth but
gradually drifting orientation.

```cpp
float accMag = ax*ax + ay*ay + az*az;
if (accMag > 0.0f) {
```
Checks that the accelerometer reading is non-zero before using it. A zero vector
cannot be normalized (division by zero). This guard also means that during a
weightless free-fall instant (accMag ≈ 0), the correction is skipped, which is
the correct behaviour.

```cpp
recipNorm = 1.0f / sqrtf(accMag);
ax *= recipNorm; ay *= recipNorm; az *= recipNorm;
```
Normalizes the accelerometer vector to unit length (magnitude = 1). We only care
about the direction of gravity, not its magnitude. `1.0f / sqrtf(x)` is the
standard embedded pattern for fast normalization — multiplying is faster than
dividing on most processors.

```cpp
_2q0 = 2.0f*q0; ... _8q1 = 8.0f*q1; ...
q0q0 = q0*q0; ...
```
Pre-computes frequently used multiples and squares of quaternion components.
These values appear multiple times in the gradient equations below. Computing them
once and storing them avoids redundant multiplications on the ESP32's FPU.

```cpp
s0 = _4q0*q2q2 + _2q2*ax + _4q0*q1q1 - _2q1*ay;
s1 = _4q1*q3q3 - _2q3*ax + 4.0f*q0q0*q1 - _2q0*ay - _4q1 + _8q1*q1q1 + _8q1*q2q2 + _4q1*az;
s2 = _4q0*q0*q2 + _2q0*ax + _4q2*q3q3 - _2q3*ay - _4q2 + _8q2*q1q1 + _8q2*q2q2 + _4q2*az;
s3 = 4.0f*q1q1*q3 - _2q1*ax + 4.0f*q2q2*q3 - _2q2*ay;
```
The gradient of the objective function `f(q) = q ⊗ g_ref - a_measured`, where
`g_ref = [0, 0, 0, 1]` is the expected gravity direction in the world frame.
`s0..s3` is the direction in quaternion space that would reduce the error between
where the filter thinks gravity points and where the accelerometer says it points.
These equations come directly from the x-io Technologies reference implementation.
Note: `s1` uses `4.0f*q0q0*q1` (not `_4q1*q2q2`) — an error with that term was
previously corrected.

```cpp
recipNorm = 1.0f / sqrtf(s0*s0 + s1*s1 + s2*s2 + s3*s3);
s0 *= recipNorm; ...
```
Normalizes the gradient vector so that `BETA` represents a true step size in
quaternion space rather than a step size that scales with the error magnitude.

```cpp
qDot0 -= MADGWICK_BETA * s0; ...
```
Subtracts a fraction (BETA) of the gradient from the gyro-integrated rate of
change. This is gradient descent — we're nudging the quaternion toward the
configuration that would make the estimated gravity direction match the
accelerometer's gravity direction.

```cpp
q0 += qDot0 * dt; ...
recipNorm = 1.0f / sqrtf(q0*q0 + ...);
q0 *= recipNorm; ...
```
Euler integration: applies the rate of change over the time step `dt`. Then
renormalizes the quaternion to unit length. Floating-point operations accumulate
tiny errors over time that cause the quaternion's magnitude to drift away from 1.
Renormalizing every frame costs almost nothing but prevents the drift from ever
growing.

---

### `getEuler()` (lines 255–260)

```cpp
roll  = atan2f(2.0f*(q0*q1 + q2*q3), 1.0f - 2.0f*(q1*q1 + q2*q2));
pitch = asinf(fmaxf(-1.0f, fminf(1.0f, 2.0f*(q0*q2 - q3*q1))));
yaw   = atan2f(2.0f*(q0*q3 + q1*q2), 1.0f - 2.0f*(q2*q2 + q3*q3));
```
Converts the quaternion (q0, q1, q2, q3) = (w, x, y, z) to ZYX Euler angles
using the standard rotation matrix projection formulas. `atan2f(y, x)` is used
for roll and yaw because it correctly handles all four quadrants of the circle
(unlike `atanf(y/x)` which can't distinguish ±180°). The `fmaxf/fminf` clamp on
the `asinf` argument guards against floating-point rounding producing inputs
slightly outside [-1, 1], which would return NaN and silently corrupt the row.

---

### `readOversampled()` (lines 265–269)

```cpp
uint32_t sum = 0;
for (int k = 0; k < OVERSAMPLES; ++k) sum += analogRead(pin);
return static_cast<uint16_t>(sum / OVERSAMPLES);
```
Reads the ADC `OVERSAMPLES` times and returns the integer average. `uint32_t` for
`sum` prevents overflow — 12 reads × max 4095 = 49,140, which fits in uint32 but
not uint16. The result is cast back to uint16 since it's bounded to [0, 4095].

---

### `median3()` (lines 272–278)

```cpp
if (a > b) { float t = a; a = b; b = t; }
if (b > c) { float t = b; b = c; c = t; }
if (a > b) { float t = a; a = b; b = t; }
return b;
```
A 3-element sort network using 3 compare-and-swap operations. After these three
swaps, `a ≤ b ≤ c`, so `b` is the median. This is the minimum possible number of
comparisons to sort 3 elements. It's implemented with inline swaps rather than
calling `std::sort` for performance — this runs inside the per-sensor loop every
frame.

---

### `normalizeCurl()` (lines 281–290)

```cpp
float denom = fistVal - openVal;
if (fabsf(denom) < 1e-6f) return 0.0f;
float v = (raw - openVal) / denom;
if (v < 0.0f) return 0.0f;
if (v > 1.0f) return 1.0f;
return v;
```
Linear map from raw ADC space to [0, 1]. The division-by-near-zero guard (`<
1e-6f`) handles the case where calibration produced identical anchors (which
`calibrateOpenFist()` should have already rejected, but defensive coding here
costs nothing). The clamps at 0 and 1 handle readings that fall outside the
calibrated range — the hand position may occasionally exceed the calibration
extremes.

---

### `applyDeadband()` (lines 293–295)

```cpp
return (fabsf(x) < eps) ? 0.0f : x;
```
If the absolute value of `x` is below `eps`, return exactly 0. Otherwise return
`x` unchanged. The ternary operator compiles to a single conditional move on
modern processors — no branch penalty.

---

### `percentile()` (lines 298–310)

```cpp
if (n > PERCENTILE_BUF_SIZE) n = PERCENTILE_BUF_SIZE;
float tmp[PERCENTILE_BUF_SIZE];
for (int k = 0; k < n; ++k) tmp[k] = arr[k];
std::sort(tmp, tmp + n);
```
Copies the input array to a local stack buffer (so the original is never
modified) then sorts it. Only the first `n` elements are copied and sorted — if
`n < PERCENTILE_BUF_SIZE`, the extra elements in `tmp` are never initialized or
accessed, so there's no undefined behaviour.

```cpp
float idx  = p * (n - 1);
int   lo   = static_cast<int>(floorf(idx));
int   hi   = static_cast<int>(ceilf(idx));
float frac = idx - lo;
if (lo == hi) return tmp[lo];
return tmp[lo] * (1.0f - frac) + tmp[hi] * frac;
```
Linear interpolation between the two surrounding sorted values. For `p = 0.10`
and `n = 100`: `idx = 9.9`, `lo = 9`, `hi = 10`, `frac = 0.9`, result = 10% of
`tmp[9]` + 90% of `tmp[10]`. This gives a smooth percentile that's more accurate
than just taking `tmp[9]` or `tmp[10]` alone.

---

### `channelHealthy()` (lines 313–318)

```cpp
if (raw <= SAT_LOW || raw >= SAT_HIGH) satCount[i]++;
else                                   satCount[i] = 0;
return satCount[i] < SAT_LIMIT;
```
Increments the consecutive saturation counter if the reading is at either rail,
resets it otherwise. Returns `false` (unhealthy) only once the count has persisted
for `SAT_LIMIT` frames. Resetting to 0 on any non-saturated frame means transient
saturation (e.g. finger momentarily at extreme) doesn't accumulate toward a fault.

---

### `channelInStasis()` (lines 321–327)

```cpp
if (fabsf(curl - prevCurl[i]) < STASIS_EPS) stasisCount[i]++;
else                                         stasisCount[i] = 0;
return stasisCount[i] >= STASIS_LIMIT;
```
Same structure as `channelHealthy()` but for the opposite condition — no motion
rather than too much. Note it uses `prevCurl[i]` which is updated in the main
loop after this function is called, so it's comparing the current frame's curl to
the previous frame's curl.

---

### `buildStatusMask()` (lines 330–341)

```cpp
for (int i = 0; i < N; ++i) {
    if (satFault[i])   mask |= (1u << i);
    if (stasisFlag[i]) mask |= (1u << (i + 5));
}
if (imuMiss) mask |= STATUS_IMU_MISS;
```
Packs 11 boolean flags into a single 16-bit integer. `1u << i` shifts the value
1 left by `i` bits, setting bit `i`. Finger 0's saturation fault = bit 0, finger
4's stasis flag = bit 9, IMU miss = bit 10. The `u` suffix makes it an unsigned
operation — left-shifting a signed integer is undefined behaviour in C++ if the
result doesn't fit.

---

### `warmupADC()` (lines 344–349)

```cpp
for (int k = 0; k < 50; ++k) {
    for (int i = 0; i < N; ++i) (void)readOversampled(flexPins[i]);
    delay(10);
}
```
50 × 10ms = 500ms of discarded reads after power-on. The ESP32's ADC has a known
settling time after power-up where the internal reference voltage stabilizes. The
`(void)` cast explicitly discards the return value — this suppresses compiler
warnings about ignoring the result without affecting behaviour.

---

### `capturePose()` (lines 352–362)

```cpp
uint32_t tick = micros();
for (int t = 0; t < CAL_FRAMES; ++t) {
    ...read sensors...
    tick += PERIOD_US;
    int32_t remaining = (int32_t)(tick - micros());
    if (remaining > 0) delayMicroseconds(...);
}
```
Records `CAL_FRAMES` samples at the exact 50 Hz sample rate by advancing `tick`
by `PERIOD_US` each iteration and sleeping only the remaining time. This is the
same technique used in `loop()`. Using the same timing method during calibration
ensures calibration samples are taken under identical conditions to live samples.

---

### `calibrateOpenFist()` (lines 365–377)

```cpp
while (!Serial.available()) delay(10);
while (Serial.available()) Serial.read();
```
Waits for Enter, then drains all pending bytes. The second loop is important —
pressing Enter on most terminals sends `\r\n` (two bytes), and we don't want the
second byte to immediately trigger the next calibration step.

```cpp
openVals[i] = percentile(samplesOpen[i], CAL_FRAMES, 0.10f);
fistVals[i] = percentile(samplesFist[i], CAL_FRAMES, 0.90f);
```
10th percentile of the open-hand samples = the value that 10% of readings fell
below. This is more robust than the minimum — a single noisy low reading can't
corrupt the anchor. 90th percentile similarly guards the fist anchor against high
outliers.

```cpp
if (fistVals[i] < openVals[i]) {
    float tmp = openVals[i]; openVals[i] = fistVals[i]; fistVals[i] = tmp;
}
```
Some flex sensor mounting orientations produce a decreasing ADC value when the
finger bends (voltage divider is wired the other way). The swap handles this
automatically so normalization always maps open→0 and fist→1 regardless of wiring
direction.

---

### `startCountdown()` (lines 381–387)

```cpp
sdFlush();
framesSinceFlushed = 0;
inCountdown        = true;
countdownStart     = millis();
lastSecPrinted     = -1;
```
Flushes the SD buffer immediately so the previous gesture's data is safely
committed before the countdown gap begins. Resets `lastSecPrinted` to -1 so the
first countdown second (10, 9, 8...) is always printed even if the previous
countdown ended on the same second number.

---

### `setup()` (lines 391–464)

```cpp
Serial.setTxBufferSize(4096);
Serial.begin(921600);
```
Sets the Serial transmit buffer to 4096 bytes (default is 256) before starting
at 921600 baud. Without a large buffer, fast `Serial.printf` calls block waiting
for bytes to drain, which would interrupt the 50 Hz loop. 921600 baud = ~92,000
bytes/second — fast enough that even with status prints the buffer rarely fills.

```cpp
analogReadResolution(12);
```
Sets the ADC to 12-bit mode (0–4095). The ESP32-S3 supports 12-bit ADC
resolution. Without this call it defaults to 12-bit anyway on most builds, but
explicitly setting it ensures consistent behaviour across Arduino framework
versions.

```cpp
analogSetPinAttenuation(flexPins[i], ADC_11db);
```
Sets 11dB attenuation on each analog pin. This expands the ADC input range from
the default 0–1.1V to the full 0–3.3V range. Flex sensor voltage dividers
typically output across the full 3.3V range, so without this setting most of the
ADC range would be unused and readings would saturate.

```cpp
histVals[i][0] = histVals[i][1] = histVals[i][2] = raw;
```
Seeds all 3 history slots with the same current reading. The median of three
identical values equals that value, so the first frame's median output is the
same as the raw reading — no transient spike from uninitialized history. If we
seeded with 0, the first two frames would compute the median of two zeros and one
real reading, giving a falsely low output.

```cpp
if (mag > 0.5f) {
    lastAx = ax / mag; lastAy = ay / mag; lastAz = az / mag;
    ...compute q0..q3...
}
```
Reads one IMU frame and uses it to align the initial quaternion with gravity.
The `mag > 0.5f` guard rejects readings where the accelerometer magnitude is far
from 1g (indicating the sensor isn't ready or is in free-fall). Storing the
normalized values back into `lastAx/Ay/Az` ensures that if the very first frame
in `loop()` misses `dataReady()`, the held values are consistent with the
quaternion we just set.

---

### `loop()` — countdown tick (lines 470–485)

```cpp
uint32_t remaining_ms  = (elapsed >= COUNTDOWN_MS) ? 0 : (COUNTDOWN_MS - elapsed);
int      secsLeft      = (int)((remaining_ms + 999) / 1000);
```
`(remaining_ms + 999) / 1000` is ceiling division — it rounds up so we display
"1" rather than "0" for the last sub-second of the countdown. Without this, the
counter would jump from "1" to silence a full second before GO.

```cpp
if (secsLeft != lastSecPrinted) {
    lastSecPrinted = secsLeft;
    ...print...
}
```
`loop()` runs thousands of times per second. Without this guard, the Serial
monitor would be flooded with thousands of identical "Gesture X in Ys..." lines
per second. Tracking which second was last printed and only printing when it
changes gives exactly one print per second.

---

### `loop()` — Enter key handling (lines 488–497)

```cpp
if (Serial.available()) {
    while (Serial.available()) Serial.read();
    if (!inCountdown) { gestureId++; startCountdown(); }
}
```
The outer `if` fires as soon as any byte arrives. The inner `while` drains all
pending bytes — pressing Enter typically sends `\r\n` (two bytes), and we don't
want the second to trigger a second gesture advance. The `!inCountdown` guard
means Enter presses during a countdown are silently ignored — a mis-press or
early press cannot corrupt the gesture boundary.

---

### `loop()` — frame timing (lines 500–507)

```cpp
if ((int32_t)(now - nextTick) < 0) return;
```
The cast to `int32_t` is essential. `micros()` returns `uint32_t`, and unsigned
subtraction wraps around correctly, but the comparison `< 0` only works on a
signed integer. Without the cast, `now - nextTick` when `now < nextTick` would
produce a large positive number instead of a negative one, and the frame would
fire immediately every loop.

```cpp
if ((int32_t)(now - nextTick) > (int32_t)PERIOD_US) nextTick = now;
nextTick += PERIOD_US;
```
If we're more than one full period late (Serial stall, SD write took too long),
re-anchor `nextTick` to now rather than firing catch-up frames. Catch-up frames
would have near-zero `dt`, producing infinite velocity spikes. Re-anchoring loses
the late frames (a gap in `seq` shows this in post-processing) but keeps the data
that is recorded clean.

```cpp
float dt = (now - lastTime) * 1e-6f;
if (dt < 1e-6f || dt > DT_MAX_S) dt = PERIOD_US * 1e-6f;
```
Converts microseconds to seconds. The lower bound `1e-6f` catches the case where
`now == lastTime` (loop runs twice in the same microsecond), which would produce
division by zero in the velocity calculation. The upper bound `DT_MAX_S` (0.1s)
catches `micros()` wraparound and long stalls.

---

### `loop()` — IMU read (lines 515–527)

```cpp
bool imuMiss = false;
if (imu.dataReady()) {
    ...update lastAx/Ay/Az/Gx/Gy/Gz...
} else {
    imuMiss = true;
}
madgwickUpdate(lastAx, lastAy, lastAz, lastGx, lastGy, lastGz, dt);
if (inCountdown) return;
```
IMU is read before the countdown check because Madgwick must update every frame
to keep orientation accurate — even during countdowns. If we only called Madgwick
during recording, orientation would drift during the 10-second gap and the first
frames of a gesture would have incorrect roll/pitch/yaw. After Madgwick is updated,
`if (inCountdown) return` skips all the sensor reading and SD writing while the
countdown is active.

```cpp
float gx_dps = lastGx * (180.0f / M_PI);
```
Converts gyro from rad/s (which Madgwick requires) back to deg/s for the CSV.
Degrees/second is more interpretable for humans reviewing the data and is the
conventional unit for most ML preprocessing pipelines.

---

### `loop()` — flex sensor loop (lines 546–572)

```cpp
histVals[i][histIdx[i]] = raw;
histIdx[i] = (histIdx[i] + 1) % 3;
float med = median3(histVals[i][0], histVals[i][1], histVals[i][2]);
```
Writes the new raw reading into the ring buffer at the current position, advances
the index (wrapping from 2 back to 0 with `% 3`), then computes the median of all
three slots. Note: `histIdx[i]` is advanced before calling `median3`, so the
three slots at this point always contain the current frame and the two previous
frames — not "current and future", which would be undefined.

```cpp
emaVals[i] = ALPHA * med + (1.0f - ALPHA) * emaVals[i];
```
EMA update. `(1.0f - ALPHA)` = 0.80 is the weight on history. Written as
`ALPHA * new + (1 - ALPHA) * old` rather than the mathematically equivalent
`old + ALPHA * (new - old)` because the first form is slightly more
floating-point stable — it avoids catastrophic cancellation when `new` and `old`
are nearly equal.

```cpp
if (satFault[i]) {
    stasisCount[i] = 0;
    stasisFlag[i]  = false;
} else {
    stasisFlag[i] = channelInStasis(curl[i], i);
}
```
During a saturation fault, `raw` was replaced with `emaVals[i]`, which makes
`curl[i] ≈ prevCurl[i]` every frame. If we didn't reset stasisCount here, the
stasis counter would climb during a saturation fault even though no real stasis
is occurring — we'd incorrectly flag both a saturation fault AND a stasis on the
same sensor at the same time.

---

### `loop()` — row formatting (lines 578–596)

```cpp
char row[ROW_BUF_SIZE];
int  pos = 0;
pos += snprintf(row + pos, sizeof(row) - pos, ...);
```
`snprintf` writes formatted text into `row` starting at offset `pos`, and returns
the number of bytes written. Adding the return value to `pos` advances the write
position for the next call. `sizeof(row) - pos` is the remaining capacity —
`snprintf` guarantees it never writes more than this many bytes (including the
null terminator), preventing buffer overflow. This incremental snprintf pattern
is the standard safe way to build a string from multiple pieces in C.

```cpp
if (++framesSinceFlushed >= SD_FLUSH_FRAMES) {
    sdFlush();
    framesSinceFlushed = 0;
}
```
`++framesSinceFlushed` increments first, then compares. After 20 frames, flush
and reset. Flushing every 20 frames (0.4 seconds) balances two concerns: flushing
too often adds SD write latency to the loop; flushing too rarely risks losing more
data on sudden power loss.

---

## Tuning reference

| Constant | Effect of increasing | Effect of decreasing |
|---|---|---|
| `ALPHA` | Faster response, noisier curl | Smoother curl, slower to follow motion |
| `DEAD_EPS_RATE` | More velocity zeroed out | More noise passes to rate columns |
| `SAT_LIMIT` | More tolerance before fault declared | Faster fault detection |
| `STASIS_LIMIT` | More frames before stasis flag | Stasis flagged sooner during held poses |
| `COUNTDOWN_MS` | More time to prepare between gestures | Faster collection sessions |
| `MADGWICK_BETA` | Faster orientation correction, noisier | Smoother orientation, slower correction |
| `SD_FLUSH_FRAMES` | Less frequent SD writes, more data at risk | More frequent writes, more SD overhead |

---

## Required libraries (install via Arduino Library Manager)

- **SparkFun ICM-20948 Arduino Library** — search "ICM-20948 SparkFun"
- **SD_MMC**, **FS**, **Preferences** — bundled with the ESP32 Arduino core,
  no separate install needed

## Board settings (Arduino IDE)

- Board: `SparkFun ESP32-S3 Thing Plus`
- USB Mode: `Hardware CDC and JTAG`
- Partition Scheme: `Default` (or `Huge APP` if adding features)
