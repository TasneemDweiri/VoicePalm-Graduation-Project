#include <Arduino.h>
#include <algorithm>
#include <math.h>
#include <Wire.h>
#include "ICM_20948.h"
#include "FS.h"
#include "SD_MMC.h"
#include <Preferences.h>   // NVS — used for persistent boot counter (fix #5)

// ==================== Configuration ====================

static constexpr int N = 5;
static constexpr int flexPins[N] = {14, 15, 16, 17, 18};

static constexpr int I2C_SDA = 8;
static constexpr int I2C_SCL = 9;

static constexpr int SD_CLK = 38;
static constexpr int SD_CMD = 34;
static constexpr int SD_D0  = 39;
static constexpr int SD_D1  = 40;
static constexpr int SD_D2  = 47;
static constexpr int SD_D3  = 33;

static constexpr uint32_t PERIOD_US           = 20000;
static constexpr int      OVERSAMPLES         = 12;
static constexpr int      CAL_FRAMES          = 100;
static constexpr int      PERCENTILE_BUF_SIZE = CAL_FRAMES;

static constexpr float ALPHA         = 0.20f;
static constexpr float DEAD_EPS_RATE = 0.10f;

static constexpr int   SAT_LOW   = 5;
static constexpr int   SAT_HIGH  = 4090;
static constexpr int   SAT_LIMIT = 25;

static constexpr float MIN_CAL_SPAN = 100.0f;
static constexpr int   STASIS_LIMIT = 100;
static constexpr float STASIS_EPS   = 1e-3f;

static constexpr float DT_MAX_S     = 0.10f;
static constexpr float MADGWICK_BETA = 0.1f;

static constexpr uint32_t COUNTDOWN_MS = 10000;

// Fix #3 — single constant drives both the SD write buffer and the per-row
// char array. If columns are ever added, update this one number only.
// Current worst-case row: gesture_id(10) + seq(10) + t_ms(10) +
//   5×curl(7) + 5×rate(8) + 3×accel(8) + 3×gyro(7) + 3×euler(8) +
//   status(5) + commas + newline ≈ 190 bytes. 256 gives comfortable headroom.
static constexpr int ROW_BUF_SIZE = 256;

static constexpr int SD_FLUSH_FRAMES = 20;
static constexpr int SD_BUF_SIZE     = SD_FLUSH_FRAMES * ROW_BUF_SIZE;

// Status bitmask layout (uint16_t):
//   bits  0–4  : saturation fault per flex sensor (1 = fault)
//   bits  5–9  : stasis flag per flex sensor      (1 = stasis)
//   bit  10    : IMU data-not-ready this frame     (1 = missed read)
//   bits 11–15 : reserved
static constexpr uint16_t STATUS_IMU_MISS = (1u << 10);

// ==================== SD state ====================

static File csvFile;
static char sdBuf[SD_BUF_SIZE];
static int  sdBufLen           = 0;
static int  framesSinceFlushed = 0;
static bool sdReady            = false;

// ==================== Gesture / countdown state ====================

static uint32_t gestureId      = 0;
static bool     inCountdown    = true;
static uint32_t countdownStart = 0;
static int      lastSecPrinted = -1;

// ==================== IMU ====================

static ICM_20948_I2C imu;
static float q0 = 1.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;

// Last valid IMU sample — held across frames when dataReady() is false so
// Madgwick keeps integrating and the CSV row is not zeroed on a missed read.
// lastAz seeds at 1g (gravity pointing down) so the first missed read before
// any real sample arrives doesn't feed a zero vector into Madgwick.
static float lastAx = 0.0f, lastAy = 0.0f, lastAz = 1.0f;
static float lastGx = 0.0f, lastGy = 0.0f, lastGz = 0.0f;

// ==================== Flex sensor state ====================

static float emaVals[N]  = {0.0f};
static float prevCurl[N] = {0.0f};
static float openVals[N] = {0.0f};
static float fistVals[N] = {0.0f};

static int satCount[N]    = {0};
static int stasisCount[N] = {0};

static float histVals[N][3] = {{0.0f}};
static int   histIdx[N]     = {0};

static uint32_t nextTick  = 0;
static uint32_t lastTime  = 0;
static uint32_t frameSeq  = 0;

// ==================== SD card ====================

// reads a persistent boot counter from NVS and increments it so
// each power-on gets a unique filename even if millis() is near zero.
// The counter survives resets and power cycles; it only rolls over at 2^32.
static String makeFilename() {
  Preferences prefs;
  prefs.begin("glove", false);                        // open "glove" NVS namespace
  uint32_t boot = prefs.getUInt("boot_count", 0) + 1;
  prefs.putUInt("boot_count", boot);
  prefs.end();

  char buf[32];
  snprintf(buf, sizeof(buf), "/glove_%05lu.csv", (unsigned long)boot);
  return String(buf);
}

static void initSD() {
  SD_MMC.setPins(SD_CLK, SD_CMD, SD_D0, SD_D1, SD_D2, SD_D3);

  if (!SD_MMC.begin("/sdcard", false, false)) {
    Serial.println("# SD mount failed — check card and restart.");
    while (true) delay(1000);
  }

  String path = makeFilename();
  csvFile = SD_MMC.open(path.c_str(), FILE_WRITE);
  if (!csvFile) {
    Serial.printf("# Cannot open %s for writing.\n", path.c_str());
    while (true) delay(1000);
  }

  sdReady = true;
  Serial.printf("# SD ready — writing to %s\n", path.c_str());
}

// Fix #4 — guards against a single write larger than the entire buffer.
// In normal operation (ROW_BUF_SIZE=256, SD_BUF_SIZE=5120) this never
// triggers, but it prevents silent memory corruption if ROW_BUF_SIZE is
// ever raised close to SD_BUF_SIZE without updating the latter.
static void sdWrite(const char *str) {
  if (!sdReady) return;
  int len = strlen(str);

  if (len >= SD_BUF_SIZE) {
    // Single string larger than the entire buffer — bypass buffering and
    // write directly so we never attempt a memcpy that overflows sdBuf.
    if (sdBufLen > 0) {
      csvFile.write(reinterpret_cast<const uint8_t *>(sdBuf), sdBufLen);
      sdBufLen = 0;
    }
    csvFile.write(reinterpret_cast<const uint8_t *>(str), len);
    return;
  }

  if (sdBufLen + len >= SD_BUF_SIZE) {
    csvFile.write(reinterpret_cast<const uint8_t *>(sdBuf), sdBufLen);
    sdBufLen = 0;
  }
  memcpy(sdBuf + sdBufLen, str, len);
  sdBufLen += len;
}

static void sdFlush() {
  if (!sdReady || sdBufLen == 0) return;
  csvFile.write(reinterpret_cast<const uint8_t *>(sdBuf), sdBufLen);
  csvFile.flush();
  sdBufLen = 0;
}

// ==================== IMU ====================

static void initIMU() {
  Wire.begin(I2C_SDA, I2C_SCL);
  delay(100);
  imu.begin(Wire, 1);

  if (imu.status != ICM_20948_Stat_Ok) {
    Serial.printf("# IMU init failed: %s — check wiring and restart.\n",
                  imu.statusString());
    while (true) delay(1000);
  }

  imu.sleep(true);
  imu.i2cMasterPassthrough(false);
  imu.i2cMasterEnable(false);   // cuts the AUX I2C master that drives the magnetometer
  imu.sleep(false);
  imu.lowPower(false);

  ICM_20948_fss_t fss;
  fss.a = gpm4;
  fss.g = dps500;
  imu.setFullScale((ICM_20948_Internal_Acc | ICM_20948_Internal_Gyr), fss);

  ICM_20948_dlpcfg_t dlp;
  dlp.a = acc_d23bw9_n34bw4;
  dlp.g = gyr_d23bw9_n35bw9;
  imu.setDLPFcfg((ICM_20948_Internal_Acc | ICM_20948_Internal_Gyr), dlp);
  imu.enableDLPF(ICM_20948_Internal_Acc, true);
  imu.enableDLPF(ICM_20948_Internal_Gyr, true);

  Serial.println("# IMU OK — magnetometer disabled, accel ±4g, gyro ±500dps, DLPF 23Hz");
}

static void madgwickUpdate(float ax, float ay, float az,
                           float gx, float gy, float gz, float dt) {
  float recipNorm;
  float s0, s1, s2, s3;
  float qDot0, qDot1, qDot2, qDot3;
  float _2q0, _2q1, _2q2, _2q3, _4q0, _4q1, _4q2, _8q1, _8q2;
  float q0q0, q1q1, q2q2, q3q3;

  qDot0 = 0.5f * (-q1*gx - q2*gy - q3*gz);
  qDot1 = 0.5f * ( q0*gx + q2*gz - q3*gy);
  qDot2 = 0.5f * ( q0*gy - q1*gz + q3*gx);
  qDot3 = 0.5f * ( q0*gz + q1*gy - q2*gx);

  float accMag = ax*ax + ay*ay + az*az;
  if (accMag > 0.0f) {
    recipNorm = 1.0f / sqrtf(accMag);
    ax *= recipNorm; ay *= recipNorm; az *= recipNorm;

    _2q0 = 2.0f*q0; _2q1 = 2.0f*q1; _2q2 = 2.0f*q2; _2q3 = 2.0f*q3;
    _4q0 = 4.0f*q0; _4q1 = 4.0f*q1; _4q2 = 4.0f*q2;
    _8q1 = 8.0f*q1; _8q2 = 8.0f*q2;
    q0q0 = q0*q0; q1q1 = q1*q1; q2q2 = q2*q2; q3q3 = q3*q3;

    s0 = _4q0*q2q2 + _2q2*ax + _4q0*q1q1 - _2q1*ay;
    s1 = _4q1*q3q3 - _2q3*ax + 4.0f*q0q0*q1 - _2q0*ay - _4q1 + _8q1*q1q1 + _8q1*q2q2 + _4q1*az;
    s2 = _4q0*q0*q2 + _2q0*ax + _4q2*q3q3 - _2q3*ay - _4q2 + _8q2*q1q1 + _8q2*q2q2 + _4q2*az;
    s3 = 4.0f*q1q1*q3 - _2q1*ax + 4.0f*q2q2*q3 - _2q2*ay;

    recipNorm = 1.0f / sqrtf(s0*s0 + s1*s1 + s2*s2 + s3*s3);
    s0 *= recipNorm; s1 *= recipNorm; s2 *= recipNorm; s3 *= recipNorm;

    qDot0 -= MADGWICK_BETA*s0; qDot1 -= MADGWICK_BETA*s1;
    qDot2 -= MADGWICK_BETA*s2; qDot3 -= MADGWICK_BETA*s3;
  }

  q0 += qDot0*dt; q1 += qDot1*dt; q2 += qDot2*dt; q3 += qDot3*dt;

  recipNorm = 1.0f / sqrtf(q0*q0 + q1*q1 + q2*q2 + q3*q3);
  q0 *= recipNorm; q1 *= recipNorm; q2 *= recipNorm; q3 *= recipNorm;
}

static inline void getEuler(float &roll, float &pitch, float &yaw) {
  roll  = atan2f(2.0f*(q0*q1 + q2*q3), 1.0f - 2.0f*(q1*q1 + q2*q2));
  pitch = asinf(fmaxf(-1.0f, fminf(1.0f, 2.0f*(q0*q2 - q3*q1))));
  yaw   = atan2f(2.0f*(q0*q3 + q1*q2), 1.0f - 2.0f*(q2*q2 + q3*q3));
}

// ==================== Utility ====================

static inline uint16_t readOversampled(int pin) {
  uint32_t sum = 0;
  for (int k = 0; k < OVERSAMPLES; ++k) sum += analogRead(pin);
  return static_cast<uint16_t>(sum / OVERSAMPLES);
}

static inline float median3(float a, float b, float c) {
  if (a > b) { float t = a; a = b; b = t; }
  if (b > c) { float t = b; b = c; c = t; }
  if (a > b) { float t = a; a = b; b = t; }
  return b;
}

static inline float normalizeCurl(float raw, float openVal, float fistVal) {
  float denom = fistVal - openVal;
  if (fabsf(denom) < 1e-6f) return 0.0f;
  float v = (raw - openVal) / denom;
  if (v < 0.0f) return 0.0f;
  if (v > 1.0f) return 1.0f;
  return v;
}

static inline float applyDeadband(float x, float eps) {
  return (fabsf(x) < eps) ? 0.0f : x;
}

static float percentile(const float *arr, int n, float p) {
  if (n > PERCENTILE_BUF_SIZE) n = PERCENTILE_BUF_SIZE;
  float tmp[PERCENTILE_BUF_SIZE];
  for (int k = 0; k < n; ++k) tmp[k] = arr[k];
  std::sort(tmp, tmp + n);
  float idx  = p * (n - 1);
  int   lo   = static_cast<int>(floorf(idx));
  int   hi   = static_cast<int>(ceilf(idx));
  float frac = idx - lo;
  if (lo == hi) return tmp[lo];
  return tmp[lo] * (1.0f - frac) + tmp[hi] * frac;
}

// ==================== Diagnostics ====================

static bool channelHealthy(float raw, int i) {
  if (raw <= SAT_LOW || raw >= SAT_HIGH) satCount[i]++;
  else                                   satCount[i] = 0;
  return satCount[i] < SAT_LIMIT;
}

static bool channelInStasis(float curl, int i) {
  if (fabsf(curl - prevCurl[i]) < STASIS_EPS) stasisCount[i]++;
  else                                         stasisCount[i] = 0;
  return stasisCount[i] >= STASIS_LIMIT;
}

static uint16_t buildStatusMask(const bool satFault[N], const bool stasisFlag[N],
                                bool imuMiss) {
  uint16_t mask = 0;
  for (int i = 0; i < N; ++i) {
    if (satFault[i])   mask |= (1u << i);
    if (stasisFlag[i]) mask |= (1u << (i + 5));
  }
  // bit 10 distinguishes "IMU data not ready this frame" from
  // "sensor genuinely at rest". A transformer can mask these rows in
  // pre-processing rather than learning a spurious all-zero IMU pattern.
  if (imuMiss) mask |= STATUS_IMU_MISS;
  return mask;
}

// ==================== Calibration ====================

static void warmupADC() {
  for (int k = 0; k < 50; ++k) {
    for (int i = 0; i < N; ++i) (void)readOversampled(flexPins[i]);
    delay(10);
  }
}

static void capturePose(float samples[N][CAL_FRAMES]) {
  uint32_t tick = micros();
  for (int t = 0; t < CAL_FRAMES; ++t) {
    for (int i = 0; i < N; ++i)
      samples[i][t] = static_cast<float>(readOversampled(flexPins[i]));
    tick += PERIOD_US;
    int32_t remaining = (int32_t)(tick - micros());
    if (remaining > 0) delayMicroseconds(static_cast<uint32_t>(remaining));
  }
}

static bool calibrateOpenFist() {
  static float samplesOpen[N][CAL_FRAMES];
  static float samplesFist[N][CAL_FRAMES];

  Serial.println("# Hold OPEN hand then press Enter...");
  while (!Serial.available()) delay(10);
  while (Serial.available()) Serial.read();
  capturePose(samplesOpen);

  Serial.println("# Hold FIST then press Enter...");
  while (!Serial.available()) delay(10);
  while (Serial.available()) Serial.read();
  capturePose(samplesFist);

  bool ok = true;
  for (int i = 0; i < N; ++i) {
    openVals[i] = percentile(samplesOpen[i], CAL_FRAMES, 0.10f);
    fistVals[i] = percentile(samplesFist[i], CAL_FRAMES, 0.90f);

    if (fistVals[i] < openVals[i]) {
      float tmp   = openVals[i];
      openVals[i] = fistVals[i];
      fistVals[i] = tmp;
    }

    float span = fistVals[i] - openVals[i];
    Serial.printf("# CH%d anchors: %.1f -> %.1f  (span %.1f)", i, openVals[i], fistVals[i], span);
    if (span < MIN_CAL_SPAN) { Serial.print("  ERROR: span too small"); ok = false; }
    Serial.println();
  }
  return ok;
}

// ==================== Countdown helper ====================

static void startCountdown() {
  sdFlush();
  framesSinceFlushed = 0;
  inCountdown        = true;
  countdownStart     = millis();
  lastSecPrinted     = -1;
}

// ==================== Setup ====================

void setup() {
  Serial.setTxBufferSize(4096);
  Serial.begin(921600);
  delay(300);

  analogReadResolution(12);
  for (int i = 0; i < N; ++i)
    analogSetPinAttenuation(flexPins[i], ADC_11db);

  initSD();
  initIMU();
  warmupADC();

  if (!calibrateOpenFist()) {
    Serial.println("# Calibration failed — fix sensors and restart.");
    while (true) delay(1000);
  }

  for (int i = 0; i < N; ++i) {
    float raw = static_cast<float>(readOversampled(flexPins[i]));
    histVals[i][0] = histVals[i][1] = histVals[i][2] = raw;
    histIdx[i]  = 0;
    emaVals[i]  = raw;
    prevCurl[i] = normalizeCurl(raw, openVals[i], fistVals[i]);
    satCount[i] = stasisCount[i] = 0;
  }

  if (imu.dataReady()) {
    imu.getAGMT();
    float ax = imu.accX() / 1000.0f;
    float ay = imu.accY() / 1000.0f;
    float az = imu.accZ() / 1000.0f;
    float mag = sqrtf(ax*ax + ay*ay + az*az);
    if (mag > 0.5f) {
      // Keep lastAx/Ay/Az in sync with the values used to seed the quaternion
      // so the first frame's IMU hold (if dataReady() is false) is consistent.
      lastAx = ax / mag;
      lastAy = ay / mag;
      lastAz = az / mag;
      float roll0  = atan2f(lastAy, lastAz);
      float pitch0 = asinf(-lastAx);
      q0 =  cosf(roll0/2)*cosf(pitch0/2);
      q1 =  sinf(roll0/2)*cosf(pitch0/2);
      q2 =  cosf(roll0/2)*sinf(pitch0/2);
      q3 = -sinf(roll0/2)*sinf(pitch0/2);
    }
  }

  // CSV header.
  // gesture_id     : increments each time Enter is pressed
  // seq            : monotonic frame counter — gaps reveal dropped frames
  // t_ms           : timestamp in milliseconds
  // c0–c4          : normalized finger curl [0 = open, 1 = fist]
  // r0–r4          : curl velocity [curl/sec], deadbanded
  // ax, ay, az     : raw accelerometer [g]
  // gx, gy, gz     : raw gyroscope [deg/s]
  // roll,pitch,yaw : Madgwick-fused orientation [rad]
  // status         : bitmask — bits 0–4: sat fault | bits 5–9: stasis | bit 10: IMU miss
  sdWrite("gesture_id,seq,t_ms,c0,c1,c2,c3,c4,r0,r1,r2,r3,r4,"
          "ax,ay,az,gx,gy,gz,roll,pitch,yaw,status\n");
  sdFlush();

  Serial.println("# Calibration done.");
  Serial.println("# Press Enter to advance gesture. Countdown runs between gestures.");
  Serial.println("# status bit 10 = IMU miss (ax/ay/az/gx/gy/gz held from last frame)");

  startCountdown();
  Serial.printf("# Get ready — gesture 0 starts in %lus\n",
                (unsigned long)(COUNTDOWN_MS / 1000));

  nextTick = micros() + PERIOD_US;
  lastTime = micros();
  frameSeq = 0;
}

// ==================== Main loop ====================

void loop() {
  // ---- Countdown tick ----
  if (inCountdown) {
    uint32_t elapsed       = millis() - countdownStart;
    uint32_t remaining_ms  = (elapsed >= COUNTDOWN_MS) ? 0 : (COUNTDOWN_MS - elapsed);
    int      secsLeft      = (int)((remaining_ms + 999) / 1000);

    if (secsLeft != lastSecPrinted) {
      lastSecPrinted = secsLeft;
      if (secsLeft > 0)
        Serial.printf("# Gesture %lu in %ds...\n", (unsigned long)gestureId, secsLeft);
    }

    if (elapsed >= COUNTDOWN_MS) {
      inCountdown = false;
      Serial.printf("# GO — recording gesture %lu\n", (unsigned long)gestureId);
    }
  }

  // ---- Enter key — advance gesture ----
  if (Serial.available()) {
    while (Serial.available()) Serial.read();
    if (!inCountdown) {
      gestureId++;
      startCountdown();
      Serial.printf("# Gesture %lu in %lus...\n",
                    (unsigned long)gestureId,
                    (unsigned long)(COUNTDOWN_MS / 1000));
    }
  }

  // ---- Frame timing ----
  uint32_t now = micros();
  if ((int32_t)(now - nextTick) < 0) return;
  if ((int32_t)(now - nextTick) > (int32_t)PERIOD_US) nextTick = now;
  nextTick += PERIOD_US;

  float dt = (now - lastTime) * 1e-6f;
  if (dt < 1e-6f || dt > DT_MAX_S) dt = PERIOD_US * 1e-6f;
  lastTime = now;

  // ---- IMU ----
  // track whether we actually got a fresh sample this frame.
  // If not, the filter integrates with the last known values (orientation
  // stays smooth) but imuMiss = true so the row is flagged in status.
  // The IMU columns are held at their last good values rather than zeroed,
  // which is less misleading for the transformer during pre-processing.
  bool imuMiss = false;

  if (imu.dataReady()) {
    imu.getAGMT();
    lastAx = imu.accX() / 1000.0f;
    lastAy = imu.accY() / 1000.0f;
    lastAz = imu.accZ() / 1000.0f;
    lastGx = imu.gyrX() * (M_PI / 180.0f);
    lastGy = imu.gyrY() * (M_PI / 180.0f);
    lastGz = imu.gyrZ() * (M_PI / 180.0f);
  } else {
    imuMiss = true;  // flag the row; last values are reused for Madgwick
  }

  madgwickUpdate(lastAx, lastAy, lastAz, lastGx, lastGy, lastGz, dt);

  if (inCountdown) return;

  float roll, pitch, yaw;
  getEuler(roll, pitch, yaw);

  float gx_dps = lastGx * (180.0f / M_PI);
  float gy_dps = lastGy * (180.0f / M_PI);
  float gz_dps = lastGz * (180.0f / M_PI);

  // ---- Flex sensors ----
  float curl[N];
  float rate[N];
  bool  satFault[N]   = {false};
  bool  stasisFlag[N] = {false};

  for (int i = 0; i < N; ++i) {
    float raw = static_cast<float>(readOversampled(flexPins[i]));

    if (!channelHealthy(raw, i)) {
      raw = emaVals[i];
      satFault[i] = true;
    }

    histVals[i][histIdx[i]] = raw;
    histIdx[i] = (histIdx[i] + 1) % 3;
    float med = median3(histVals[i][0], histVals[i][1], histVals[i][2]);

    emaVals[i] = ALPHA * med + (1.0f - ALPHA) * emaVals[i];
    curl[i]    = normalizeCurl(emaVals[i], openVals[i], fistVals[i]);

    float dr = (curl[i] - prevCurl[i]) / dt;
    rate[i]  = applyDeadband(dr, DEAD_EPS_RATE);

    if (satFault[i]) {
      stasisCount[i] = 0;
      stasisFlag[i]  = false;
    } else {
      stasisFlag[i] = channelInStasis(curl[i], i);
    }

    prevCurl[i] = curl[i];
  }

  uint16_t statusMask = buildStatusMask(satFault, stasisFlag, imuMiss);

  // ---- Build row and write to SD buffer ----
  // Fix #3 — row array sized by ROW_BUF_SIZE, same constant that sizes SD_BUF_SIZE.
  char row[ROW_BUF_SIZE];
  int  pos = 0;

  pos += snprintf(row + pos, sizeof(row) - pos,
                  "%lu,%lu,%lu,",
                  (unsigned long)gestureId,
                  (unsigned long)frameSeq++,
                  (unsigned long)(now / 1000UL));

  for (int i = 0; i < N; ++i)
    pos += snprintf(row + pos, sizeof(row) - pos, "%.4f,", curl[i]);
  for (int i = 0; i < N; ++i)
    pos += snprintf(row + pos, sizeof(row) - pos, "%.4f,", rate[i]);

  pos += snprintf(row + pos, sizeof(row) - pos,
                  "%.4f,%.4f,%.4f,%.2f,%.2f,%.2f,%.4f,%.4f,%.4f,%u\n",
                  lastAx, lastAy, lastAz,
                  gx_dps, gy_dps, gz_dps,
                  roll, pitch, yaw, statusMask);

  sdWrite(row);

  if (++framesSinceFlushed >= SD_FLUSH_FRAMES) {
    sdFlush();
    framesSinceFlushed = 0;
  }
}
