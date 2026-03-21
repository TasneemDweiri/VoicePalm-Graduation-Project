#include <Arduino.h>

// ==================== Configuration ====================

static constexpr int N = 5;
static constexpr int flexPins[N] = {14, 15, 16, 17, 18};
static const char*   fingerName[N] = {"Thumb", "Index", "Middle", "Ring ", "Pinky"};

// ==================== Setup ====================

void setup() {
  Serial.begin(921600);
  delay(300);

  analogReadResolution(12);
  for (int i = 0; i < N; ++i)
    analogSetPinAttenuation(flexPins[i], ADC_11db);

  Serial.println("# Flex sensor test — bend each finger fully and watch its value change.");
  Serial.println("# Expected range: ~800–1200 flat, ~2000–3000 fully bent.");
  Serial.println("# If a channel reads 0 or 4095 constantly, check its wiring.");
  Serial.println();
  Serial.println("Finger   GPIO   Raw ADC   Status");
  Serial.println("-------------------------------");
}

// ==================== Main loop ====================

void loop() {
  for (int i = 0; i < N; ++i) {
    // Average 12 reads to reduce noise — same as the main firmware
    uint32_t sum = 0;
    for (int k = 0; k < 12; ++k) sum += analogRead(flexPins[i]);
    uint16_t val = sum / 12;

    // Determine status
    const char* status;
    if (val <= 5)    status = "DEAD — shorted or disconnected (reads 0)";
    else if (val >= 4090) status = "DEAD — open circuit or overvoltage (reads max)";
    else if (val < 200)   status = "WEAK — very low signal, check resistor";
    else if (val > 3900)  status = "WEAK — very high signal, check resistor";
    else                  status = "OK";

    Serial.printf("%-8s GPIO%-2d   %4u      %s\n",
                  fingerName[i], flexPins[i], val, status);
  }

  Serial.println("-------------------------------");
  delay(500);  // print every 0.5 s — fast enough to see bending in real time
}
