// Cost of early-exit temperature scaling on the Nano 33 BLE (direct and with the 256-entry table of
// firmware/ee_maxpool_calib/): from the 6 uint8 softmax outputs of the INT8 model,
// p = (q - zp) * scale, z = log(p + 1e-7) / T, calibrated confidence = max softmax(z). Compared with the plain
// uint8 max used by the measured firmware. 10,000 random output vectors, mean time per decision.
#include <math.h>
const float SCALE = 1.0f / 256.0f; const int ZP = 0; const float T_C = 2.90f; const float TAU = 0.60f;
volatile uint8_t outv[64][6];
static float calibrated_conf(const volatile uint8_t* q) {
  float z[6], m = -1e30f;
  for (int c = 0; c < 6; c++) { z[c] = logf((q[c] - ZP) * SCALE + 1e-7f) / T_C; if (z[c] > m) m = z[c]; }
  float s = 0.f, e_max = 0.f;
  for (int c = 0; c < 6; c++) { float e = expf(z[c] - m); s += e; if (e > e_max) e_max = e; }
  return e_max / s;
}
static float lut[256];
static float calibrated_conf_lut(const volatile uint8_t* q) {
  float s = 0.f, m = 0.f;
  for (int c = 0; c < 6; c++) { float v = lut[q[c]]; s += v; if (v > m) m = v; }
  return m / s;
}
static uint8_t plain_max(const volatile uint8_t* q) { uint8_t m = 0; for (int c = 0; c < 6; c++) if (q[c] > m) m = q[c]; return m; }
void setup() {
  Serial.begin(115200); while (!Serial) {} delay(300);
  randomSeed(0);
  for (int i = 0; i < 64; i++) { int left = 255; for (int c = 0; c < 5; c++) { int v = random(left + 1); outv[i][c] = v; left -= v; } outv[i][5] = left; }
  for (int k = 0; k < 256; k++) lut[k] = expf(logf((k - ZP) * SCALE + 1e-7f) / T_C);
  const int N = 10000; volatile int exits = 0;
  float maxdiff = 0.f;
  for (int i = 0; i < 64; i++) { float d = fabsf(calibrated_conf(outv[i]) - calibrated_conf_lut(outv[i])); if (d > maxdiff) maxdiff = d; }
  uint32_t a = micros();
  for (int i = 0; i < N; i++) exits += calibrated_conf(outv[i & 63]) >= TAU;
  uint32_t b = micros();
  for (int i = 0; i < N; i++) exits += plain_max(outv[i & 63]) >= 191;
  uint32_t c = micros();
  for (int i = 0; i < N; i++) exits += calibrated_conf_lut(outv[i & 63]) >= TAU;
  uint32_t d = micros();
  Serial.print("TS_LUT_US_PER_DECISION,"); Serial.println((float)(d - c) / N, 3);
  Serial.print("TS_LUT_MAX_ABS_DIFF,"); Serial.println(maxdiff, 8);
  Serial.print("TS_US_PER_DECISION,"); Serial.println((float)(b - a) / N, 3);
  Serial.print("PLAIN_US_PER_DECISION,"); Serial.println((float)(c - b) / N, 3);
  Serial.print("EXITS,"); Serial.println(exits);
  Serial.println("END");
}
void loop() { delay(1000); }
