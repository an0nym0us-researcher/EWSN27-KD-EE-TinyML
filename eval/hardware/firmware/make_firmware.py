"""
Generates the firmwares measured with the Keysight N6705B for the paper (hardware/firmware/<name>/). Every firmware does one inference on a
random test sample (test_dataset.h, generated locally), SYNC pin D2 HIGH from input quantization to the exit decision,
then 3 s idle. No Serial and no timing calls in the measured build; with -DVERIFY (or #define VERIFY) the exit used,
prediction, label and micros() latency are printed over USB serial after the window, for checking only.

  static_d          Topology D static (single-exit graph; latency and energy do not depend on the weights)
  ee_maxpool_early  Topology D run 5 with the MAX_POOL_2D head, every input forced through the early exit
  ee_maxpool_final  same, every input forced through the final exit (front + back)
  ee_maxpool_calib  same, real policy of the paper: temperature T_c and tau* (calibration.h), both selected on validation
  baseline_small    compact baseline, small, run 0
  baseline_medium   compact baseline, medium, run 0
Latency and energy do not depend on the trained weights; the runs were fixed before measuring.
usage: python hardware/firmware/make_firmware.py   (writes hardware/firmware/<name>/; run make_calibration.py first)
"""
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(REPO, "results", "60-20-20")


def header(data, name):
    rows = ",\n".join("  " + ", ".join(f"0x{x:02x}" for x in data[i:i + 12]) for i in range(0, len(data), 12))
    return f"alignas(16) const unsigned char {name}[] = {{\n{rows}\n}};\n"


def from_h(path):
    return bytes(int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]{2})", open(path).read()))


COMMON = r'''#include <TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "models.h"
#include "test_dataset.h"   // generated locally by EWSN27-KD-EE-TinyML/hardware/firmware/make_test_dataset.py
%EXTRA_INCLUDE%
const int SYNC_PIN = 2;
const char* CLASSES[] = {"CV2X", "ITSG5", "LTE", "5G", "WiFi", "Noise"};
alignas(16) uint8_t arena_a[%ARENA_A% * 1024];
%ARENA_B_DECL%
static tflite::AllOpsResolver resolver;

static void outputs(tflite::MicroInterpreter* it, TfLiteTensor** pred, TfLiteTensor** feat) {
  TfLiteTensor* o0 = it->output(0);
  if (it->outputs_size() > 1) {
    TfLiteTensor* o1 = it->output(1);
    if (o0->bytes == 6) { *pred = o0; *feat = o1; } else { *pred = o1; *feat = o0; }
  } else { *pred = o0; *feat = nullptr; }
}
static int argmax(const TfLiteTensor* p) { int c = 0; for (int k = 1; k < 6; k++) if (p->data.uint8[k] > p->data.uint8[c]) c = k; return c; }
static void quantize(TfLiteTensor* in, int idx) {
  float s = in->params.scale; int zp = in->params.zero_point; int t = 0;
  for (int i = 0; i < 2; i++) for (int j = 0; j < 880; j++)
    in->data.uint8[t++] = (uint8_t)constrain(round((test_data[idx][i][j] / s) + zp), 0, 255);
}
// VERIFY (off for the measurements): Serial and micros() only to check the firmware over USB. The measured build has
// neither, like the firmwares measured in the paper.
#ifdef VERIFY
static void report(const char* path, int pred, int idx, uint32_t us, int status) {
  Serial.print(path); Serial.print(","); Serial.print(CLASSES[pred]); Serial.print(","); Serial.print(CLASSES[test_labels[idx]]);
  Serial.print(","); Serial.print(us); Serial.print(","); Serial.println(status);
}
#define T_NOW() micros()
#define SERIAL_BEGIN() Serial.begin(115200)
#else
#define report(...) ((void)0)
#define T_NOW() 0u
#define SERIAL_BEGIN() ((void)0)
#endif
'''

SINGLE = COMMON + r'''
tflite::MicroInterpreter* net; TfLiteTensor* pred; TfLiteTensor* unused;
void setup() {
  pinMode(SYNC_PIN, OUTPUT); digitalWrite(SYNC_PIN, LOW); SERIAL_BEGIN(); tflite::InitializeTarget();
  static tflite::MicroInterpreter it(tflite::GetModel(model_single), resolver, arena_a, sizeof(arena_a));
  if (it.AllocateTensors() != kTfLiteOk) { while (1) {} }
  net = &it; outputs(net, &pred, &unused);
}
void loop() {
  int idx = random(NUM_TEST_SAMPLES);
  digitalWrite(SYNC_PIN, HIGH); uint32_t t0 = T_NOW();
  quantize(net->input(0), idx);
  int st = net->Invoke();
  int p = argmax(pred);
  uint32_t t1 = T_NOW(); digitalWrite(SYNC_PIN, LOW);
  report("static", p, idx, t1 - t0, st);
  delay(3000);
}
'''

EE = COMMON + r'''
tflite::MicroInterpreter* front; tflite::MicroInterpreter* back;
TfLiteTensor *front_pred, *front_feat, *back_pred, *unused;
#ifdef CALIBRATED
static float calibrated_confidence(const TfLiteTensor* p) {
  float s = 0.f, m = 0.f;
  for (int k = 0; k < 6; k++) { float v = CALIB_W[p->data.uint8[k]]; s += v; if (v > m) m = v; }
  return m / s;
}
#endif
void setup() {
  pinMode(SYNC_PIN, OUTPUT); digitalWrite(SYNC_PIN, LOW); SERIAL_BEGIN(); tflite::InitializeTarget();
  static tflite::MicroInterpreter f(tflite::GetModel(model_front), resolver, arena_a, sizeof(arena_a));
  static tflite::MicroInterpreter b(tflite::GetModel(model_back), resolver, arena_b, sizeof(arena_b));
  if (f.AllocateTensors() != kTfLiteOk || b.AllocateTensors() != kTfLiteOk) { while (1) {} }
  front = &f; back = &b; outputs(front, &front_pred, &front_feat); outputs(back, &back_pred, &unused);
}
void loop() {
  int idx = random(NUM_TEST_SAMPLES);
  digitalWrite(SYNC_PIN, HIGH); uint32_t t0 = T_NOW();
  quantize(front->input(0), idx);
  int st = front->Invoke();
#if defined(FORCE_EARLY)
  bool early = true;
#elif defined(FORCE_FINAL)
  bool early = false;
#else
  bool early = calibrated_confidence(front_pred) >= CALIB_TAU;
#endif
  int p;
  if (early) { p = argmax(front_pred); }
  else {
    memcpy(back->input(0)->data.uint8, front_feat->data.uint8, front_feat->bytes);
    st |= back->Invoke(); p = argmax(back_pred);
  }
  uint32_t t1 = T_NOW(); digitalWrite(SYNC_PIN, LOW);
  report(early ? "early" : "final", p, idx, t1 - t0, st);
  delay(3000);
}
'''


def write(name, ino, models, extra_include="", arena_a=40, arena_b=None, defines=""):
    d = os.path.join(HERE, name)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "models.h"), "w").write("".join(header(b, n) for n, b in models))
    src = (ino.replace("%EXTRA_INCLUDE%", extra_include).replace("%ARENA_A%", str(arena_a))
           .replace("%ARENA_B_DECL%", f"alignas(16) uint8_t arena_b[{arena_b} * 1024];" if arena_b else ""))
    open(os.path.join(d, f"{name}.ino"), "w").write(f"// {name}: generated by make_firmware.py\n{defines}" + src)
    print("wrote", name)


def main():
    front_mp = open(os.path.join(RES, "topologies", "D", "5", "front_model_maxpool.tflite"), "rb").read()
    back5 = open(os.path.join(RES, "topologies", "D", "5", "back_model.tflite"), "rb").read()
    write("static_d", SINGLE, [("model_single", from_h(os.path.join(HERE, "static_d", "models.h")))])
    for mode, define in (("early", "#define FORCE_EARLY\n"), ("final", "#define FORCE_FINAL\n")):
        write(f"ee_maxpool_{mode}", EE, [("model_front", front_mp), ("model_back", back5)], arena_a=20, arena_b=16, defines=define)
    write("ee_maxpool_calib", EE, [("model_front", front_mp), ("model_back", back5)], extra_include='#include "calibration.h"',
          arena_a=20, arena_b=16, defines="#define CALIBRATED\n")
    for cap in ("small", "medium"):
        write(f"baseline_{cap}", SINGLE, [("model_single", open(os.path.join(RES, "baselines", f"{cap}_0.tflite"), "rb").read())], arena_a=40)


if __name__ == "__main__":
    main()
