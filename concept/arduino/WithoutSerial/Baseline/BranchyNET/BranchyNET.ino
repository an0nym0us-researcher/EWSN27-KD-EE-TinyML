/*
 * Modular BranchyNet with Latency & Confidence Tracking
 * Optimized for Arduino Nano 33 BLE
 */

#include <TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Models and Data
#include "baseline_model.h"
#include "test_dataset.h"

// --- Configuration ---
const int NUM_BRANCHES = 1;
const float CONFIDENCE_THRESHOLD_PCT = 75.0; // Adjust as needed
const uint8_t THRESHOLD_UINT8 = (CONFIDENCE_THRESHOLD_PCT * 255.0) / 100.0;

// +++ ADDITION 1: Define the Sync Pin +++
const int SYNC_PIN = 2; 

const char* CLASSES[] = {"CV2X", "ITSG5", "LTE", "5G", "WiFi", "Noise"};

struct BranchNode {
  tflite::MicroInterpreter* interpreter;
  TfLiteTensor* input;
  TfLiteTensor* output_pred;
  TfLiteTensor* output_features;
  const char* name;
};

// Allocate Arenas Globally to avoid stack overflow
uint8_t arena_0[55 * 1024];

static tflite::AllOpsResolver resolver;
BranchNode branches[NUM_BRANCHES];


void setup() {
  // +++ ADDITION 2: Set the pin as an output and ensure it starts LOW +++
  pinMode(SYNC_PIN, OUTPUT);
  digitalWrite(SYNC_PIN, LOW);
  
  tflite::InitializeTarget();

  // --- Manual Init for Branch 0 (Baseline) ---
  const tflite::Model* m0 = tflite::GetModel(baseline_model);
  static tflite::MicroInterpreter interp0(m0, resolver, arena_0, sizeof(arena_0));

  if (interp0.AllocateTensors() != kTfLiteOk) {
    while(1);
  }
  
  branches[0].interpreter = &interp0;
  branches[0].input = interp0.input(0);
  branches[0].name = "Baseline";

  // --- Automatic Output Mapping ---
  for(int i = 0; i < NUM_BRANCHES; i++) {
    TfLiteTensor* out0 = branches[i].interpreter->output(0);
    if (branches[i].interpreter->outputs_size() > 1) {
      TfLiteTensor* out1 = branches[i].interpreter->output(1);
      // Prediction tensor usually has 6 elements (the classes)
      if (out0->bytes == 6) { 
        branches[i].output_pred = out0; 
        branches[i].output_features = out1; 
      } else { 
        branches[i].output_pred = out1; 
        branches[i].output_features = out0; 
      }
    } else {
      branches[i].output_pred = out0;
      branches[i].output_features = nullptr;
    }
  }
}

void loop() {
  int rand_idx = random(NUM_TEST_SAMPLES);

  digitalWrite(SYNC_PIN, HIGH);
  unsigned long total_start_time = millis();

  // 1. Quantize Input for the first branch
  float scale = branches[0].input->params.scale;
  int zp = branches[0].input->params.zero_point;
  int tidx = 0;
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 880; j++) {
      float val = test_data[rand_idx][i][j];
      branches[0].input->data.uint8[tidx++] = (uint8_t)constrain(round((val / scale) + zp), 0, 255);
    }
  }


  // 2. Process Branches
  for (int i = 0; i < NUM_BRANCHES; i++) {   
    if (branches[i].interpreter->Invoke() != kTfLiteOk) {
      return;
    }
    // Evaluate Confidence
    uint8_t max_score = 0;
    int class_idx = -1;
    for (int c = 0; c < 6; c++) {
      if (branches[i].output_pred->data.uint8[c] > max_score) {
        max_score = branches[i].output_pred->data.uint8[c];
        class_idx = c;
      }
    }

    float conf_pct = (max_score * 100.0) / 255.0;
    
    // Decision Logic
    if (max_score >= THRESHOLD_UINT8 || i == (NUM_BRANCHES - 1)) {
      digitalWrite(SYNC_PIN, LOW);
      break; 
    } 
    else {
      // Transfer Features
      if (branches[i].output_features && (i + 1 < NUM_BRANCHES)) {
        memcpy(branches[i+1].input->data.uint8, 
               branches[i].output_features->data.uint8, 
               branches[i].output_features->bytes);
      }
    }
  } 
  delay(3000);
}