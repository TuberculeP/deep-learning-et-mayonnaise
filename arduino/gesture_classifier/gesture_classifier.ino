// Gesture classifier for XIAO ESP32S3 + MPU6050.
// Captures a fixed-length accelerometer window, normalizes it with the exact
// mean/std from training (model_config.h), and runs it through the CNN
// exported from model_training.ipynb (model_data.h) to print the predicted
// gesture (circle/horizontal/static/vertical).
//
// Known limitation (see model_training.ipynb and the
// project-accelerometer-orientation-confound note): this model was trained on
// only 7 people, each holding their phone/sensor at their own orientation.
// If this board's MPU6050 is mounted differently from the training setups,
// predictions may be unreliable — this is a dataset limitation, not a bug.

#include <string.h>

#include <ArduTFLite.h>

#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Wire.h>

#include "model_data.h"
#include "model_config.h"

// ASSUMPTION: the training CSVs don't carry a reliable sample rate. 50 Hz is a
// common accelerometer-gesture rate, but if the original recording rate is
// known, set it here — a mismatch stretches/compresses the captured gesture
// relative to what the model learned, on top of the orientation caveat above.
const float kTargetHz = 50.0;
const unsigned long kSampleIntervalMs = (unsigned long)(1000.0 / kTargetHz);

// Slide the window by kStrideSamples instead of refilling all
// kSequenceLength samples between predictions. The first prediction still
// needs a full window (kSequenceLength samples), but every one after that
// only waits kStrideSamples samples — e.g. a prediction every 200ms instead
// of every 2s at 50 Hz, since 90 of the 100 samples are already known.
constexpr int kStrideSamples = 10;

Adafruit_MPU6050 mpu;

// Generous for this model's size (~3k params) given the XIAO ESP32S3's 8MB
// PSRAM. Trim down once you've confirmed how much is actually used (ArduTFLite
// doesn't expose arena_used_bytes(), so reduce and re-test if you want to).
constexpr int kTensorArenaSize = 40 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10);

  Wire.begin();
  if (!mpu.begin()) {
    Serial.println("Failed to find MPU6050 chip");
    while (true) delay(10);
  }
  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);

  Serial.println("Initializing TensorFlow Lite Micro model...");
  if (!modelInit(g_model, tensor_arena, kTensorArenaSize)) {
    Serial.println("Model initialization failed!");
    while (true) delay(10);
  }
  Serial.println("Model initialization done. Starting capture loop.");
}

void loop() {
  static float window[kSequenceLength][3];
  static int samplesCollected = 0;
  static bool windowFilled = false;

  // Shift the existing window left by kStrideSamples to make room for the
  // next stride's worth of new samples, instead of discarding it all.
  memmove(window, &window[kStrideSamples][0],
          (kSequenceLength - kStrideSamples) * 3 * sizeof(float));

  for (int t = kSequenceLength - kStrideSamples; t < kSequenceLength; t++) {
    unsigned long start = millis();

    sensors_event_t a, g, temp;
    mpu.getEvent(&a, &g, &temp);
    window[t][0] = a.acceleration.x;
    window[t][1] = a.acceleration.y;
    window[t][2] = a.acceleration.z;

    while (millis() - start < kSampleIntervalMs) {
      // busy-wait to hold a steady sample rate
    }
  }

  if (!windowFilled) {
    samplesCollected += kStrideSamples;
    if (samplesCollected < kSequenceLength) {
      // The front of the window is still zero-initialized padding from
      // before the first full window — not real data yet, skip inference.
      return;
    }
    windowFilled = true;
  }

  // Model input is channel-first (verified against the PyTorch model in
  // model_training.ipynb): index = channel * kSequenceLength + timestep.
  for (int t = 0; t < kSequenceLength; t++) {
    for (int c = 0; c < 3; c++) {
      float normalized = (window[t][c] - kNormMean[c]) / kNormStd[c];
      modelSetInput(normalized, c * kSequenceLength + t);
    }
  }

  if (!modelRunInference()) {
    Serial.println("RunInference failed!");
    return;
  }

  int predicted = 0;
  float best_score = modelGetOutput(0);
  for (int i = 1; i < kNumClasses; i++) {
    float score = modelGetOutput(i);
    if (score > best_score) {
      best_score = score;
      predicted = i;
    }
  }

  // One JSON object per line so a Node server can read it with a
  // line-delimited parser (see server/README.md) and forward it over
  // WebSocket for real-time display.
  Serial.print("{\"gesture\":\"");
  Serial.print(kClassNames[predicted]);
  Serial.print("\",\"scores\":{");
  for (int i = 0; i < kNumClasses; i++) {
    Serial.print("\"");
    Serial.print(kClassNames[i]);
    Serial.print("\":");
    Serial.print(modelGetOutput(i), 4);
    if (i < kNumClasses - 1) Serial.print(",");
  }
  Serial.print("},\"ts\":");
  Serial.print(millis());
  Serial.println("}");
}
