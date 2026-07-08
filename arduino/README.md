# Gesture classifier — XIAO ESP32S3 + MPU6050

Runs the CNN trained in `model_training.ipynb` on-device to classify the same
4 gestures (circle/horizontal/static/vertical) from live accelerometer data.

## Hardware

- Seeed XIAO ESP32S3
- MPU6050 wired over I2C to the board's SDA/SCL pins

## Arduino IDE setup

1. Boards Manager: install **esp32 by Espressif Systems**, select an ESP32S3 board variant (e.g. "XIAO_ESP32S3").
2. Library Manager / manual install:
   - **ArduTFLite** (by Chirale / spaziochirale) — https://github.com/spaziochirale/ArduTFLite — pulls in **Chirale_TensorFlowLite** as a dependency. Declares `architectures=...,esp32,...` and doesn't bundle any camera/screen driver code, unlike the alternatives below.
   - **Adafruit MPU6050**, which pulls in **Adafruit Unified Sensor** and **Adafruit BusIO**
3. Open `gesture_classifier/gesture_classifier.ino` and upload.

**Library history**: we first tried `TensorFlowLite_ESP32` (tanakamasayuki) since it's the one listed on docs.arduino.cc for ESP32, but it failed to compile — first a known upstream flatbuffers bug (`span::count_`/`data_` declared `const` despite being reassigned in `operator=`, fixed in google/flatbuffers#7227 but not in this vendored copy), then a wall of unrelated errors from its bundled LCD screen driver code (for its `person_detection` example) using ESP-IDF functions/macros removed in current versions (`gpio_pad_select_gpio`, `LCD_WRITE_*`). That library hasn't kept pace with current ESP-IDF/arduino-esp32 — not worth patching further. `ArduTFLite` is a minimal wrapper with no such baggage and explicit `esp32` architecture support.

## Regenerating `model_data.h` / `model_config.h` after retraining

TensorFlow doesn't yet ship wheels for the project's Python 3.14 venv, so the
ONNX→TFLite conversion step uses a separate Python 3.11 venv:

```bash
# one-time setup
python3.11 -m venv .venv-export
.venv-export/bin/pip install -r arduino/requirements-export.txt

# after re-running model_training.ipynb (produces model.onnx + model_export_meta.json)
.venv-export/bin/python -m onnx2tf -i model.onnx -o tflite_model -osd
.venv/bin/python export_arduino_headers.py
```

## Known limitations

- **Sensor orientation**: the model was trained on 7 people, each holding their
  phone/sensor at their own orientation (confirmed, not fixed — see the
  `project-accelerometer-orientation-confound` memory and the write-up in
  `model_training.ipynb`). If this board's MPU6050 is mounted differently,
  predictions may not transfer well.
- **Sample rate**: `kTargetHz` in the sketch (50 Hz) is an assumption — the
  training CSVs don't carry a reliable timestamp. If the real collection rate
  is known, update this constant; a mismatch stretches/compresses the
  captured gesture relative to what the model learned.
- **No "nothing" class**: the model only knows the 4 trained gestures — it
  will confidently classify idle/no-gesture periods as one of them (likely
  `static`) rather than say "no gesture detected".
