"""Generates arduino/model_data.h and arduino/model_config.h from the exported
TFLite model and model_export_meta.json. Run after re-training/re-exporting the
model in model_training.ipynb."""

import json
from pathlib import Path

TFLITE_PATH = Path("tflite_model/model_float32.tflite")
META_PATH = Path("model_export_meta.json")
OUT_DIR = Path("arduino/gesture_classifier")


def write_model_header():
    data = TFLITE_PATH.read_bytes()
    lines = [
        "// Auto-generated from model_float32.tflite by export_arduino_headers.py — do not edit by hand.",
        "#ifndef MODEL_DATA_H",
        "#define MODEL_DATA_H",
        "",
        f"const unsigned int g_model_len = {len(data)};",
        "alignas(8) const unsigned char g_model[] = {",
    ]
    for i in range(0, len(data), 12):
        chunk = data[i:i + 12]
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    lines += ["};", "", "#endif  // MODEL_DATA_H"]
    (OUT_DIR / "model_data.h").write_text("\n".join(lines) + "\n")


def write_config_header(meta):
    classes = meta["classes"]
    mean = meta["norm_mean"]
    std = meta["norm_std"]
    lines = [
        "// Auto-generated from model_export_meta.json by export_arduino_headers.py — do not edit by hand.",
        "#ifndef MODEL_CONFIG_H",
        "#define MODEL_CONFIG_H",
        "",
        f"const int kSequenceLength = {meta['sequence_length']};",
        f"const int kNumClasses = {len(classes)};",
        "const char* const kClassNames[kNumClasses] = {" + ", ".join(f'"{c}"' for c in classes) + "};",
        "",
        "// Fit on the training set only — must match model_training.ipynb exactly.",
        "const float kNormMean[3] = {" + ", ".join(f"{v:.8f}f" for v in mean) + "};",
        "const float kNormStd[3]  = {" + ", ".join(f"{v:.8f}f" for v in std) + "};",
        "",
        "#endif  // MODEL_CONFIG_H",
    ]
    (OUT_DIR / "model_config.h").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    meta = json.loads(META_PATH.read_text())
    write_model_header()
    write_config_header(meta)
    print(f"wrote {OUT_DIR / 'model_data.h'} ({TFLITE_PATH.stat().st_size} bytes model)")
    print(f"wrote {OUT_DIR / 'model_config.h'}")
