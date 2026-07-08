// Auto-generated from model_export_meta.json by export_arduino_headers.py — do not edit by hand.
#ifndef MODEL_CONFIG_H
#define MODEL_CONFIG_H

const int kSequenceLength = 100;
const int kNumClasses = 4;
const char* const kClassNames[kNumClasses] = {"circle", "horizontal", "static", "vertical"};

// Fit on the training set only — must match model_training.ipynb exactly.
const float kNormMean[3] = {0.00000003f, -0.03727158f, 0.33865622f};
const float kNormStd[3]  = {0.99997580f, 1.41326523f, 1.30956614f};

#endif  // MODEL_CONFIG_H
