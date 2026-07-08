# Gesture classifier — accelerometer → CNN → Arduino

Classifie 4 gestes (`circle`, `horizontal`, `static`, `vertical`) à partir de
données d'accéléromètre (X/Y/Z), du dataset brut jusqu'à l'inférence temps
réel sur un microcontrôleur, avec un dashboard web pour visualiser les
prédictions en direct.

## Pipeline

```
source/*.csv  →  dataset.py  →  model_training.ipynb  →  model.onnx + model_export_meta.json
                                                              │
                                                    (venv Python 3.11, onnx2tf)
                                                              ▼
                                                        tflite_model/
                                                              │
                                                    export_arduino_headers.py
                                                              ▼
                                          arduino/gesture_classifier/model_data.h, model_config.h
                                                              │
                                              gesture_classifier.ino (XIAO ESP32S3 + MPU6050)
                                                              │
                                                     série USB → server/ (Node.js)
                                                              │
                                                       WebSocket → front/ (dashboard)
```

## Structure du projet

- `source/` — CSV bruts d'accéléromètre, un dossier par binôme/personne, un
  sous-dossier par geste.
- `dataset.py` — chargement des CSV, découpage train/val/test par sujet
  (jamais par échantillon, pour éviter la fuite de données), normalisation.
- `dataset_analysis.ipynb` — exploration du dataset (répartition des
  classes, qualité des captures).
- `model_training.ipynb` — entraînement du CNN (PyTorch), export en
  `model.onnx` + `model_export_meta.json`.
- `export_arduino_headers.py` — génère `arduino/gesture_classifier/model_data.h`
  et `model_config.h` à partir du modèle TFLite converti.
- `arduino/` — sketch Arduino (`gesture_classifier.ino`) qui fait tourner le
  modèle sur un XIAO ESP32S3 + MPU6050 et envoie les prédictions en JSON sur
  le port série. Voir [arduino/README.md](arduino/README.md) pour le setup
  matériel et la régénération des headers.
- `server/` — petit serveur Node.js/TypeScript qui lit le port série et
  relaie chaque prédiction aux clients connectés via WebSocket.
- `front/` — dashboard HTML/JS statique qui se connecte au serveur en
  WebSocket et affiche le geste prédit, les scores, et une image
  correspondant au geste (`front/images/<geste>.png`).

## Setup

### Environnement Python (entraînement)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Ouvrir `model_training.ipynb` / `dataset_analysis.ipynb` avec cet
interpréteur (Jupyter, VS Code, etc.).

La conversion ONNX → TFLite (nécessaire pour l'Arduino) requiert un second
environnement Python 3.11 séparé — voir [arduino/README.md](arduino/README.md).

### Serveur

```bash
cd server
npm install
SERIAL_PORT=/dev/cu.usbmodemXXXX npm run dev
```

### Front

Ouvrir `front/index.html` dans un navigateur pendant que le serveur tourne
(WebSocket sur `ws://localhost:8080`).

## Limitations connues

Voir la section "Known limitations" de [arduino/README.md](arduino/README.md) :
orientation du capteur non standardisée entre sujets, sample rate supposé à
50 Hz, pas de classe "aucun geste".
