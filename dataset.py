import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

SOURCE_DIR = Path("source")
SEQUENCE_LENGTH = 100
CLASSES = ["circle", "horizontal", "static", "vertical"]
CLASS_TO_IDX = {label: idx for idx, label in enumerate(CLASSES)}

# Alban_&_Gabriel's recordings run 4-46 rows instead of 100 for every single file
# (different capture setup) — excluded rather than padded, per team decision.
EXCLUDED_SUBJECTS = {"Alban_&_Gabriel"}


def _find_axis_column(header, axis):
    """Match X/Y/Z across the ~7 different header conventions used by each subject
    (ax, AccX, Accx, AxeX, accel_x_m_s2, ...) without matching gyro columns (gx/gy/gz)."""
    axis = axis.lower()
    for name in header:
        lname = name.strip().lower()
        if lname in (axis, f"a{axis}", f"acc{axis}", f"axe{axis}") or lname.startswith(f"accel_{axis}"):
            return name
    return None


def load_sample(csv_path, sequence_length=SEQUENCE_LENGTH):
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        col_x = _find_axis_column(reader.fieldnames, "x")
        col_y = _find_axis_column(reader.fieldnames, "y")
        col_z = _find_axis_column(reader.fieldnames, "z")
        rows = list(reader)

    data = np.zeros((sequence_length, 3), dtype=np.float32)
    for i, row in enumerate(rows[:sequence_length]):
        data[i, 0] = float(row[col_x])
        data[i, 1] = float(row[col_y])
        data[i, 2] = float(row[col_z]) if col_z is not None else 0.0
    return data


def discover_samples(source_dir=SOURCE_DIR):
    """Each subject's label folder is suffixed with their name (circle_ethan_pl) —
    the class is always the first underscore-separated token."""
    samples = []
    for subject_dir in sorted(source_dir.iterdir()):
        if not subject_dir.is_dir() or subject_dir.name in EXCLUDED_SUBJECTS:
            continue
        for label_dir in sorted(subject_dir.iterdir()):
            if not label_dir.is_dir():
                continue
            label = label_dir.name.split("_")[0]
            if label not in CLASS_TO_IDX:
                continue
            for csv_path in sorted(label_dir.glob("*.csv")):
                samples.append((csv_path, subject_dir.name, label))
    return samples


class AccelerometerDataset(Dataset):
    def __init__(self, samples, sequence_length=SEQUENCE_LENGTH, mean=None, std=None):
        self.samples = samples
        self.sequence_length = sequence_length
        self.mean = mean
        self.std = std

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        csv_path, _subject, label = self.samples[idx]
        data = load_sample(csv_path, self.sequence_length)
        if self.mean is not None:
            data = (data - self.mean) / self.std
        return torch.from_numpy(data), CLASS_TO_IDX[label]


def group_train_val_test_split(samples, val_fraction=0.15, test_fraction=0.15, seed=0):
    """Split by subject (not by file): a whole binôme's gesture 'signature' stays
    entirely on one side, so validation/test measure generalization to unseen people.
    With only 7 subjects, fractions are rounded up to at least 1 subject per split."""
    subjects = sorted({subject for _, subject, _ in samples})
    rng = random.Random(seed)
    rng.shuffle(subjects)

    n_val = max(1, round(len(subjects) * val_fraction))
    n_test = max(1, round(len(subjects) * test_fraction))

    test_subjects = set(subjects[:n_test])
    val_subjects = set(subjects[n_test:n_test + n_val])

    train = [s for s in samples if s[1] not in test_subjects and s[1] not in val_subjects]
    val = [s for s in samples if s[1] in val_subjects]
    test = [s for s in samples if s[1] in test_subjects]
    return train, val, test


def compute_normalization_stats(samples):
    """Fit per-channel mean/std on the given samples (call with train_samples only —
    never fit on val/test, or their statistics leak into the training pipeline)."""
    data = np.stack([load_sample(csv_path) for csv_path, _, _ in samples])
    mean = data.mean(axis=(0, 1))
    std = data.std(axis=(0, 1)) + 1e-8
    return mean, std
